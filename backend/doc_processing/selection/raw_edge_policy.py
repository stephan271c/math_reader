"""Policy for preserving reliable raw PDF selection edges.

Alignment text is preferred, but user selections may start or end inside a PDF
line. This module widens aligned text to include trustworthy raw edges, and
falls back to raw text when no edge match is available and the aligned result is
unrelated or very low confidence.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from difflib import SequenceMatcher

from doc_processing.layout.pdf_line_index import normalize_geometry_match_text
from doc_processing.matching.tokens import NormalizedToken, normalize_tokens_with_spans

_WHITESPACE_RE = re.compile(r"\s+")
_RAW_EDGE_MIN_MATCH_TOKENS = 3
_RAW_EDGE_MAX_MATCH_TOKENS = 24
_LOW_CONFIDENCE_RAW_FALLBACK_SCORE = 0.25
_RELATED_RAW_SELECTION_MIN_SCORE = 0.55


@dataclass(frozen=True, slots=True)
class RawEdgePolicyResult:
    """Resolved text plus debug flags for raw-edge preservation decisions."""

    text: str
    text_match_score: float
    preserved_raw_edges: bool
    fell_back_to_raw: bool


def _compact_normalized_text(value: str) -> str:
    return normalize_geometry_match_text(value).replace(" ", "")


def apply_raw_edge_policy(*, raw_text: str, result_text: str) -> RawEdgePolicyResult:
    """Apply the final raw-selection guardrail after alignment assembly."""

    best_text_score = 0.0
    if raw_text.strip():
        best_text_score = SequenceMatcher(
            None, _normalize_text(raw_text), _normalize_text(result_text)
        ).ratio()

    result_text, preserved_raw_edges, fell_back_to_raw = _preserve_raw_selection_edges(
        raw_text=raw_text,
        result_text=result_text,
        text_match_score=best_text_score,
    )
    if raw_text.strip():
        best_text_score = SequenceMatcher(
            None, _normalize_text(raw_text), _normalize_text(result_text)
        ).ratio()
    if fell_back_to_raw:
        best_text_score = 0.0

    return RawEdgePolicyResult(
        text=result_text,
        text_match_score=best_text_score,
        preserved_raw_edges=preserved_raw_edges,
        fell_back_to_raw=fell_back_to_raw,
    )


def _normalize_text(value: str) -> str:
    return _WHITESPACE_RE.sub(" ", value).strip().lower()


def _selection_text_is_related(
    *,
    raw_text: str,
    result_text: str,
    text_match_score: float,
) -> bool:
    raw_normalized = _normalize_text(raw_text)
    result_normalized = _normalize_text(result_text)
    if not raw_normalized or not result_normalized:
        return True
    if raw_normalized in result_normalized or result_normalized in raw_normalized:
        return True

    raw_compact = _compact_normalized_text(raw_text)
    result_compact = _compact_normalized_text(result_text)
    if not raw_compact or not result_compact:
        return True
    if raw_compact in result_compact or result_compact in raw_compact:
        return True

    return text_match_score >= _RELATED_RAW_SELECTION_MIN_SCORE


def _comparison_tokens(value: str) -> list[NormalizedToken]:
    return normalize_tokens_with_spans(value, normalize_geometry_match_text)


def _minimum_edge_match_tokens(result_token_count: int) -> int:
    return min(_RAW_EDGE_MIN_MATCH_TOKENS, max(1, result_token_count))


def _find_result_prefix_in_raw(
    raw_tokens: list[NormalizedToken],
    result_tokens: list[NormalizedToken],
) -> tuple[int, int] | None:
    if not raw_tokens or not result_tokens:
        return None

    min_len = _minimum_edge_match_tokens(len(result_tokens))
    max_len = min(_RAW_EDGE_MAX_MATCH_TOKENS, len(result_tokens), len(raw_tokens))
    if max_len < min_len:
        return None

    result_values = [token.value for token in result_tokens]
    raw_values = [token.value for token in raw_tokens]
    best: tuple[int, int] | None = None
    for length in range(max_len, min_len - 1, -1):
        needle = result_values[:length]
        max_start = len(raw_values) - length
        for raw_start in range(0, max_start + 1):
            if raw_values[raw_start : raw_start + length] == needle:
                return raw_start, raw_start + length
    return best


def _find_result_suffix_in_raw(
    raw_tokens: list[NormalizedToken],
    result_tokens: list[NormalizedToken],
) -> tuple[int, int] | None:
    if not raw_tokens or not result_tokens:
        return None

    min_len = _minimum_edge_match_tokens(len(result_tokens))
    max_len = min(_RAW_EDGE_MAX_MATCH_TOKENS, len(result_tokens), len(raw_tokens))
    if max_len < min_len:
        return None

    result_values = [token.value for token in result_tokens]
    raw_values = [token.value for token in raw_tokens]
    for length in range(max_len, min_len - 1, -1):
        needle = result_values[-length:]
        max_start = len(raw_values) - length
        for raw_start in range(max_start, -1, -1):
            if raw_values[raw_start : raw_start + length] == needle:
                return raw_start, raw_start + length
    return None


def _preserve_raw_selection_edges(
    *,
    raw_text: str,
    result_text: str,
    text_match_score: float,
) -> tuple[str, bool, bool]:
    """Return text that is never narrower than a reliable raw PDF selection."""
    if not raw_text.strip() or not result_text.strip():
        return result_text, False, False

    raw_tokens = _comparison_tokens(raw_text)
    result_tokens = _comparison_tokens(result_text)
    if not raw_tokens or not result_tokens:
        return result_text, False, False

    prefix_match = _find_result_prefix_in_raw(raw_tokens, result_tokens)
    suffix_match = _find_result_suffix_in_raw(raw_tokens, result_tokens)
    prefix = ""
    suffix = ""

    if prefix_match is not None:
        raw_start, _raw_end = prefix_match
        if raw_start > 0:
            prefix = raw_text[: raw_tokens[raw_start].raw_start]

    if suffix_match is not None:
        _raw_start, raw_end = suffix_match
        if raw_end < len(raw_tokens):
            suffix = raw_text[raw_tokens[raw_end - 1].raw_end :]

    if prefix or suffix:
        # Prefix and suffix are raw PDF edge text around an aligned core; keeping
        # them makes partial-line user selections no narrower than the source.
        return (
            " ".join(
                part.strip() for part in [prefix, result_text, suffix] if part.strip()
            ),
            True,
            False,
        )

    if (
        prefix_match is None
        and suffix_match is None
        and (
            text_match_score < _LOW_CONFIDENCE_RAW_FALLBACK_SCORE
            or not _selection_text_is_related(
                raw_text=raw_text,
                result_text=result_text,
                text_match_score=text_match_score,
            )
        )
    ):
        return raw_text, False, True

    return result_text, False, False
