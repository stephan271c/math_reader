from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from difflib import SequenceMatcher
import re
from typing import Any, Literal

_FUZZY_MIN_LEN_RATIO = 0.90
_FUZZY_MAX_LEN_RATIO = 1.12
_FUZZY_MIN_CHAR_SIMILARITY = 0.95
_FUZZY_MIN_TOKEN_PRECISION = 0.90
_FUZZY_MIN_TOKEN_RECALL = 0.90
_MATCH_TOKEN_PATTERN = re.compile(r"\\[A-Za-z]+|[A-Za-z]+|\d+")

STATEMENT_SPAN_MATCH_KINDS = (
    "exact",
    "compact_whitespace",
    "fuzzy",
    "partial",
    "mismatch",
    "invalid_offsets",
)

StatementSpanMatchKind = Literal[
    "exact",
    "compact_whitespace",
    "fuzzy",
    "partial",
    "mismatch",
    "invalid_offsets",
]


@dataclass(frozen=True, slots=True)
class StatementSpanValidation:
    kind: StatementSpanMatchKind
    accepted: bool
    span_length: int | None
    statement_length: int
    normalized_span_length: int | None
    normalized_statement_length: int
    len_ratio: float | None
    char_similarity: float | None
    token_precision: float | None
    token_recall: float | None
    reason: str | None = None


def _compact_whitespace(value: str) -> str:
    return " ".join(value.split())


def _statement_match_tokens(value: str) -> list[str]:
    return [match.group(0).lower() for match in _MATCH_TOKEN_PATTERN.finditer(value)]


def _token_overlap_scores(
    span_text: str, statement_text: str
) -> tuple[float, float, int, int]:
    span_tokens = _statement_match_tokens(span_text)
    statement_tokens = _statement_match_tokens(statement_text)
    if not span_tokens and not statement_tokens:
        return 1.0, 1.0, 0, 0
    if not span_tokens or not statement_tokens:
        return 0.0, 0.0, len(span_tokens), len(statement_tokens)

    span_counts = Counter(span_tokens)
    statement_counts = Counter(statement_tokens)
    overlap = sum((span_counts & statement_counts).values())
    return (
        overlap / len(span_tokens),
        overlap / len(statement_tokens),
        len(span_tokens),
        len(statement_tokens),
    )


def _invalid_statement_span_validation(
    *,
    statement_text: str,
    reason: str,
) -> StatementSpanValidation:
    statement_compact = _compact_whitespace(statement_text)
    return StatementSpanValidation(
        kind="invalid_offsets",
        accepted=False,
        span_length=None,
        statement_length=len(statement_text),
        normalized_span_length=None,
        normalized_statement_length=len(statement_compact),
        len_ratio=None,
        char_similarity=None,
        token_precision=None,
        token_recall=None,
        reason=reason,
    )


def _strict_int_or_none(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def classify_statement_span_text(
    *,
    ocr_slice: str,
    statement_text: str,
) -> StatementSpanValidation:
    span_compact = _compact_whitespace(ocr_slice)
    statement_compact = _compact_whitespace(statement_text)
    span_length = len(ocr_slice)
    statement_length = len(statement_text)
    normalized_span_length = len(span_compact)
    normalized_statement_length = len(statement_compact)
    len_ratio = (
        normalized_span_length / normalized_statement_length
        if normalized_statement_length
        else 0.0
    )

    if ocr_slice == statement_text:
        return StatementSpanValidation(
            kind="exact",
            accepted=True,
            span_length=span_length,
            statement_length=statement_length,
            normalized_span_length=normalized_span_length,
            normalized_statement_length=normalized_statement_length,
            len_ratio=len_ratio,
            char_similarity=1.0,
            token_precision=1.0,
            token_recall=1.0,
        )

    if span_compact == statement_compact:
        return StatementSpanValidation(
            kind="compact_whitespace",
            accepted=True,
            span_length=span_length,
            statement_length=statement_length,
            normalized_span_length=normalized_span_length,
            normalized_statement_length=normalized_statement_length,
            len_ratio=len_ratio,
            char_similarity=1.0,
            token_precision=1.0,
            token_recall=1.0,
        )

    if len_ratio < _FUZZY_MIN_LEN_RATIO:
        return StatementSpanValidation(
            kind="partial",
            accepted=False,
            span_length=span_length,
            statement_length=statement_length,
            normalized_span_length=normalized_span_length,
            normalized_statement_length=normalized_statement_length,
            len_ratio=len_ratio,
            char_similarity=None,
            token_precision=None,
            token_recall=None,
            reason="length ratio below accepted range",
        )
    if len_ratio > _FUZZY_MAX_LEN_RATIO:
        return StatementSpanValidation(
            kind="mismatch",
            accepted=False,
            span_length=span_length,
            statement_length=statement_length,
            normalized_span_length=normalized_span_length,
            normalized_statement_length=normalized_statement_length,
            len_ratio=len_ratio,
            char_similarity=None,
            token_precision=None,
            token_recall=None,
            reason="length ratio above accepted range",
        )

    char_similarity = SequenceMatcher(None, span_compact, statement_compact).ratio()
    token_precision, token_recall, _span_token_count, _statement_token_count = (
        _token_overlap_scores(span_compact, statement_compact)
    )
    if (
        char_similarity >= _FUZZY_MIN_CHAR_SIMILARITY
        and token_precision >= _FUZZY_MIN_TOKEN_PRECISION
        and token_recall >= _FUZZY_MIN_TOKEN_RECALL
    ):
        return StatementSpanValidation(
            kind="fuzzy",
            accepted=True,
            span_length=span_length,
            statement_length=statement_length,
            normalized_span_length=normalized_span_length,
            normalized_statement_length=normalized_statement_length,
            len_ratio=len_ratio,
            char_similarity=char_similarity,
            token_precision=token_precision,
            token_recall=token_recall,
        )

    return StatementSpanValidation(
        kind="mismatch",
        accepted=False,
        span_length=span_length,
        statement_length=statement_length,
        normalized_span_length=normalized_span_length,
        normalized_statement_length=normalized_statement_length,
        len_ratio=len_ratio,
        char_similarity=char_similarity,
        token_precision=token_precision,
        token_recall=token_recall,
        reason="similarity or token overlap below threshold",
    )


def classify_statement_span_offsets(
    *,
    document_markdown: str,
    statement_text: str,
    start: object,
    end: object,
) -> StatementSpanValidation:
    start_int = _strict_int_or_none(start)
    end_int = _strict_int_or_none(end)
    if (
        start_int is None
        or end_int is None
        or not (0 <= start_int < end_int <= len(document_markdown))
    ):
        return _invalid_statement_span_validation(
            statement_text=statement_text,
            reason=(
                "invalid markdown offsets: "
                f"start={start!r}, end={end!r}, text_length={len(document_markdown)}"
            ),
        )

    return classify_statement_span_text(
        ocr_slice=document_markdown[start_int:end_int],
        statement_text=statement_text,
    )
