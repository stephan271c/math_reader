"""Recover markdown spans for extracted statement text.

Returned spans are zero-based, half-open character offsets into the supplied
markdown text. Prefix fallbacks are intentionally marked because they are useful
for recovery but are not canonical statement boundaries on their own.
"""

from __future__ import annotations

from dataclasses import dataclass
import re

from doc_processing.matching.text_spans import find_strict_full_text_span_match


@dataclass(frozen=True, slots=True)
class StatementRecoverySpanMatch:
    """A candidate markdown span and whether it came from lossy prefix recovery."""

    span: tuple[int, int]
    strategy: str
    is_prefix_fallback: bool


@dataclass(frozen=True, slots=True)
class _StatementRecoveryCandidate:
    text: str
    strategy: str
    is_prefix_fallback: bool


def _compact_text(text: str) -> str:
    return " ".join(text.split())


def _statement_recovery_candidates(text: str) -> list[_StatementRecoveryCandidate]:
    compact = _compact_text(text)
    if not compact:
        return []

    candidates: list[_StatementRecoveryCandidate] = []
    # Long LLM statement strings often include proof-adjacent prose. Prefix
    # candidates let enrichment find an anchor without pretending it is final.
    words = compact.split()
    for count in (24, 16, 12, 8):
        if len(words) > count:
            candidates.append(
                _StatementRecoveryCandidate(
                    text=" ".join(words[:count]),
                    strategy=f"word_prefix_{count}",
                    is_prefix_fallback=True,
                )
            )
    for length in (240, 180, 120, 80, 60):
        if len(compact) > length:
            candidates.append(
                _StatementRecoveryCandidate(
                    text=compact[:length].rstrip(" ,;:."),
                    strategy=f"char_prefix_{length}",
                    is_prefix_fallback=True,
                )
            )

    unique: list[_StatementRecoveryCandidate] = []
    seen: set[str] = set()
    for candidate in candidates:
        if candidate.text and candidate.text not in seen:
            seen.add(candidate.text)
            unique.append(candidate)
    return unique


def find_statement_recovery_span_match(
    markdown_text: str,
    text: str,
    *,
    start_at: int = 0,
) -> StatementRecoverySpanMatch | None:
    if not text.strip():
        return None

    start_at = max(0, min(start_at, len(markdown_text)))
    strict_match = find_strict_full_text_span_match(
        markdown_text,
        text,
        start_at=start_at,
    )
    if strict_match is not None:
        return StatementRecoverySpanMatch(
            span=strict_match.span,
            strategy=strict_match.strategy,
            is_prefix_fallback=False,
        )

    haystack = markdown_text[start_at:]

    for candidate in _statement_recovery_candidates(text):
        tokens = [re.escape(token) for token in candidate.text.split() if token]
        if not tokens:
            continue
        pattern = r"\s+".join(tokens)
        match = re.search(pattern, haystack, flags=re.IGNORECASE)
        if match:
            return StatementRecoverySpanMatch(
                span=(start_at + match.start(), start_at + match.end()),
                strategy=candidate.strategy,
                is_prefix_fallback=candidate.is_prefix_fallback,
            )
    return None


def find_statement_recovery_span(
    markdown_text: str,
    text: str,
    *,
    start_at: int = 0,
) -> tuple[int, int] | None:
    match = find_statement_recovery_span_match(
        markdown_text,
        text,
        start_at=start_at,
    )
    return match.span if match is not None else None


def find_statement_recovery_span_in_window(
    markdown_text: str,
    statement: str,
    *,
    start_at: int,
    end_at: int,
) -> tuple[int, int] | None:
    clamped_start = max(0, min(start_at, len(markdown_text)))
    clamped_end = max(0, min(end_at, len(markdown_text)))
    if clamped_start >= clamped_end:
        return None

    window = markdown_text[clamped_start:clamped_end]
    match = find_statement_recovery_span_match(window, statement)
    if match is None:
        return None

    right_trimmed_end = len(window.rstrip())
    if match.is_prefix_fallback and match.span[1] >= right_trimmed_end:
        return None

    start, end = match.span
    return clamped_start + start, clamped_start + end


def find_statement_recovery_span_near(
    markdown_text: str,
    statement: str,
    *,
    start_at: int = 0,
) -> tuple[int, int] | None:
    span = find_statement_recovery_span(
        markdown_text,
        statement,
        start_at=start_at,
    )
    if span is not None or start_at <= 0:
        return span
    return find_statement_recovery_span(markdown_text, statement)
