"""Strict full-text span lookup that preserves markdown character offsets."""

from __future__ import annotations

from dataclasses import dataclass
import re


@dataclass(frozen=True, slots=True)
class StrictFullTextSpanMatch:
    """A half-open markdown span plus the strict strategy that found it."""

    span: tuple[int, int]
    strategy: str


def _is_token_char(char: str) -> bool:
    return char.isalnum() or char == "_"


def _has_token_boundaries(text: str, *, start: int, end: int) -> bool:
    return (start <= 0 or not _is_token_char(text[start - 1])) and (
        end >= len(text) or not _is_token_char(text[end])
    )


def _direct_match(
    markdown_text: str,
    text: str,
    *,
    start_at: int,
    end_at: int,
    case_sensitive: bool,
) -> tuple[int, int] | None:
    needle = text if case_sensitive else text.lower()
    haystack = markdown_text if case_sensitive else markdown_text.lower()
    search_at = start_at
    while search_at <= end_at:
        found = haystack.find(needle, search_at, end_at)
        if found < 0:
            return None
        span = (found, found + len(text))
        if _has_token_boundaries(
            markdown_text,
            start=span[0],
            end=span[1],
        ):
            return span
        search_at = found + 1
    return None


def find_strict_full_text_span_match(
    markdown_text: str,
    text: str,
    *,
    start_at: int = 0,
    end_at: int | None = None,
) -> StrictFullTextSpanMatch | None:
    """Find a whole-token, half-open span for text within a clamped search window."""

    if not text.strip():
        return None

    clamped_start = max(0, min(start_at, len(markdown_text)))
    clamped_end = (
        len(markdown_text)
        if end_at is None
        else max(0, min(end_at, len(markdown_text)))
    )
    if clamped_start >= clamped_end:
        return None

    direct = _direct_match(
        markdown_text,
        text,
        start_at=clamped_start,
        end_at=clamped_end,
        case_sensitive=True,
    )
    if direct is not None:
        return StrictFullTextSpanMatch(span=direct, strategy="direct")

    case_insensitive_direct = _direct_match(
        markdown_text,
        text,
        start_at=clamped_start,
        end_at=clamped_end,
        case_sensitive=False,
    )
    if case_insensitive_direct is not None:
        return StrictFullTextSpanMatch(
            span=case_insensitive_direct,
            strategy="case_insensitive_direct",
        )

    tokens = [re.escape(token) for token in text.split() if token]
    if not tokens:
        return None

    # Whitespace-compacted matching tolerates line wrapping but still requires
    # whole-token boundaries, so it cannot match inside a longer markdown token.
    pattern = r"\s+".join(tokens)
    window = markdown_text[clamped_start:clamped_end]
    for match in re.finditer(pattern, window, flags=re.IGNORECASE):
        start = clamped_start + match.start()
        end = clamped_start + match.end()
        if _has_token_boundaries(
            markdown_text,
            start=start,
            end=end,
        ):
            return StrictFullTextSpanMatch(
                span=(start, end),
                strategy="compact_whitespace",
            )
    return None


def find_strict_full_text_span(
    markdown_text: str,
    text: str,
    *,
    start_at: int = 0,
    end_at: int | None = None,
) -> tuple[int, int] | None:
    match = find_strict_full_text_span_match(
        markdown_text,
        text,
        start_at=start_at,
        end_at=end_at,
    )
    return match.span if match is not None else None
