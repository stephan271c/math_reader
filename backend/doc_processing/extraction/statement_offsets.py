from __future__ import annotations

from dataclasses import dataclass
import re


@dataclass(frozen=True, slots=True)
class TextSpanMatch:
    span: tuple[int, int]
    strategy: str
    is_prefix_fallback: bool


@dataclass(frozen=True, slots=True)
class _TextSearchCandidate:
    text: str
    strategy: str
    is_prefix_fallback: bool


def _compact_text(text: str) -> str:
    return " ".join(text.split())


def _text_search_candidates(text: str) -> list[_TextSearchCandidate]:
    compact = _compact_text(text)
    if not compact:
        return []

    candidates: list[_TextSearchCandidate] = [
        _TextSearchCandidate(
            text=compact,
            strategy="compact_whitespace",
            is_prefix_fallback=False,
        )
    ]
    words = compact.split()
    for count in (24, 16, 12, 8):
        if len(words) > count:
            candidates.append(
                _TextSearchCandidate(
                    text=" ".join(words[:count]),
                    strategy=f"word_prefix_{count}",
                    is_prefix_fallback=True,
                )
            )
    for length in (240, 180, 120, 80, 60):
        if len(compact) > length:
            candidates.append(
                _TextSearchCandidate(
                    text=compact[:length].rstrip(" ,;:."),
                    strategy=f"char_prefix_{length}",
                    is_prefix_fallback=True,
                )
            )

    unique: list[_TextSearchCandidate] = []
    seen: set[str] = set()
    for candidate in candidates:
        if candidate.text and candidate.text not in seen:
            seen.add(candidate.text)
            unique.append(candidate)
    return unique


def find_text_span_match(
    markdown_text: str,
    text: str,
    *,
    start_at: int = 0,
) -> TextSpanMatch | None:
    if not text.strip():
        return None

    start_at = max(0, min(start_at, len(markdown_text)))
    haystack = markdown_text[start_at:]

    direct = haystack.find(text)
    if direct >= 0:
        start = start_at + direct
        return TextSpanMatch(
            span=(start, start + len(text)),
            strategy="direct",
            is_prefix_fallback=False,
        )

    lowered_direct = haystack.lower().find(text.lower())
    if lowered_direct >= 0:
        start = start_at + lowered_direct
        return TextSpanMatch(
            span=(start, start + len(text)),
            strategy="case_insensitive_direct",
            is_prefix_fallback=False,
        )

    for candidate in _text_search_candidates(text):
        tokens = [re.escape(token) for token in candidate.text.split() if token]
        if not tokens:
            continue
        pattern = r"\s+".join(tokens)
        match = re.search(pattern, haystack, flags=re.IGNORECASE)
        if match:
            return TextSpanMatch(
                span=(start_at + match.start(), start_at + match.end()),
                strategy=candidate.strategy,
                is_prefix_fallback=candidate.is_prefix_fallback,
            )
    return None


def find_text_span(
    markdown_text: str,
    text: str,
    *,
    start_at: int = 0,
) -> tuple[int, int] | None:
    match = find_text_span_match(markdown_text, text, start_at=start_at)
    return match.span if match is not None else None


def find_statement_span_in_window(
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
    match = find_text_span_match(window, statement)
    if match is None:
        return None

    right_trimmed_end = len(window.rstrip())
    if match.is_prefix_fallback and match.span[1] >= right_trimmed_end:
        return None

    start, end = match.span
    return clamped_start + start, clamped_start + end


def find_statement_span(
    markdown_text: str,
    statement: str,
    *,
    start_at: int = 0,
) -> tuple[int, int] | None:
    return find_text_span(markdown_text, statement, start_at=start_at)


def find_statement_span_near(
    markdown_text: str,
    statement: str,
    *,
    start_at: int = 0,
) -> tuple[int, int] | None:
    span = find_statement_span(markdown_text, statement, start_at=start_at)
    if span is not None or start_at <= 0:
        return span
    return find_statement_span(markdown_text, statement)


def find_statement_start_offset(
    markdown_text: str, statement: str, *, start_at: int = 0
) -> int | None:
    span = find_statement_span(markdown_text, statement, start_at=start_at)
    return span[0] if span is not None else None
