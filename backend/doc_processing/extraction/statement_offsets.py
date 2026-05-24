from __future__ import annotations

import re


def _compact_text(text: str) -> str:
    return " ".join(text.split())


def _text_search_candidates(text: str) -> list[str]:
    compact = _compact_text(text)
    if not compact:
        return []

    candidates: list[str] = [compact]
    words = compact.split()
    for count in (24, 16, 12, 8):
        if len(words) > count:
            candidates.append(" ".join(words[:count]))
    for length in (240, 180, 120, 80, 60):
        if len(compact) > length:
            candidates.append(compact[:length].rstrip(" ,;:."))

    unique: list[str] = []
    seen: set[str] = set()
    for candidate in candidates:
        if candidate and candidate not in seen:
            seen.add(candidate)
            unique.append(candidate)
    return unique


def find_text_span(
    markdown_text: str,
    text: str,
    *,
    start_at: int = 0,
) -> tuple[int, int] | None:
    if not text.strip():
        return None

    start_at = max(0, min(start_at, len(markdown_text)))
    haystack = markdown_text[start_at:]

    direct = haystack.find(text)
    if direct >= 0:
        start = start_at + direct
        return start, start + len(text)

    lowered_direct = haystack.lower().find(text.lower())
    if lowered_direct >= 0:
        start = start_at + lowered_direct
        return start, start + len(text)

    for candidate in _text_search_candidates(text):
        tokens = [re.escape(token) for token in candidate.split() if token]
        if not tokens:
            continue
        pattern = r"\s+".join(tokens)
        match = re.search(pattern, haystack, flags=re.IGNORECASE)
        if match:
            return start_at + match.start(), start_at + match.end()
    return None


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
