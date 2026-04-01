from __future__ import annotations

import re


def _compact_text(text: str) -> str:
    return " ".join(text.split())


def _statement_search_candidates(statement: str) -> list[str]:
    compact = _compact_text(statement)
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


def find_statement_start_offset(markdown_text: str, statement: str) -> int | None:
    if not statement.strip():
        return None

    direct = markdown_text.find(statement)
    if direct >= 0:
        return direct

    lowered_direct = markdown_text.lower().find(statement.lower())
    if lowered_direct >= 0:
        return lowered_direct

    for candidate in _statement_search_candidates(statement):
        tokens = [re.escape(token) for token in candidate.split() if token]
        if not tokens:
            continue
        pattern = r"\s+".join(tokens)
        match = re.search(pattern, markdown_text, flags=re.IGNORECASE)
        if match:
            return match.start()
    return None
