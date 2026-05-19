"""Balanced group and command-name readers for LaTeX-ish source."""

from __future__ import annotations


def is_escaped(text: str, pos: int) -> bool:
    backslashes = 0
    scan = pos - 1
    while scan >= 0 and text[scan] == "\\":
        backslashes += 1
        scan -= 1
    return backslashes % 2 == 1


def skip_whitespace(text: str, pos: int) -> int:
    while pos < len(text) and text[pos].isspace():
        pos += 1
    return pos


def read_command_name(text: str, pos: int) -> tuple[str, int] | None:
    if pos >= len(text) or text[pos] != "\\":
        return None
    start = pos + 1
    if start >= len(text):
        return None
    if text[start].isalpha():
        end = start + 1
        while end < len(text) and text[end].isalpha():
            end += 1
        return text[start:end], end
    return text[start], start + 1


def balanced_group_span(
    text: str, pos: int, opener: str, closer: str
) -> tuple[int, int] | None:
    if pos >= len(text) or text[pos] != opener:
        return None
    depth = 0
    idx = pos
    while idx < len(text):
        char = text[idx]
        if char == "\\":
            idx += 2
            continue
        if char == opener:
            depth += 1
        elif char == closer:
            depth -= 1
            if depth == 0:
                return pos, idx + 1
        idx += 1
    return None


def read_group(
    text: str, pos: int, opener: str, closer: str
) -> tuple[int, int, str] | None:
    pos = skip_whitespace(text, pos)
    span = balanced_group_span(text, pos, opener, closer)
    if span is None:
        return None
    start, end = span
    return start, end, text[start + 1 : end - 1]


def read_optional_groups(text: str, pos: int, max_count: int = 2) -> int:
    for _ in range(max_count):
        group = read_group(text, pos, "[", "]")
        if group is None:
            return pos
        _, pos, _ = group
    return pos


__all__ = [
    "balanced_group_span",
    "is_escaped",
    "read_command_name",
    "read_group",
    "read_optional_groups",
    "skip_whitespace",
]
