"""Small TeX token readers that preserve source offsets.

The readers are intentionally LaTeX-ish rather than full TeX parsers: command
names follow the alphabetic-control-word rule, groups are balanced by literal
delimiters, and escaped characters are skipped so syntax scanners can continue
using half-open spans in the original source.
"""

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


def skip_tex_whitespace_and_comments(text: str, pos: int) -> int:
    """Skip TeX inter-token whitespace and unescaped line comments."""

    while pos < len(text):
        if text[pos].isspace():
            pos += 1
            continue
        if text[pos] != "%" or is_escaped(text, pos):
            return pos
        newline = text.find("\n", pos)
        if newline < 0:
            return len(text)
        pos = newline + 1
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
    text: str,
    pos: int,
    opener: str,
    closer: str,
    *,
    end_at: int | None = None,
) -> tuple[int, int] | None:
    """Return a balanced group at ``pos`` within an optional scan bound."""
    if pos >= len(text) or text[pos] != opener:
        return None
    scan_end = len(text) if end_at is None else min(len(text), max(pos, end_at))
    depth = 0
    idx = pos
    while idx < scan_end:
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
    "skip_tex_whitespace_and_comments",
]
