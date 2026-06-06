"""Comment detection helpers for LaTeX source scanners."""

from __future__ import annotations


def has_unescaped_comment(text: str) -> bool:
    for idx, ch in enumerate(text):
        if ch != "%":
            continue
        backslashes = 0
        scan = idx - 1
        while scan >= 0 and text[scan] == "\\":
            backslashes += 1
            scan -= 1
        if backslashes % 2 == 0:
            return True
    return False


def is_position_commented(text: str, pos: int) -> bool:
    line_start = text.rfind("\n", 0, pos) + 1
    prefix = text[line_start:pos]
    return has_unescaped_comment(prefix)


__all__ = [
    "has_unescaped_comment",
    "is_position_commented",
]
