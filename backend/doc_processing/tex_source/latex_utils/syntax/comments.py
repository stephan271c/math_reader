"""Recognize TeX comment starts without tokenizing a whole document.

Percent signs start comments only when preceded by an even number of
backslashes; callers use this line-local contract to suppress matches inside
commented source while preserving offsets in the original text.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class CommentIndex:
    """Extraction-local comment membership index with original source offsets."""

    spans: tuple[tuple[int, int], ...]
    starts: tuple[int, ...]

    @classmethod
    def from_text(cls, text: str) -> CommentIndex:
        spans: list[tuple[int, int]] = []
        line_start = 0
        while line_start < len(text):
            line_end = text.find("\n", line_start)
            if line_end < 0:
                line_end = len(text)
            comment_start: int | None = None
            for position in range(line_start, line_end):
                if text[position] != "%":
                    continue
                backslashes = 0
                scan = position - 1
                while scan >= line_start and text[scan] == "\\":
                    backslashes += 1
                    scan -= 1
                if backslashes % 2 == 0:
                    comment_start = position + 1
                    break
            if comment_start is not None:
                # The historical prefix check treats the terminating newline
                # (or EOF boundary) as commented too.
                spans.append((comment_start, line_end + 1))
            line_start = line_end + 1
        canonical = tuple(spans)
        return cls(canonical, tuple(start for start, _ in canonical))

    def contains(self, pos: int) -> bool:
        index = bisect_right(self.starts, pos) - 1
        return index >= 0 and pos < self.spans[index][1]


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
    "CommentIndex",
    "has_unescaped_comment",
    "is_position_commented",
]
