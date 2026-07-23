"""Line-position and neighbor-context helpers for statement snippets.

Line numbers returned here are one-based for downstream citation/context
payloads, while positions passed in remain zero-based source offsets.
"""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Sequence

from .proof import line_has_statement_delimiter


def line_positions(text: str) -> tuple[list[str], list[int]]:
    lines = text.split("\n")
    positions: list[int] = []
    cumulative = 0
    for line in lines:
        positions.append(cumulative)
        cumulative += len(line) + 1
    return lines, positions


def line_number_from_pos(line_positions: Sequence[int], pos: int) -> int:
    return bisect_right(line_positions, pos)


def _sanitize_line_context(line: str | None) -> str:
    if line is None:
        return ""
    return line.strip()


def extract_line_context(lines: Sequence[str], line_number: int) -> dict[str, str]:
    """Return nearby text without bleeding across statement/proof delimiters."""
    idx = line_number - 1
    prev_line = lines[idx - 1] if idx - 1 >= 0 else None
    curr_line = lines[idx] if 0 <= idx < len(lines) else ""
    next_line = lines[idx + 1] if idx + 1 < len(lines) else None

    if prev_line is not None and line_has_statement_delimiter(prev_line):
        prev_line = ""
    if next_line is not None and line_has_statement_delimiter(next_line):
        next_line = ""

    return {
        "prev": _sanitize_line_context(prev_line),
        "line": _sanitize_line_context(curr_line),
        "next": _sanitize_line_context(next_line),
    }


__all__ = [
    "extract_line_context",
    "line_number_from_pos",
    "line_positions",
]
