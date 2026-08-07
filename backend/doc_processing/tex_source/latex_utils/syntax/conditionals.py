"""Conservative branch classification for literal TeX conditionals."""

from __future__ import annotations

import re
from typing import Literal

from .comments import CommentIndex


_COMMAND_RE = re.compile(r"\\(?P<name>[A-Za-z]+|.)", re.DOTALL)


def _strip_comments(text: str) -> str:
    chars = list(text)
    for start, end in CommentIndex.from_text(text).spans:
        for position in range(start - 1, min(end, len(chars))):
            if chars[position] not in "\n\r":
                chars[position] = " "
    return "".join(chars)


def unsafe_conditional_spans(text: str) -> tuple[tuple[int, int], ...]:
    """Return branches that are inactive or cannot be evaluated safely."""

    masked = _strip_comments(text)
    stack: list[tuple[Literal["true", "false", "unknown"], int, bool]] = []
    spans: list[tuple[int, int]] = []
    skip_newif_name = False

    def close_branch(end: int) -> None:
        mode, start, in_else = stack[-1]
        active = (mode == "true" and not in_else) or (mode == "false" and in_else)
        if not active and start < end:
            spans.append((start, end))

    for command in _COMMAND_RE.finditer(masked):
        name = command.group("name")
        if skip_newif_name:
            skip_newif_name = False
            continue
        if name == "newif":
            skip_newif_name = True
            continue
        if name == "else" and stack:
            close_branch(command.start())
            mode, _, _ = stack[-1]
            stack[-1] = (mode, command.end(), True)
            continue
        if name == "fi" and stack:
            close_branch(command.start())
            stack.pop()
            continue
        if name.startswith("if") and name not in {"iff", "ifthenelse"}:
            mode: Literal["true", "false", "unknown"] = (
                "true"
                if name == "iftrue"
                else "false"
                if name == "iffalse"
                else "unknown"
            )
            stack.append((mode, command.end(), False))
    while stack:
        close_branch(len(masked))
        stack.pop()
    return tuple(sorted(spans))


__all__ = ["unsafe_conditional_spans"]
