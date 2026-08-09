"""Bounded classification for literal and primitive TeX conditionals."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Literal

from .comments import CommentIndex
from .definitions import collect_latex_definition_spans
from .math_spans import collect_latex_protected_spans
from .spans import is_position_in_spans, merge_spans


_COMMAND_RE = re.compile(r"\\(?P<name>[A-Za-z]+|.)", re.DOTALL)
_DYNAMIC_CONDITIONAL_PRIMITIVES = frozenset(
    {
        "if",
        "ifcase",
        "ifcat",
        "ifcsname",
        "ifdefined",
        "ifdim",
        "ifeof",
        "iffontchar",
        "ifhbox",
        "ifhmode",
        "ifinner",
        "ifmmode",
        "ifnum",
        "ifodd",
        "ifvoid",
        "ifvbox",
        "ifvmode",
        "ifx",
    }
)


@dataclass(frozen=True, slots=True)
class ConditionalScan:
    inactive_spans: tuple[tuple[int, int], ...]
    uncertain_spans: tuple[tuple[int, int], ...]


def is_conditional_primitive(name: str) -> bool:
    """Return whether a control word is a TeX conditional primitive."""

    return name in {"iffalse", "iftrue"} or name in _DYNAMIC_CONDITIONAL_PRIMITIVES


def _strip_comments(text: str) -> str:
    chars = list(text)
    for start, end in CommentIndex.from_text(text).spans:
        for position in range(start - 1, min(end, len(chars))):
            if chars[position] not in "\n\r":
                chars[position] = " "
    return "".join(chars)


def scan_conditionals(text: str) -> ConditionalScan:
    """Classify only branches whose primitive meaning is statically known.

    Literal ``\\iffalse``/``\\iftrue`` branches can prove inactivity. Dynamic
    primitives are recorded as uncertainty but never suppress source. User and
    package commands that merely begin with ``if`` are ordinary control words.
    Definition and protected spans are ignored so macro setup cannot leave a
    phantom conditional open across the remainder of a file.
    """

    comment_index = CommentIndex.from_text(text)
    ignored_spans = merge_spans(
        collect_latex_definition_spans(text, is_commented=comment_index.contains)
        + collect_latex_protected_spans(text, is_commented=comment_index.contains)
    )
    masked = _strip_comments(text)
    stack: list[tuple[Literal["true", "false", "unknown"], int, bool, int]] = []
    inactive: list[tuple[int, int]] = []
    uncertain: list[tuple[int, int]] = []
    expect_newif_name = False
    declared_conditionals: set[str] = set()

    def close_branch(end: int) -> None:
        mode, start, in_else, conditional_start = stack[-1]
        if mode == "unknown":
            if conditional_start < end:
                uncertain.append((conditional_start, end))
            return
        active = (mode == "true" and not in_else) or (mode == "false" and in_else)
        if not active and start < end:
            inactive.append((start, end))

    for command in _COMMAND_RE.finditer(masked):
        if is_position_in_spans(ignored_spans, command.start()):
            continue
        name = command.group("name")
        if expect_newif_name:
            expect_newif_name = False
            if name.startswith("if"):
                declared_conditionals.add(name)
            continue
        if name == "newif":
            expect_newif_name = True
            continue
        if name == "else" and stack:
            close_branch(command.start())
            mode, _, _, conditional_start = stack[-1]
            stack[-1] = (mode, command.end(), True, conditional_start)
            continue
        if name == "fi" and stack:
            close_branch(command.start())
            stack.pop()
            continue
        if not is_conditional_primitive(name) and name not in declared_conditionals:
            continue
        mode: Literal["true", "false", "unknown"] = (
            "true" if name == "iftrue" else "false" if name == "iffalse" else "unknown"
        )
        stack.append((mode, command.end(), False, command.start()))
    while stack:
        close_branch(len(masked))
        stack.pop()
    return ConditionalScan(tuple(sorted(inactive)), tuple(sorted(uncertain)))


def unsafe_conditional_spans(text: str) -> tuple[tuple[int, int], ...]:
    """Compatibility projection for branches proven inactive."""

    return scan_conditionals(text).inactive_spans


__all__ = [
    "ConditionalScan",
    "is_conditional_primitive",
    "scan_conditionals",
    "unsafe_conditional_spans",
]
