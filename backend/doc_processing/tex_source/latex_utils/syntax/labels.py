"""Source-faithful readers for literal LaTeX label commands."""

from __future__ import annotations

from dataclasses import dataclass

from .comments import CommentIndex
from .groups import (
    balanced_group_span,
    is_escaped,
    read_command_name,
    skip_tex_whitespace_and_comments,
)


@dataclass(frozen=True, slots=True)
class LatexLabelSpan:
    start: int
    end: int
    value: str


def latex_label_at(text: str, start: int) -> LatexLabelSpan | None:
    command = read_command_name(text, start)
    if command is None or command[0].casefold() != "label":
        return None
    group_start = skip_tex_whitespace_and_comments(text, command[1])
    group = balanced_group_span(text, group_start, "{", "}")
    if group is None:
        return None
    _, end = group
    value = text[group_start + 1 : end - 1].strip()
    return LatexLabelSpan(start=start, end=end, value=value) if value else None


def leading_latex_label(text: str, position: int) -> str | None:
    """Read a label after only TeX whitespace and comments."""

    start = skip_tex_whitespace_and_comments(text, position)
    label = latex_label_at(text, start)
    return label.value if label is not None else None


def scan_latex_labels(
    text: str,
    *,
    start: int = 0,
    end: int | None = None,
) -> tuple[LatexLabelSpan, ...]:
    """Return exact label spans outside comments and escaped commands."""

    limit = len(text) if end is None else min(end, len(text))
    comments = CommentIndex.from_text(text)
    labels: list[LatexLabelSpan] = []
    position = max(0, start)
    while True:
        command_start = text.find("\\", position, limit)
        if command_start < 0:
            break
        position = command_start + 1
        if comments.contains(command_start) or is_escaped(text, command_start):
            continue
        label = latex_label_at(text, command_start)
        if label is None or label.end > limit:
            continue
        labels.append(label)
        position = label.end
    return tuple(labels)


__all__ = [
    "LatexLabelSpan",
    "latex_label_at",
    "leading_latex_label",
    "scan_latex_labels",
]
