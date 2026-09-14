"""Pure bounded rendering for one-indexed Markdown line windows."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


DEFAULT_LINE_WINDOW_LIMIT = 200
MAX_LINE_WINDOW_LIMIT = 2_000
MAX_LINE_WINDOW_LINE_CHARS = 5_000
MAX_LINE_WINDOW_TOTAL_CHARS = 50_000
_TRUNCATED_LINE_MARKER = "... [line truncated to fit total character limit]"


@dataclass(frozen=True, slots=True)
class LineWindow:
    total_lines: int
    end_line: int
    has_more: bool
    next_line: int | None
    truncated_by: Literal["line_limit", "total_chars"] | None
    text: str
    canonical_text: str


def render_line_window(
    lines: list[str],
    *,
    start_line: int,
    limit: int,
) -> LineWindow:
    """Render a bounded source-line window after caller-owned validation."""

    rendered: list[str] = []
    canonical_lines: list[str] = []
    rendered_chars = 0
    next_line = start_line
    truncated_by: Literal["line_limit", "total_chars"] | None = None
    source_lines_read = 0
    for line_number, line in enumerate(lines[start_line - 1 :], start=start_line):
        if source_lines_read >= limit:
            truncated_by = "line_limit"
            next_line = line_number
            break

        source_lines = [line]
        additional_chars = _additional_chars(len(rendered), source_lines)
        if rendered_chars + additional_chars > MAX_LINE_WINDOW_TOTAL_CHARS:
            truncated_by = "total_chars"
            if rendered:
                next_line = line_number
                break
            source_chars = max(
                MAX_LINE_WINDOW_TOTAL_CHARS - len(_TRUNCATED_LINE_MARKER),
                0,
            )
            shortened = f"{line[:source_chars]}{_TRUNCATED_LINE_MARKER}"
            rendered.append(shortened)
            canonical_lines.append(line[:source_chars])
            rendered_chars = len(shortened)
            source_lines_read += 1
            next_line = line_number + 1
            break

        rendered.extend(source_lines)
        canonical_lines.append(line)
        rendered_chars += additional_chars
        source_lines_read += 1
        next_line = line_number + 1

    total_lines = len(lines)
    has_more = next_line <= total_lines
    return LineWindow(
        total_lines=total_lines,
        end_line=next_line - 1,
        has_more=has_more,
        next_line=next_line if has_more else None,
        truncated_by=truncated_by,
        text="\n".join(rendered),
        canonical_text="\n".join(canonical_lines),
    )


def _additional_chars(existing_count: int, new_lines: list[str]) -> int:
    return sum(
        len(line) + (1 if existing_count > 0 or index > 0 else 0)
        for index, line in enumerate(new_lines)
    )


__all__ = [
    "DEFAULT_LINE_WINDOW_LIMIT",
    "LineWindow",
    "MAX_LINE_WINDOW_LIMIT",
    "MAX_LINE_WINDOW_LINE_CHARS",
    "MAX_LINE_WINDOW_TOTAL_CHARS",
    "render_line_window",
]
