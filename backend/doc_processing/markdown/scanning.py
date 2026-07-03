"""Classify markdown source lines while preserving source coordinate metadata.

Scan records carry zero-based character offsets through ``SourceLine``. Any
user-facing citation line numbers derived from scan order are one-based and are
not stored on these records.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from enum import Enum

from doc_processing.markdown.parsing import (
    SourceLine,
    is_closing_fence,
    iter_source_lines,
    normalize_fence_probe,
    opening_fence,
)

logger = logging.getLogger(__name__)

ATX_HEADING_RE = re.compile(r"^\s{0,3}(#{1,6})\s+(.*?)\s*(?:#+\s*)?$")
SETEXT_H1_RE = re.compile(r"^=+\s*$")
SETEXT_H2_RE = re.compile(r"^-+\s*$")
THEMATIC_BREAK_RE = re.compile(
    r"^\s{0,3}(?:(?:-\s*){3,}|(?:\*\s*){3,}|(?:_\s*){3,})\s*$"
)


class MarkdownLineRole(str, Enum):
    FRONT_MATTER_DELIMITER = "front_matter_delimiter"
    FRONT_MATTER_CONTENT = "front_matter_content"
    FENCE_DELIMITER = "fence_delimiter"
    FENCE_CONTENT = "fence_content"
    ATX_HEADING = "atx_heading"
    SETEXT_HEADING_TEXT = "setext_heading_text"
    SETEXT_HEADING_UNDERLINE = "setext_heading_underline"
    THEMATIC_BREAK = "thematic_break"
    BLANK = "blank"
    CONTENT = "content"


@dataclass(frozen=True, slots=True)
class MarkdownLineRecord:
    """A scanned line role plus markdown state needed by structure builders."""

    line: SourceLine
    role: MarkdownLineRole
    in_fence: bool = False
    in_front_matter: bool = False
    fence_delimiter: str | None = None
    fence_marker_len: int | None = None
    heading_level: int | None = None
    heading_text: str | None = None


@dataclass(frozen=True, slots=True)
class MarkdownScan:
    """Single-pass markdown scan over the original text and physical lines."""

    text: str
    lines: list[SourceLine]
    records: list[MarkdownLineRecord]


def parse_atx_heading(line: str) -> tuple[int, str] | None:
    match = ATX_HEADING_RE.match(line)
    return (len(match.group(1)), match.group(2).strip()) if match else None


def setext_heading_level(line: str) -> int | None:
    if SETEXT_H1_RE.match(line):
        return 1
    if SETEXT_H2_RE.match(line):
        return 2
    return None


def _front_matter_end_index(lines: list[SourceLine]) -> int | None:
    if not lines or lines[0].text.strip() != "---":
        return None
    for index in range(1, len(lines)):
        if lines[index].text.strip() in ("---", "..."):
            return index
    logger.warning("Unclosed YAML front matter; treating as regular content.")
    return None


def _record(
    line: SourceLine,
    role: MarkdownLineRole,
    *,
    in_fence: bool = False,
    in_front_matter: bool = False,
    fence_delimiter: str | None = None,
    fence_marker_len: int | None = None,
    heading_level: int | None = None,
    heading_text: str | None = None,
) -> MarkdownLineRecord:
    return MarkdownLineRecord(
        line=line,
        role=role,
        in_fence=in_fence,
        in_front_matter=in_front_matter,
        fence_delimiter=fence_delimiter,
        fence_marker_len=fence_marker_len,
        heading_level=heading_level,
        heading_text=heading_text,
    )


def scan_markdown(text: str) -> MarkdownScan:
    """Classify markdown lines without rewriting text or repairing offsets."""

    lines = iter_source_lines(text)
    records: list[MarkdownLineRecord] = []

    front_matter_end = _front_matter_end_index(lines)
    index = 0
    if front_matter_end is not None:
        for front_index in range(front_matter_end + 1):
            line = lines[front_index]
            role = (
                MarkdownLineRole.FRONT_MATTER_DELIMITER
                if front_index in (0, front_matter_end)
                else MarkdownLineRole.FRONT_MATTER_CONTENT
            )
            records.append(_record(line, role, in_front_matter=True))
        index = front_matter_end + 1

    fence_marker: tuple[str, int] | None = None
    while index < len(lines):
        line = lines[index]
        probe = normalize_fence_probe(line.text)

        if fence_marker is not None:
            if is_closing_fence(probe, fence_marker[0], fence_marker[1]):
                records.append(
                    _record(
                        line,
                        MarkdownLineRole.FENCE_DELIMITER,
                        in_fence=True,
                        fence_delimiter="closing",
                        fence_marker_len=fence_marker[1],
                    )
                )
                fence_marker = None
            else:
                records.append(
                    _record(line, MarkdownLineRole.FENCE_CONTENT, in_fence=True)
                )
            index += 1
            continue

        opening = opening_fence(probe)
        if opening is not None:
            fence_marker = opening
            records.append(
                _record(
                    line,
                    MarkdownLineRole.FENCE_DELIMITER,
                    in_fence=True,
                    fence_delimiter="opening",
                    fence_marker_len=opening[1],
                )
            )
            index += 1
            continue

        if not line.text.strip():
            records.append(_record(line, MarkdownLineRole.BLANK))
            index += 1
            continue

        atx_heading = parse_atx_heading(line.text)
        if atx_heading is not None:
            level, heading = atx_heading
            records.append(
                _record(
                    line,
                    MarkdownLineRole.ATX_HEADING,
                    heading_level=level,
                    heading_text=heading,
                )
            )
            index += 1
            continue

        if index + 1 < len(lines):
            next_line = lines[index + 1]
            setext_level = setext_heading_level(next_line.text)
            if setext_level is not None:
                records.append(
                    _record(
                        line,
                        MarkdownLineRole.SETEXT_HEADING_TEXT,
                        heading_level=setext_level,
                        heading_text=line.text.strip(),
                    )
                )
                records.append(
                    _record(
                        next_line,
                        MarkdownLineRole.SETEXT_HEADING_UNDERLINE,
                        heading_level=setext_level,
                        heading_text=line.text.strip(),
                    )
                )
                index += 2
                continue

        if THEMATIC_BREAK_RE.match(line.text):
            records.append(_record(line, MarkdownLineRole.THEMATIC_BREAK))
            index += 1
            continue

        records.append(_record(line, MarkdownLineRole.CONTENT))
        index += 1

    return MarkdownScan(text=text, lines=lines, records=records)


__all__ = [
    "ATX_HEADING_RE",
    "MarkdownLineRecord",
    "MarkdownLineRole",
    "MarkdownScan",
    "SETEXT_H1_RE",
    "SETEXT_H2_RE",
    "THEMATIC_BREAK_RE",
    "parse_atx_heading",
    "scan_markdown",
    "setext_heading_level",
]
