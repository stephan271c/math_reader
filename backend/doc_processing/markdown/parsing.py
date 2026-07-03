"""Low-level markdown line, fence, and sentence span parsing.

All offsets produced here are zero-based character offsets into the original
markdown string, and spans are half-open ``[start, end)`` ranges.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

BLOCKQUOTE_PREFIX_RE = re.compile(r"^\s*(?:>\s*)+")
SENTENCE_BREAK_RE = re.compile(r"(?<=[.!?])(?:[\"')\]]*)\s+")


@dataclass(frozen=True, slots=True)
class MarkdownSentenceSpan:
    """Sentence-like markdown span backed by source offsets, not line numbers."""

    sentence_index: int
    start: int
    end: int
    text: str


@dataclass(frozen=True, slots=True)
class SourceLine:
    """One physical source line with raw text and a half-open offset span."""

    text: str
    raw: str
    start: int
    end: int


def normalize_fence_probe(line: str) -> str:
    return BLOCKQUOTE_PREFIX_RE.sub("", line)


def iter_lines(text: str) -> list[tuple[str, int, int]]:
    """Return ``(line_content, start_offset, end_offset)`` records."""
    return [(line.text, line.start, line.end) for line in iter_source_lines(text)]


def iter_source_lines(text: str) -> list[SourceLine]:
    """Return source lines with stripped text, raw text, and source offsets."""
    lines: list[SourceLine] = []
    offset = 0
    for raw_line in text.splitlines(keepends=True):
        start = offset
        end = offset + len(raw_line)
        lines.append(SourceLine(raw_line.rstrip("\r\n"), raw_line, start, end))
        offset = end
    if not lines and text == "":
        return []
    if offset < len(text):
        raw_line = text[offset:]
        lines.append(SourceLine(raw_line.rstrip("\r\n"), raw_line, offset, len(text)))
    return lines


def opening_fence(line: str) -> tuple[str, int] | None:
    """Return ``(marker_char, marker_len)`` if *line* opens a CommonMark fence."""
    indent = 0
    while indent < len(line) and line[indent] == " ":
        indent += 1
    if indent > 3:
        return None
    if indent < len(line) and line[indent] == "\t":
        return None
    if indent >= len(line) or line[indent] not in ("`", "~"):
        return None

    marker_char = line[indent]
    marker_len = 0
    while indent + marker_len < len(line) and line[indent + marker_len] == marker_char:
        marker_len += 1
    if marker_len < 3:
        return None

    rest = line[indent + marker_len :]
    if marker_char == "`" and "`" in rest:
        return None
    return marker_char, marker_len


def is_closing_fence(line: str, marker_char: str, marker_len: int) -> bool:
    indent = 0
    while indent < len(line) and line[indent] == " ":
        indent += 1
    if indent > 3:
        return False
    if indent < len(line) and line[indent] == "\t":
        return False

    marker_run = 0
    while indent + marker_run < len(line) and line[indent + marker_run] == marker_char:
        marker_run += 1
    if marker_run < marker_len:
        return False
    rest = line[indent + marker_run :]
    return not rest.strip()


class FenceTracker:
    """Tracks fenced code block state across lines."""

    def __init__(self) -> None:
        self._marker: tuple[str, int] | None = None

    @property
    def inside_fence(self) -> bool:
        return self._marker is not None

    def consume(self, line: str) -> bool:
        """Update fence state for one line; return True if line is fence-scoped."""
        probe = normalize_fence_probe(line)

        if self._marker is not None:
            if is_closing_fence(probe, self._marker[0], self._marker[1]):
                self._marker = None
            return True

        opening = opening_fence(probe)
        if opening:
            self._marker = opening
            return True
        return False


def is_display_math_start(line: str) -> bool:
    stripped = line.strip()
    return stripped.startswith("$$") or stripped.startswith("\\[")


def is_display_math_end(line: str) -> bool:
    stripped = line.strip()
    return stripped.endswith("$$") or stripped.endswith("\\]")


def split_sentence_text(text: str) -> list[str]:
    """Split sentence-like text while preserving closing quotes/brackets."""
    if not text:
        return []

    starts = [0]
    for match in SENTENCE_BREAK_RE.finditer(text):
        boundary = match.end()
        if 0 < boundary < len(text):
            starts.append(boundary)

    parts: list[str] = []
    for index, start in enumerate(starts):
        end = starts[index + 1] if index + 1 < len(starts) else len(text)
        part = text[start:end].strip()
        if part:
            parts.append(part)
    return parts


def split_markdown_sentences(markdown_text: str) -> list[MarkdownSentenceSpan]:
    """Split markdown into source-backed spans without splitting fences or math."""
    if not markdown_text:
        return []

    segments: list[tuple[int, int]] = []
    fence_marker: tuple[str, int] | None = None
    current_start: int | None = None
    current_end = 0

    for line_text, line_start, line_end in iter_lines(markdown_text):
        probe = normalize_fence_probe(line_text)

        if fence_marker is not None:
            if current_start is None:
                current_start = line_start
            current_end = line_end
            if is_closing_fence(probe, fence_marker[0], fence_marker[1]):
                fence_marker = None
            continue

        opening = opening_fence(probe)
        if opening:
            if current_start is not None:
                segments.append((current_start, current_end))
            fence_marker = opening
            current_start = line_start
            current_end = line_end
            continue

        if not line_text.strip():
            if current_start is not None:
                segments.append((current_start, current_end))
                current_start = None
            continue

        if current_start is None:
            current_start = line_start
        current_end = line_end

    if current_start is not None:
        segments.append((current_start, current_end))
    if fence_marker is not None and current_start is not None:
        if not segments or segments[-1] != (current_start, current_end):
            segments.append((current_start, current_end))

    spans: list[MarkdownSentenceSpan] = []
    sentence_index = 0

    for segment_start, segment_end in segments:
        segment_text = markdown_text[segment_start:segment_end]
        first_line = segment_text.split("\n", 1)[0] if segment_text else ""
        probe = normalize_fence_probe(first_line)

        if opening_fence(probe) is not None or is_display_math_start(first_line):
            trimmed = segment_text.strip()
            if trimmed:
                trim_start = segment_start + segment_text.index(trimmed[0])
                spans.append(
                    MarkdownSentenceSpan(
                        sentence_index=sentence_index,
                        start=trim_start,
                        end=trim_start + len(trimmed),
                        text=trimmed,
                    )
                )
                sentence_index += 1
            continue

        starts = [0]
        for match in SENTENCE_BREAK_RE.finditer(segment_text):
            boundary = match.end()
            if 0 < boundary < len(segment_text):
                starts.append(boundary)

        for index, start in enumerate(starts):
            end = starts[index + 1] if index + 1 < len(starts) else len(segment_text)
            raw = segment_text[start:end]
            trimmed = raw.strip()
            if not trimmed:
                continue
            leading = len(raw) - len(raw.lstrip())
            abs_start = segment_start + start + leading
            spans.append(
                MarkdownSentenceSpan(
                    sentence_index=sentence_index,
                    start=abs_start,
                    end=abs_start + len(trimmed),
                    text=trimmed,
                )
            )
            sentence_index += 1

    return spans
