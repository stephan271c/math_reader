"""Build markdown structure from scanned lines using source offset contracts.

Blocks, sections, protected spans, and boundary positions all use zero-based
half-open offsets into the original markdown text.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from typing import Any, Sequence

from doc_processing.markdown.parsing import SENTENCE_BREAK_RE, SourceLine
from doc_processing.markdown.scanning import (
    MarkdownLineRole,
    MarkdownScan,
    scan_markdown,
)


@dataclass(frozen=True, slots=True)
class MarkdownBlock:
    """Canonical markdown block span classified from the scanner."""

    start: int
    end: int
    kind: str
    heading_level: int | None = None
    heading_text: str | None = None


@dataclass(frozen=True, slots=True)
class ProtectedSpan:
    """Source span that chunk planning must not split through."""

    start: int
    end: int
    kind: str
    payload: dict[str, Any] | None = None


@dataclass(slots=True)
class Section:
    """Heading-scoped markdown section with exact source text coordinates."""

    heading: str
    level: int
    text: str
    source_start: int = 0
    source_end: int = 0
    heading_start: int | None = None
    heading_end: int | None = None
    body_start: int = 0
    body_end: int = 0
    source_text: str | None = None

    @property
    def heading_prefix(self) -> str:
        stripped_heading = self.heading.strip()
        if not stripped_heading:
            return ""
        level = max(1, min(self.level, 6))
        return f"{'#' * level} {stripped_heading}"

    def render(self, body_override: str | None = None) -> str:
        heading = self.heading_prefix
        body = self.text if body_override is None else body_override
        return f"{heading}\n\n{body}" if heading and body else heading or body

    @property
    def resolved_source_text(self) -> str:
        return self.source_text if self.source_text is not None else self.render()

    def validate_source_text(self, structure_text: str) -> None:
        source_text = self.resolved_source_text
        if not source_text:
            return

        source_start = self.source_start
        source_end = self.source_end
        if (
            source_start < 0
            or source_end > len(structure_text)
            or source_end <= source_start
        ):
            raise ValueError(
                "Markdown section source offsets are invalid for "
                f"{self.heading!r}: source_start={source_start}, "
                f"source_end={source_end}, source_text_len={len(source_text)}, "
                f"document_len={len(structure_text)}"
            )

        if structure_text[source_start:source_end] != source_text:
            raise ValueError(
                "Markdown section source offsets do not match source text for "
                f"{self.heading!r}: source_start={source_start}, "
                f"source_end={source_end}, source_text_len={len(source_text)}, "
                f"document_len={len(structure_text)}"
            )


@dataclass(frozen=True, slots=True)
class MarkdownStructure:
    """Parsed markdown shape shared by section splitting and chunk planning."""

    text: str
    lines: list[SourceLine]
    blocks: list[MarkdownBlock]
    sections: list[Section]
    boundary_positions: dict[str, list[int]]
    protected_spans: list[ProtectedSpan]


def collect_fence_spans(text: str) -> list[ProtectedSpan]:
    return collect_fence_spans_from_scan(scan_markdown(text))


def collect_fence_spans_from_scan(scan: MarkdownScan) -> list[ProtectedSpan]:
    spans: list[ProtectedSpan] = []
    fence_start: int | None = None

    for record in scan.records:
        if not record.in_fence:
            continue

        if fence_start is None:
            fence_start = record.line.start
        if record.fence_delimiter == "closing":
            spans.append(ProtectedSpan(fence_start, record.line.end, "fence"))
            fence_start = None

    if fence_start is not None:
        spans.append(ProtectedSpan(fence_start, len(scan.text), "fence"))
    return spans


def collect_markdown_blocks(text: str) -> list[MarkdownBlock]:
    return collect_markdown_blocks_from_scan(scan_markdown(text))


def collect_markdown_blocks_from_scan(scan: MarkdownScan) -> list[MarkdownBlock]:
    blocks: list[MarkdownBlock] = []
    paragraph_start: int | None = None
    paragraph_end = 0
    index = 0

    def flush_paragraph() -> None:
        nonlocal paragraph_start, paragraph_end
        if paragraph_start is not None and paragraph_end > paragraph_start:
            blocks.append(MarkdownBlock(paragraph_start, paragraph_end, "paragraph"))
        paragraph_start = None
        paragraph_end = 0

    def collect_consecutive(role_check: str) -> MarkdownBlock:
        nonlocal index
        start = scan.records[index].line.start
        end = scan.records[index].line.end
        if role_check == "fence":
            while index + 1 < len(scan.records):
                if scan.records[index].fence_delimiter == "closing":
                    break
                next_record = scan.records[index + 1]
                if not next_record.in_fence:
                    break
                index += 1
                end = next_record.line.end
            index += 1
            return MarkdownBlock(start, end, role_check)

        while index + 1 < len(scan.records):
            next_record = scan.records[index + 1]
            if role_check == "front_matter" and not next_record.in_front_matter:
                break
            index += 1
            end = next_record.line.end
        index += 1
        return MarkdownBlock(start, end, role_check)

    while index < len(scan.records):
        record = scan.records[index]
        line = record.line

        if record.in_front_matter:
            flush_paragraph()
            blocks.append(collect_consecutive("front_matter"))
            continue

        if record.in_fence:
            flush_paragraph()
            blocks.append(collect_consecutive("fence"))
            continue

        if record.role == MarkdownLineRole.BLANK:
            flush_paragraph()
            index += 1
            continue

        if record.role == MarkdownLineRole.ATX_HEADING:
            flush_paragraph()
            blocks.append(
                MarkdownBlock(
                    line.start,
                    line.end,
                    "heading",
                    heading_level=record.heading_level,
                    heading_text=record.heading_text,
                )
            )
            index += 1
            continue

        if record.role == MarkdownLineRole.SETEXT_HEADING_TEXT:
            flush_paragraph()
            heading_end = _setext_heading_end(scan, index, line.end)
            blocks.append(
                MarkdownBlock(
                    line.start,
                    heading_end,
                    "heading",
                    heading_level=record.heading_level,
                    heading_text=record.heading_text,
                )
            )
            index += 2 if heading_end != line.end else 1
            continue

        if record.role == MarkdownLineRole.SETEXT_HEADING_UNDERLINE:
            index += 1
            continue

        if record.role == MarkdownLineRole.THEMATIC_BREAK:
            flush_paragraph()
            blocks.append(MarkdownBlock(line.start, line.end, "thematic_break"))
            index += 1
            continue

        if paragraph_start is None:
            paragraph_start = line.start
        paragraph_end = line.end
        index += 1

    flush_paragraph()
    return blocks


def parse_markdown_sections(text: str) -> list[Section]:
    return parse_markdown_sections_from_scan(scan_markdown(text))


def parse_markdown_sections_from_scan(scan: MarkdownScan) -> list[Section]:
    """Group scanned lines into heading sections while preserving source slices."""

    sections: list[Section] = []
    current_heading: str | None = None
    current_level = 1
    current_source_start = 0
    current_heading_start: int | None = None
    current_heading_end: int | None = None
    current_body_start = 0

    def flush_section(source_end: int) -> None:
        text_body = scan.text[current_body_start:source_end].strip("\n")
        if current_heading or text_body:
            sections.append(
                Section(
                    heading=(current_heading or "").strip(),
                    level=max(1, min(current_level, 6)),
                    text=text_body,
                    source_start=current_source_start,
                    source_end=source_end,
                    heading_start=current_heading_start,
                    heading_end=current_heading_end,
                    body_start=current_body_start,
                    body_end=source_end,
                    source_text=scan.text[current_source_start:source_end],
                )
            )

    index = 0
    while index < len(scan.records) and scan.records[index].in_front_matter:
        index += 1

    while index < len(scan.records):
        record = scan.records[index]
        source_line = record.line
        line_start = source_line.start
        line_end = source_line.end

        if record.in_fence:
            index += 1
            continue

        if record.role == MarkdownLineRole.ATX_HEADING:
            flush_section(line_start)
            current_level = record.heading_level or 1
            current_heading = record.heading_text or ""
            current_source_start = line_start
            current_heading_start = line_start
            current_heading_end = line_end
            current_body_start = line_end
            index += 1
            continue

        if record.role == MarkdownLineRole.SETEXT_HEADING_TEXT:
            flush_section(line_start)
            current_level = record.heading_level or 1
            current_heading = record.heading_text or ""
            current_source_start = line_start
            current_heading_start = line_start
            current_heading_end = _setext_heading_end(scan, index, line_end)
            current_body_start = current_heading_end
            index += 2 if current_heading_end != line_end else 1
            continue

        index += 1

    flush_section(len(scan.text))
    return sections


def collect_boundary_positions(text: str) -> dict[str, list[int]]:
    return collect_boundary_positions_from_scan(scan_markdown(text))


def collect_boundary_positions_from_scan(scan: MarkdownScan) -> dict[str, list[int]]:
    """Collect legal chunk cut positions by priority kind.

    Positions are source offsets, not line numbers; sentence boundaries inside
    front matter and fenced code are excluded from the cut set.
    """

    headings: set[int] = set()
    paragraphs: set[int] = set()
    lines: set[int] = set()
    prev_blank = True

    for record in scan.records:
        if record.in_front_matter:
            prev_blank = True
            continue

        if record.in_fence:
            if record.fence_delimiter == "opening" and record.line.start > 0:
                # Protected spans still prevent cuts inside fences. Opening
                # offsets are legal boundaries between neighboring protected
                # blocks, including adjacent fenced blocks.
                lines.add(record.line.start)
                if prev_blank:
                    paragraphs.add(record.line.start)
            prev_blank = False
            continue

        if record.role == MarkdownLineRole.BLANK:
            prev_blank = True
            continue

        if record.role == MarkdownLineRole.SETEXT_HEADING_UNDERLINE:
            prev_blank = False
            continue

        start = record.line.start
        if start > 0:
            lines.add(start)
        if prev_blank and start > 0:
            paragraphs.add(start)
        prev_blank = False

        if record.role in (
            MarkdownLineRole.ATX_HEADING,
            MarkdownLineRole.SETEXT_HEADING_TEXT,
        ):
            headings.add(start)

    excluded_spans = sorted(
        [
            *collect_fence_spans_from_scan(scan),
            *_front_matter_spans_from_scan(scan),
        ],
        key=lambda span: (span.start, span.end),
    )
    excluded_starts = [span.start for span in excluded_spans]
    sentences: set[int] = set()
    for match in SENTENCE_BREAK_RE.finditer(scan.text):
        position = match.end()
        if 0 < position < len(scan.text) and not _span_contains(
            excluded_spans, excluded_starts, position
        ):
            sentences.add(position)

    return {
        "heading": sorted(headings),
        "paragraph": sorted(paragraphs),
        "line": sorted(lines),
        "sentence": sorted(sentences),
    }


def _front_matter_spans_from_scan(scan: MarkdownScan) -> list[ProtectedSpan]:
    spans: list[ProtectedSpan] = []
    start: int | None = None
    end = 0
    for record in scan.records:
        if record.in_front_matter:
            if start is None:
                start = record.line.start
            end = record.line.end
            continue
        if start is not None:
            spans.append(ProtectedSpan(start, end, "front_matter"))
            start = None
    if start is not None:
        spans.append(ProtectedSpan(start, end, "front_matter"))
    return spans


def _setext_heading_end(scan: MarkdownScan, index: int, default: int) -> int:
    if (
        index + 1 < len(scan.records)
        and scan.records[index + 1].role == MarkdownLineRole.SETEXT_HEADING_UNDERLINE
    ):
        return scan.records[index + 1].line.end
    return default


def _span_contains(
    spans: Sequence[ProtectedSpan], starts: Sequence[int], position: int
) -> bool:
    if not spans:
        return False
    idx = bisect_right(starts, position) - 1
    if idx < 0:
        return False
    span = spans[idx]
    return span.start < position < span.end


__all__ = [
    "MarkdownBlock",
    "MarkdownStructure",
    "ProtectedSpan",
    "Section",
    "collect_boundary_positions",
    "collect_boundary_positions_from_scan",
    "collect_fence_spans",
    "collect_fence_spans_from_scan",
    "collect_markdown_blocks",
    "collect_markdown_blocks_from_scan",
    "parse_markdown_sections",
    "parse_markdown_sections_from_scan",
]
