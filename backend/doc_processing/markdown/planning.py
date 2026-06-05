from __future__ import annotations

import logging
import re
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, NamedTuple, Sequence

from doc_processing.markdown.parsing import (
    FenceTracker,
    SENTENCE_BREAK_RE,
    SourceLine,
    is_closing_fence,
    iter_source_lines,
    normalize_fence_probe,
    opening_fence,
)
from doc_processing.text_spans import TextSpan, trim_text_span

logger = logging.getLogger(__name__)

ATX_HEADING_RE = re.compile(r"^\s{0,3}(#{1,6})\s+(.*?)\s*(?:#+\s*)?$")
SETEXT_H1_RE = re.compile(r"^=+\s*$")
SETEXT_H2_RE = re.compile(r"^-+\s*$")
THEMATIC_BREAK_RE = re.compile(
    r"^\s{0,3}(?:(?:-\s*){3,}|(?:\*\s*){3,}|(?:_\s*){3,})\s*$"
)
DEFAULT_BOUNDARY_PRIORITY = ("heading", "paragraph", "line", "sentence")
DEFAULT_CHUNK_LIMIT = 30_000
PROTECTED_BLOCK_KEYWORDS = (
    "Definition",
    "Notation",
    "Algorithm",
    "Example",
    "Remark",
    "Assumption",
    "Observation",
    "Lemma",
    "Proposition",
    "Theorem",
    "Corollary",
    "Conjecture",
    "Claim",
    "Problem",
    "Exercise",
    "Proof",
    "Case",
)
THEOREM_LIKE_KEYWORDS = frozenset(
    keyword.lower()
    for keyword in (
        "Lemma",
        "Proposition",
        "Theorem",
        "Corollary",
        "Conjecture",
        "Claim",
    )
)
PROOF_CONTINUATION_KEYWORDS = frozenset({"case"})
PROTECTED_BLOCK_MAX_MULTIPLIER = 3
PROTECTED_BLOCK_MAX_PARAGRAPHS = 20

_keyword_pattern = "|".join(re.escape(keyword) for keyword in PROTECTED_BLOCK_KEYWORDS)
PROTECTED_BLOCK_KEYWORD_RE = re.compile(
    rf"^\s*(?:[-*+]\s+)?(?:>\s*)*(?:\*\*|__)?(?:\d+(?:\.\d+)*\.?\s+)?(?P<keyword>{_keyword_pattern})\b",
    re.IGNORECASE,
)
PROOF_END_RE = re.compile(
    r"(?:\u25a1|\u220e|\\qed\b|Q\.?\s*E\.?\s*D\.?)\s*$", re.IGNORECASE
)


@dataclass(frozen=True, slots=True)
class MarkdownBlock:
    start: int
    end: int
    kind: str
    heading_level: int | None = None
    heading_text: str | None = None


@dataclass(frozen=True, slots=True)
class ProtectedSpan:
    start: int
    end: int
    kind: str
    payload: dict[str, Any] | None = None


@dataclass(slots=True)
class Section:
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


@dataclass(frozen=True, slots=True)
class MarkdownStructure:
    text: str
    lines: list[SourceLine]
    blocks: list[MarkdownBlock]
    sections: list[Section]
    boundary_positions: dict[str, list[int]]
    protected_spans: list[ProtectedSpan]


@dataclass(frozen=True, slots=True)
class LogicalBlockSpan:
    text: str
    start: int
    end: int
    is_protected: bool = False


@dataclass(frozen=True, slots=True)
class ChunkSpan:
    start: int
    end: int
    oversized: bool = False


@dataclass(frozen=True, slots=True)
class ChunkPlan:
    spans: list[ChunkSpan]
    boundary_positions: dict[str, list[int]]
    protected_spans: list[ProtectedSpan]


class ParagraphInfo(NamedTuple):
    keyword: str | None
    is_header: bool
    is_fenced: bool
    is_thematic_break: bool


def parse_atx_heading(line: str) -> tuple[int, str] | None:
    match = ATX_HEADING_RE.match(line)
    return (len(match.group(1)), match.group(2).strip()) if match else None


def setext_heading_level(line: str) -> int | None:
    if SETEXT_H1_RE.match(line):
        return 1
    if SETEXT_H2_RE.match(line):
        return 2
    return None


def collect_fence_spans(text: str) -> list[ProtectedSpan]:
    spans: list[ProtectedSpan] = []
    marker: tuple[str, int] | None = None
    fence_start: int | None = None

    for source_line in iter_source_lines(text):
        probe = normalize_fence_probe(source_line.text)
        if marker is not None:
            if is_closing_fence(probe, marker[0], marker[1]):
                spans.append(
                    ProtectedSpan(
                        fence_start if fence_start is not None else source_line.start,
                        source_line.end,
                        "fence",
                    )
                )
                marker = None
                fence_start = None
            continue

        opening = opening_fence(probe)
        if opening:
            marker = opening
            fence_start = source_line.start

    if marker is not None and fence_start is not None:
        spans.append(ProtectedSpan(fence_start, len(text), "fence"))
    return spans


def _is_escaped(text: str, position: int) -> bool:
    slash_count = 0
    cursor = position - 1
    while cursor >= 0 and text[cursor] == "\\":
        slash_count += 1
        cursor -= 1
    return slash_count % 2 == 1


def _advance_past_spans(spans: Sequence[ProtectedSpan], position: int) -> int:
    for span in spans:
        if span.start <= position < span.end:
            return span.end
        if span.start > position:
            return position
    return position


def _find_closing_math(
    text: str,
    start: int,
    delimiter: str,
    *,
    allow_newlines: bool,
    excluded: Sequence[ProtectedSpan],
) -> int | None:
    cursor = start
    while cursor < len(text):
        advanced = _advance_past_spans(excluded, cursor)
        if advanced != cursor:
            cursor = advanced
            continue

        if not allow_newlines and text[cursor] in "\r\n":
            return None

        if text.startswith(delimiter, cursor) and not _is_escaped(text, cursor):
            return cursor
        cursor += 1
    return None


def collect_math_spans(
    text: str, *, excluded: Sequence[ProtectedSpan] | None = None
) -> list[ProtectedSpan]:
    excluded_spans = sorted(excluded or [], key=lambda span: (span.start, span.end))
    spans: list[ProtectedSpan] = []
    cursor = 0

    while cursor < len(text):
        advanced = _advance_past_spans(excluded_spans, cursor)
        if advanced != cursor:
            cursor = advanced
            continue

        if text.startswith("$$", cursor) and not _is_escaped(text, cursor):
            end = _find_closing_math(
                text,
                cursor + 2,
                "$$",
                allow_newlines=True,
                excluded=excluded_spans,
            )
            if end is not None:
                spans.append(ProtectedSpan(cursor, end + 2, "display_math"))
                cursor = end + 2
                continue

        if (
            text[cursor] == "$"
            and not text.startswith("$$", cursor)
            and not _is_escaped(text, cursor)
            and cursor + 1 < len(text)
            and not text[cursor + 1].isspace()
        ):
            end = _find_closing_math(
                text,
                cursor + 1,
                "$",
                allow_newlines=False,
                excluded=excluded_spans,
            )
            if end is not None and end > cursor + 1 and not text[end - 1].isspace():
                spans.append(ProtectedSpan(cursor, end + 1, "inline_math"))
                cursor = end + 1
                continue

        cursor += 1

    return spans


def collect_markdown_blocks(text: str) -> list[MarkdownBlock]:
    lines = iter_source_lines(text)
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

    while index < len(lines):
        line = lines[index]
        probe = normalize_fence_probe(line.text)
        opening = opening_fence(probe)
        if opening:
            flush_paragraph()
            marker = opening
            fence_end = line.end
            index += 1
            while index < len(lines):
                fence_line = lines[index]
                fence_end = fence_line.end
                fence_probe = normalize_fence_probe(fence_line.text)
                index += 1
                if is_closing_fence(fence_probe, marker[0], marker[1]):
                    break
            blocks.append(MarkdownBlock(line.start, fence_end, "fence"))
            continue

        if not line.text.strip():
            flush_paragraph()
            index += 1
            continue

        atx_heading = parse_atx_heading(line.text)
        if atx_heading is not None:
            flush_paragraph()
            level, heading = atx_heading
            blocks.append(
                MarkdownBlock(
                    line.start,
                    line.end,
                    "heading",
                    heading_level=level,
                    heading_text=heading,
                )
            )
            index += 1
            continue

        if index + 1 < len(lines):
            level = setext_heading_level(lines[index + 1].text)
            if level is not None:
                flush_paragraph()
                blocks.append(
                    MarkdownBlock(
                        line.start,
                        lines[index + 1].end,
                        "heading",
                        heading_level=level,
                        heading_text=line.text.strip(),
                    )
                )
                index += 2
                continue

        if THEMATIC_BREAK_RE.match(line.text):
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
    sections: list[Section] = []
    current_heading: str | None = None
    current_level = 1
    current_source_start = 0
    current_heading_start: int | None = None
    current_heading_end: int | None = None
    current_body_start = 0

    def flush_section(source_end: int) -> None:
        text_body = text[current_body_start:source_end].strip("\n")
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
                    source_text=text[current_source_start:source_end],
                )
            )

    lines = iter_source_lines(text)
    index = 0

    if lines and lines[0].text.strip() == "---":
        for idx in range(1, len(lines)):
            if lines[idx].text.strip() in ("---", "..."):
                index = idx + 1
                current_body_start = 0
                break
        else:
            logger.warning("Unclosed YAML front matter; treating as regular content.")

    fence_tracker = FenceTracker()

    while index < len(lines):
        source_line = lines[index]
        line = source_line.text
        line_start = source_line.start
        line_end = source_line.end

        if fence_tracker.consume(line):
            index += 1
            continue

        atx_heading = parse_atx_heading(line)
        if atx_heading:
            flush_section(line_start)
            current_level, current_heading = atx_heading
            current_source_start = line_start
            current_heading_start = line_start
            current_heading_end = line_end
            current_body_start = line_end
            index += 1
            continue

        if index + 1 < len(lines) and line.strip():
            setext_level = setext_heading_level(lines[index + 1].text) or 0
            if setext_level:
                flush_section(line_start)
                current_level = setext_level
                current_heading = line.strip()
                current_source_start = line_start
                current_heading_start = line_start
                current_heading_end = lines[index + 1].end
                current_body_start = current_heading_end
                index += 2
                continue

        index += 1

    flush_section(len(text))
    return sections


def collect_boundary_positions(text: str) -> dict[str, list[int]]:
    headings: set[int] = set()
    paragraphs: set[int] = set()
    lines: set[int] = set()

    line_records = iter_source_lines(text)
    fence_marker: tuple[str, int] | None = None
    prev_blank = True

    for idx, source_line in enumerate(line_records):
        line = source_line.text
        start = source_line.start
        probe = normalize_fence_probe(line)
        if fence_marker is not None:
            if is_closing_fence(probe, fence_marker[0], fence_marker[1]):
                fence_marker = None
            prev_blank = False
            continue

        opening = opening_fence(probe)
        if opening:
            fence_marker = opening
            prev_blank = False
            continue

        if not line.strip():
            prev_blank = True
            continue

        if start > 0:
            lines.add(start)
        if prev_blank and start > 0:
            paragraphs.add(start)
        prev_blank = False

        if parse_atx_heading(line) is not None:
            headings.add(start)
            continue

        if idx + 1 < len(line_records):
            next_line = line_records[idx + 1].text
            if setext_heading_level(next_line) is not None:
                headings.add(start)

    fence_spans = collect_fence_spans(text)
    fence_starts = [span.start for span in fence_spans]
    sentences: set[int] = set()
    for match in SENTENCE_BREAK_RE.finditer(text):
        position = match.end()
        if 0 < position < len(text) and not span_contains(
            fence_spans, fence_starts, position
        ):
            sentences.add(position)

    return {
        "heading": sorted(headings),
        "paragraph": sorted(paragraphs),
        "line": sorted(lines),
        "sentence": sorted(sentences),
    }


def split_paragraph_spans(
    text: str, *, structure: MarkdownStructure | None = None
) -> list[LogicalBlockSpan]:
    if not text.strip():
        return []

    blocks = (
        structure.blocks
        if structure is not None and structure.text == text
        else collect_markdown_blocks(text)
    )
    return [
        LogicalBlockSpan(text[block.start : block.end], block.start, block.end)
        for block in blocks
        if block.end > block.start
    ]


def first_non_empty_line(text: str) -> str:
    return next((line for line in text.splitlines() if line.strip()), "")


def analyze_paragraph(paragraph: str) -> ParagraphInfo:
    first_line = first_non_empty_line(paragraph)
    probe = normalize_fence_probe(first_line)
    keyword_match = PROTECTED_BLOCK_KEYWORD_RE.match(first_line)
    keyword = keyword_match.group("keyword").lower() if keyword_match else None
    return ParagraphInfo(
        keyword=keyword,
        is_header=ATX_HEADING_RE.match(first_line) is not None,
        is_fenced=opening_fence(probe) is not None,
        is_thematic_break=THEMATIC_BREAK_RE.match(first_line) is not None,
    )


def ends_proof(paragraph: str) -> bool:
    last_line = next(
        (line for line in reversed(paragraph.splitlines()) if line.strip()), ""
    )
    return bool(PROOF_END_RE.search(last_line))


def build_logical_block_spans(
    text: str,
    *,
    limit: int,
    structure: MarkdownStructure | None = None,
    log: logging.Logger | None = None,
) -> list[LogicalBlockSpan]:
    paragraphs = split_paragraph_spans(text, structure=structure)
    if not paragraphs:
        return []

    active_logger = log or logger
    blocks: list[LogicalBlockSpan] = []
    protected_buffer: list[LogicalBlockSpan] = []
    protected_start_keyword: str | None = None
    in_proof = False
    size_limit = limit * PROTECTED_BLOCK_MAX_MULTIPLIER

    def protected_len() -> int:
        if not protected_buffer:
            return 0
        return protected_buffer[-1].end - protected_buffer[0].start

    def flush_protected() -> None:
        nonlocal protected_buffer, protected_start_keyword, in_proof
        if protected_buffer:
            start = protected_buffer[0].start
            end = protected_buffer[-1].end
            active_logger.debug(
                "Flushing protected buffer (%d paragraphs, %d chars).",
                len(protected_buffer),
                end - start,
            )
            blocks.append(LogicalBlockSpan(text[start:end], start, end, True))
            protected_buffer, protected_start_keyword, in_proof = [], None, False

    def check_limits_and_flush(
        next_paragraph: LogicalBlockSpan | None = None,
    ) -> bool:
        if not protected_buffer:
            return False

        projected_len = protected_len()
        projected_count = len(protected_buffer)
        if next_paragraph is not None:
            projected_len = next_paragraph.end - protected_buffer[0].start
            projected_count += 1

        if in_proof:
            if projected_len <= size_limit:
                return False
        elif (
            projected_len <= size_limit
            and projected_count <= PROTECTED_BLOCK_MAX_PARAGRAPHS
        ):
            return False

        active_logger.warning(
            "Protected block starting with %r reached %d chars across %d paragraphs; flushing.",
            protected_buffer[0].text.replace("\n", " ")[:80],
            protected_len(),
            len(protected_buffer),
        )
        flush_protected()
        return True

    for paragraph in paragraphs:
        info = analyze_paragraph(paragraph.text)

        if info.is_thematic_break or info.is_header:
            flush_protected()
            blocks.append(paragraph)
            continue

        if info.is_fenced:
            flush_protected()
            blocks.append(
                LogicalBlockSpan(paragraph.text, paragraph.start, paragraph.end, True)
            )
            continue

        if info.keyword:
            can_continue = False
            if protected_buffer:
                if protected_start_keyword in THEOREM_LIKE_KEYWORDS and (
                    info.keyword == "proof"
                    or info.keyword in PROOF_CONTINUATION_KEYWORDS
                ):
                    can_continue = True
                if (
                    protected_start_keyword == "proof"
                    and info.keyword in PROOF_CONTINUATION_KEYWORDS
                ):
                    can_continue = True

            if can_continue and not check_limits_and_flush(paragraph):
                if info.keyword == "proof":
                    in_proof = True
                protected_buffer.append(paragraph)
                if ends_proof(paragraph.text):
                    flush_protected()
                continue

            flush_protected()
            protected_start_keyword = info.keyword
            in_proof = info.keyword == "proof"
            protected_buffer.append(paragraph)
            if ends_proof(paragraph.text):
                flush_protected()
            continue

        if protected_buffer:
            if check_limits_and_flush(paragraph):
                blocks.append(paragraph)
            else:
                protected_buffer.append(paragraph)
                if ends_proof(paragraph.text):
                    flush_protected()
        else:
            blocks.append(paragraph)

    flush_protected()
    return blocks


def split_text_with_protected_block_spans(
    text: str,
    limit: int,
    *,
    base_offset: int = 0,
    structure: MarkdownStructure | None = None,
    log: logging.Logger | None = None,
) -> list[LogicalBlockSpan]:
    if not text.strip():
        return []

    active_logger = log or logger
    blocks = build_logical_block_spans(
        text,
        limit=limit,
        structure=structure,
        log=active_logger,
    )
    for block in blocks:
        block_len = block.end - block.start
        if block_len > limit:
            active_logger.warning(
                "%s block (%d chars) exceeds limit (%d); emitting oversized chunk.",
                "Protected" if block.is_protected else "Non-protected",
                block_len,
                limit,
            )

    block_by_range = {(block.start, block.end): block for block in blocks}
    chunks: list[LogicalBlockSpan] = []
    for span in plan_block_chunk_spans(blocks, max_chars=limit):
        block = block_by_range.get((span.start, span.end))
        chunks.append(
            LogicalBlockSpan(
                text[span.start : span.end],
                base_offset + span.start,
                base_offset + span.end,
                bool(block and block.is_protected and span.oversized),
            )
        )
    return chunks


def parse_markdown_structure(
    text: str,
    *,
    extra_protected_spans: Iterable[ProtectedSpan] = (),
    include_math: bool = True,
) -> MarkdownStructure:
    fence_spans = collect_fence_spans(text)
    math_spans = collect_math_spans(text, excluded=fence_spans) if include_math else []
    protected_spans = [
        *fence_spans,
        *math_spans,
        *extra_protected_spans,
    ]
    return MarkdownStructure(
        text=text,
        lines=iter_source_lines(text),
        blocks=collect_markdown_blocks(text),
        sections=parse_markdown_sections(text),
        boundary_positions=collect_boundary_positions(text),
        protected_spans=protected_spans,
    )


def span_contains(
    spans: Sequence[ProtectedSpan], starts: Sequence[int], position: int
) -> bool:
    if not spans:
        return False

    idx = bisect_right(starts, position) - 1
    if idx < 0:
        return False
    span = spans[idx]
    return span.start < position < span.end


def merge_protected_spans(spans: Iterable[ProtectedSpan]) -> list[ProtectedSpan]:
    merged: list[ProtectedSpan] = []
    for span in sorted(spans, key=lambda item: (item.start, item.end)):
        if span.end <= span.start:
            continue
        if not merged or span.start > merged[-1].end:
            merged.append(span)
            continue
        previous = merged[-1]
        merged[-1] = ProtectedSpan(
            previous.start,
            max(previous.end, span.end),
            "protected",
        )
    return merged


def _choose_boundary(
    *,
    start: int,
    end: int,
    positions: Sequence[int],
    protected: Sequence[ProtectedSpan],
    protected_starts: Sequence[int],
) -> int | None:
    left = bisect_right(positions, start)
    right = bisect_left(positions, end)
    if left >= right:
        return None

    midpoint = start + (end - start) // 2
    candidates = [
        position
        for position in positions[left:right]
        if not span_contains(protected, protected_starts, position)
    ]
    if not candidates:
        return None

    return min(
        candidates,
        key=lambda position: (
            abs(position - midpoint),
            abs((position - start) - (end - position)),
            position,
        ),
    )


def _split_span(
    *,
    start: int,
    end: int,
    max_chars: int,
    boundary_positions: Mapping[str, Sequence[int]],
    protected: Sequence[ProtectedSpan],
    protected_starts: Sequence[int],
    boundary_priority: Sequence[str],
) -> list[ChunkSpan]:
    if end - start <= max_chars:
        return [ChunkSpan(start, end)]

    for boundary_kind in boundary_priority:
        cut = _choose_boundary(
            start=start,
            end=end,
            positions=boundary_positions.get(boundary_kind, ()),
            protected=protected,
            protected_starts=protected_starts,
        )
        if cut is None:
            continue
        return _split_span(
            start=start,
            end=cut,
            max_chars=max_chars,
            boundary_positions=boundary_positions,
            protected=protected,
            protected_starts=protected_starts,
            boundary_priority=boundary_priority,
        ) + _split_span(
            start=cut,
            end=end,
            max_chars=max_chars,
            boundary_positions=boundary_positions,
            protected=protected,
            protected_starts=protected_starts,
            boundary_priority=boundary_priority,
        )

    logger.warning(
        "No legal recursive boundary found for span [%d, %d); emitting oversized chunk.",
        start,
        end,
    )
    return [ChunkSpan(start, end, oversized=True)]


def merge_under_minimum_spans(
    text: str,
    spans: Sequence[ChunkSpan],
    *,
    max_chars: int,
    min_chunk_chars: int,
) -> list[ChunkSpan]:
    trimmed: list[ChunkSpan] = []
    for candidate in spans:
        trimmed_result = trim_text_span(text, candidate.start, candidate.end)
        if trimmed_result is not None:
            span = trimmed_result[0]
            trimmed.append(
                ChunkSpan(
                    span.start,
                    span.end,
                    candidate.oversized or span.end - span.start > max_chars,
                )
            )
    if not trimmed:
        return []

    merged: list[ChunkSpan] = []
    current = trimmed[0]

    for candidate in trimmed[1:]:
        combined_result = trim_text_span(text, current.start, candidate.end)
        if combined_result is None:
            continue
        combined = combined_result[0]

        current_len = current.end - current.start
        candidate_len = candidate.end - candidate.start
        combined_len = combined.end - combined.start

        if combined_len <= max_chars and (
            current_len < min_chunk_chars or candidate_len < min_chunk_chars
        ):
            current = ChunkSpan(
                combined.start,
                combined.end,
                current.oversized or candidate.oversized,
            )
            continue

        merged.append(current)
        current = candidate

    merged.append(current)
    return merged


def plan_chunk_spans(
    text: str,
    *,
    max_chars: int,
    boundary_positions: Mapping[str, Sequence[int]],
    protected_spans: Iterable[ProtectedSpan] = (),
    boundary_priority: Sequence[str] = DEFAULT_BOUNDARY_PRIORITY,
    min_chunk_chars: int = 0,
) -> list[ChunkSpan]:
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    if min_chunk_chars < 0:
        raise ValueError("min_chunk_chars must be non-negative")

    protected = merge_protected_spans(protected_spans)
    protected_starts = [span.start for span in protected]
    spans = _split_span(
        start=0,
        end=len(text),
        max_chars=max_chars,
        boundary_positions=boundary_positions,
        protected=protected,
        protected_starts=protected_starts,
        boundary_priority=boundary_priority,
    )
    return merge_under_minimum_spans(
        text,
        spans,
        max_chars=max_chars,
        min_chunk_chars=min_chunk_chars,
    )


def build_chunk_plan(
    text: str,
    *,
    max_chars: int,
    extra_protected_spans: Iterable[ProtectedSpan] = (),
    boundary_priority: Sequence[str] = DEFAULT_BOUNDARY_PRIORITY,
    min_chunk_chars: int = 0,
    include_math: bool = True,
) -> ChunkPlan:
    structure = parse_markdown_structure(
        text,
        extra_protected_spans=extra_protected_spans,
        include_math=include_math,
    )
    spans = plan_chunk_spans(
        text,
        max_chars=max_chars,
        boundary_positions=structure.boundary_positions,
        protected_spans=structure.protected_spans,
        boundary_priority=boundary_priority,
        min_chunk_chars=min_chunk_chars,
    )
    return ChunkPlan(
        spans=spans,
        boundary_positions=structure.boundary_positions,
        protected_spans=structure.protected_spans,
    )


def plan_block_chunk_spans(
    blocks: Sequence[TextSpan],
    *,
    max_chars: int,
) -> list[ChunkSpan]:
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")

    chunks: list[ChunkSpan] = []
    current_start: int | None = None
    current_end = 0

    def flush_current() -> None:
        nonlocal current_start, current_end
        if current_start is not None and current_end > current_start:
            chunks.append(ChunkSpan(current_start, current_end))
        current_start = None
        current_end = 0

    for block in blocks:
        block_len = block.end - block.start
        if block_len > max_chars:
            flush_current()
            chunks.append(ChunkSpan(block.start, block.end, oversized=True))
            continue

        if current_start is None:
            current_start = block.start
            current_end = block.end
            continue

        if block.end - current_start <= max_chars:
            current_end = block.end
        else:
            flush_current()
            current_start = block.start
            current_end = block.end

    flush_current()
    return chunks


__all__ = [
    "ATX_HEADING_RE",
    "DEFAULT_BOUNDARY_PRIORITY",
    "DEFAULT_CHUNK_LIMIT",
    "ChunkPlan",
    "ChunkSpan",
    "LogicalBlockSpan",
    "MarkdownBlock",
    "MarkdownStructure",
    "PROOF_CONTINUATION_KEYWORDS",
    "PROTECTED_BLOCK_KEYWORDS",
    "PROTECTED_BLOCK_KEYWORD_RE",
    "PROTECTED_BLOCK_MAX_MULTIPLIER",
    "PROTECTED_BLOCK_MAX_PARAGRAPHS",
    "ProtectedSpan",
    "SETEXT_H1_RE",
    "SETEXT_H2_RE",
    "Section",
    "THEMATIC_BREAK_RE",
    "THEOREM_LIKE_KEYWORDS",
    "analyze_paragraph",
    "build_chunk_plan",
    "build_logical_block_spans",
    "collect_boundary_positions",
    "collect_fence_spans",
    "collect_markdown_blocks",
    "collect_math_spans",
    "ends_proof",
    "merge_protected_spans",
    "parse_atx_heading",
    "parse_markdown_sections",
    "parse_markdown_structure",
    "plan_block_chunk_spans",
    "plan_chunk_spans",
    "setext_heading_level",
    "split_paragraph_spans",
    "split_text_with_protected_block_spans",
]
