"""Plan markdown chunks around protected math, code, and theorem-like blocks.

Chunk plans use zero-based half-open source spans. The planner prefers semantic
boundaries, but it emits oversized chunks when every legal cut would split a
protected span or theorem/proof unit.
"""

from __future__ import annotations

import logging
import re
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from typing import Iterable, Mapping, NamedTuple, Sequence

from doc_processing.markdown.scanning import (
    ATX_HEADING_RE,
    SETEXT_H1_RE,
    SETEXT_H2_RE,
    THEMATIC_BREAK_RE,
    parse_atx_heading,
    scan_markdown,
    setext_heading_level,
)
from doc_processing.markdown.structure import (
    MarkdownBlock,
    MarkdownStructure,
    ProtectedSpan,
    Section,
    collect_boundary_positions,
    collect_boundary_positions_from_scan,
    collect_fence_spans,
    collect_fence_spans_from_scan,
    collect_markdown_blocks,
    collect_markdown_blocks_from_scan,
    parse_markdown_sections,
    parse_markdown_sections_from_scan,
)
from doc_processing.text_spans import SupportsSpanBounds, trim_text_span

logger = logging.getLogger(__name__)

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
class LogicalBlockSpan:
    """Markdown block span after theorem/proof protection has been applied."""

    text: str
    start: int
    end: int
    is_protected: bool = False
    kind: str = "paragraph"
    heading_level: int | None = None
    heading_text: str | None = None


@dataclass(frozen=True, slots=True)
class ChunkSpan:
    """Planned output span over the original markdown text."""

    start: int
    end: int
    oversized: bool = False


@dataclass(frozen=True, slots=True)
class ChunkPlan:
    """Chunk spans plus the boundary and protected-span context used to build them."""

    spans: list[ChunkSpan]
    boundary_positions: dict[str, list[int]]
    protected_spans: list[ProtectedSpan]


class ParagraphKeywordInfo(NamedTuple):
    keyword: str | None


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


def logical_blocks_from_markdown_blocks(
    text: str,
    *,
    structure: MarkdownStructure | None = None,
    blocks: Sequence[MarkdownBlock] | None = None,
    start: int = 0,
    end: int | None = None,
) -> list[LogicalBlockSpan]:
    span_end = len(text) if end is None else end
    if start < 0 or span_end < start or span_end > len(text):
        raise ValueError("invalid paragraph span bounds")
    if not text[start:span_end].strip():
        return []

    source_blocks = (
        blocks
        if blocks is not None
        else structure.blocks
        if structure is not None and structure.text == text
        else collect_markdown_blocks(text)
    )
    spans: list[LogicalBlockSpan] = []
    for block in source_blocks:
        block_start = max(block.start, start)
        block_end = min(block.end, span_end)
        if block_end > block_start:
            # Preserve source scanner metadata even when the requested section
            # clips the block. The clipped text still belongs to that canonical
            # markdown block kind, which prevents downstream text re-scanning.
            spans.append(
                LogicalBlockSpan(
                    text[block_start:block_end],
                    block_start,
                    block_end,
                    False,
                    block.kind,
                    block.heading_level,
                    block.heading_text,
                )
            )
    return spans


def split_paragraph_spans(
    text: str,
    *,
    structure: MarkdownStructure | None = None,
    blocks: Sequence[MarkdownBlock] | None = None,
    start: int = 0,
    end: int | None = None,
) -> list[LogicalBlockSpan]:
    """Compatibility wrapper returning scanner-derived logical markdown blocks."""
    return logical_blocks_from_markdown_blocks(
        text,
        structure=structure,
        blocks=blocks,
        start=start,
        end=end,
    )


def first_non_empty_line(text: str) -> str:
    return next((line for line in text.splitlines() if line.strip()), "")


def classify_protected_paragraph(paragraph: str) -> ParagraphKeywordInfo:
    """Classify theorem/proof keywords for canonical paragraph blocks only."""
    first_line = first_non_empty_line(paragraph)
    keyword_match = PROTECTED_BLOCK_KEYWORD_RE.match(first_line)
    keyword = keyword_match.group("keyword").lower() if keyword_match else None
    return ParagraphKeywordInfo(keyword=keyword)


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
    blocks: Sequence[MarkdownBlock] | None = None,
    start: int = 0,
    end: int | None = None,
    log: logging.Logger | None = None,
) -> list[LogicalBlockSpan]:
    """Protect theorem-like statements with their proofs when limits allow.

    The policy is intentionally conservative: once a theorem/proof block starts,
    following paragraphs stay attached until a new protected block, structural
    boundary, proof terminator, or configured overflow guard ends the group.
    """

    paragraphs = logical_blocks_from_markdown_blocks(
        text,
        structure=structure,
        blocks=blocks,
        start=start,
        end=end,
    )
    if not paragraphs:
        return []

    active_logger = log or logger
    logical_blocks: list[LogicalBlockSpan] = []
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
            logical_blocks.append(
                LogicalBlockSpan(
                    text[start:end],
                    start,
                    end,
                    True,
                    "paragraph",
                )
            )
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
        if paragraph.kind in {"heading", "thematic_break", "front_matter"}:
            flush_protected()
            logical_blocks.append(paragraph)
            continue

        if paragraph.kind == "fence":
            flush_protected()
            logical_blocks.append(
                LogicalBlockSpan(
                    paragraph.text,
                    paragraph.start,
                    paragraph.end,
                    True,
                    paragraph.kind,
                    paragraph.heading_level,
                    paragraph.heading_text,
                )
            )
            continue

        if paragraph.kind != "paragraph":
            flush_protected()
            logical_blocks.append(paragraph)
            continue

        info = classify_protected_paragraph(paragraph.text)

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
                logical_blocks.append(paragraph)
            else:
                protected_buffer.append(paragraph)
                if ends_proof(paragraph.text):
                    flush_protected()
        else:
            logical_blocks.append(paragraph)

    flush_protected()
    return logical_blocks


def split_text_with_protected_block_spans(
    text: str,
    limit: int,
    *,
    base_offset: int = 0,
    structure: MarkdownStructure | None = None,
    blocks: Sequence[MarkdownBlock] | None = None,
    start: int = 0,
    end: int | None = None,
    log: logging.Logger | None = None,
) -> list[LogicalBlockSpan]:
    """Split a source range into chunks without cutting protected block spans."""

    span_end = len(text) if end is None else end
    if start < 0 or span_end < start or span_end > len(text):
        raise ValueError("invalid split span bounds")
    if not text[start:span_end].strip():
        return []

    active_logger = log or logger
    logical_blocks = build_logical_block_spans(
        text,
        limit=limit,
        structure=structure,
        blocks=blocks,
        start=start,
        end=span_end,
        log=active_logger,
    )
    for block in logical_blocks:
        block_len = block.end - block.start
        if block_len > limit:
            active_logger.warning(
                "%s block (%d chars) exceeds limit (%d); emitting oversized chunk.",
                "Protected" if block.is_protected else "Non-protected",
                block_len,
                limit,
            )

    block_by_range = {(block.start, block.end): block for block in logical_blocks}
    chunks: list[LogicalBlockSpan] = []
    for span in plan_block_chunk_spans(logical_blocks, max_chars=limit):
        block = block_by_range.get((span.start, span.end))
        chunks.append(
            LogicalBlockSpan(
                text[span.start : span.end],
                base_offset + span.start,
                base_offset + span.end,
                bool(block and block.is_protected and span.oversized),
                block.kind if block else "paragraph",
                block.heading_level if block else None,
                block.heading_text if block else None,
            )
        )
    return chunks


def parse_markdown_structure(
    text: str,
    *,
    extra_protected_spans: Iterable[ProtectedSpan] = (),
    include_math: bool = True,
) -> MarkdownStructure:
    scan = scan_markdown(text)
    fence_spans = collect_fence_spans_from_scan(scan)
    math_spans = collect_math_spans(text, excluded=fence_spans) if include_math else []
    protected_spans = [
        *fence_spans,
        *math_spans,
        *extra_protected_spans,
    ]
    structure = MarkdownStructure(
        text=text,
        lines=scan.lines,
        blocks=collect_markdown_blocks_from_scan(scan),
        sections=parse_markdown_sections_from_scan(scan),
        boundary_positions=collect_boundary_positions_from_scan(scan),
        protected_spans=protected_spans,
    )
    return structure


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
        if not merged or span.start >= merged[-1].end:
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
    """Plan chunks by recursively cutting at legal source boundary offsets."""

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
    blocks: Sequence[SupportsSpanBounds],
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
    "build_chunk_plan",
    "build_logical_block_spans",
    "classify_protected_paragraph",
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
    "logical_blocks_from_markdown_blocks",
    "split_paragraph_spans",
    "split_text_with_protected_block_spans",
]
