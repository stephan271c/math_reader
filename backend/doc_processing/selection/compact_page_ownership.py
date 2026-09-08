"""Pure page ownership and coarse compact-alignment rebuilding helpers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import math
from typing import Any

from doc_processing.matching.text_spans import _has_token_boundaries


class CompactAlignmentRebuildError(ValueError):
    """Canonical OCR/PDF artifacts cannot support a compact rebuild."""


@dataclass(frozen=True, slots=True)
class AcceptedExactBlockOccurrence:
    """First whole-token exact occurrence within an ownership search window.

    The page's provisional anchor is insufficient evidence: ownership searches
    permit embedded-token matches, and may start after the fragment cursor.
    Only a direct match satisfying the strict boundary policy is retained here.
    """

    page_block_seq: int
    content: str
    start: int
    end: int
    search_start: int
    search_end: int

    def span_for_forward_search(
        self, content: str, *, cursor: int
    ) -> tuple[int, int] | None:
        # A narrower exact search proves the first strict forward result even
        # when the caller's end is the document end. It says nothing about text
        # before search_start, later occurrences, or previous-page fallback.
        if content == self.content and self.search_start <= cursor <= self.start:
            return self.start, self.end
        return None


@dataclass(frozen=True, slots=True)
class PageMarkdownRange:
    start: int
    end: int
    accepted_block_occurrences: tuple[AcceptedExactBlockOccurrence, ...] = field(
        default=(), compare=False
    )


def _block_content(block: object) -> str:
    if not isinstance(block, Mapping):
        raise CompactAlignmentRebuildError("OCR block is malformed")
    content = block.get("content")
    if content is None:
        return ""
    if not isinstance(content, str):
        raise CompactAlignmentRebuildError("OCR block content is malformed")
    return content


def _ordered_content_coverage(
    markdown: str,
    contents: Sequence[str],
    *,
    start: int,
    end: int,
) -> tuple[int, int, int]:
    """Return matched characters, block count, and the final ordered match end."""

    matched_characters = 0
    matched_blocks = 0
    cursor = start
    for content in contents:
        stripped_length = len(content.strip())
        if stripped_length == 0:
            continue
        position = markdown.find(content, cursor, end)
        if position < 0:
            continue
        cursor = position + len(content)
        matched_characters += stripped_length
        matched_blocks += 1
    return matched_characters, matched_blocks, cursor


def _page_anchor_candidate(
    markdown: str,
    contents_by_page: Sequence[Sequence[str]],
    *,
    page_index: int,
    next_textual_page_index: int | None,
    search_cursor: int,
    previous_anchor_start: int,
) -> tuple[int, int] | None:
    """Choose an ordered page anchor, disambiguating repeated first blocks."""

    contents = contents_by_page[page_index]
    for content_index, content in enumerate(contents):
        if not content.strip():
            continue
        first_position = markdown.find(content, search_cursor)
        if first_position < 0:
            continue

        candidate_positions = {first_position}
        candidate_positions.add(markdown.rfind(content, search_cursor))
        if page_index > 0:
            _, _, previous_end = _ordered_content_coverage(
                markdown,
                contents_by_page[page_index - 1],
                start=previous_anchor_start,
                end=len(markdown),
            )
            candidate_positions.add(
                markdown.find(content, max(search_cursor, previous_end))
            )
        next_page_contents: Sequence[str] = (
            contents_by_page[next_textual_page_index]
            if next_textual_page_index is not None
            else ()
        )
        for contextual_contents in (
            contents[content_index + 1 :],
            next_page_contents,
        ):
            for contextual_content in contextual_contents:
                if not contextual_content.strip():
                    continue
                contextual_position = markdown.find(
                    contextual_content,
                    first_position + len(content),
                )
                if contextual_position >= 0:
                    candidate_positions.add(
                        markdown.rfind(
                            content,
                            search_cursor,
                            contextual_position,
                        )
                    )
                    break

        best_score: tuple[int, ...] | None = None
        best_candidate: tuple[int, int] | None = None
        for position in sorted(item for item in candidate_positions if item >= 0):
            anchor_end = position + len(content)
            current_characters, current_blocks, current_end = _ordered_content_coverage(
                markdown,
                contents[content_index + 1 :],
                start=anchor_end,
                end=len(markdown),
            )
            current_characters += len(content.strip())
            current_blocks += 1

            previous_characters = previous_blocks = 0
            if page_index > 0:
                previous_characters, previous_blocks, _ = _ordered_content_coverage(
                    markdown,
                    contents_by_page[page_index - 1],
                    start=previous_anchor_start,
                    end=position,
                )

            next_characters = next_blocks = 0
            if next_textual_page_index is not None:
                next_characters, next_blocks, _ = _ordered_content_coverage(
                    markdown,
                    next_page_contents,
                    start=current_end,
                    end=len(markdown),
                )

            score = (
                current_characters,
                current_blocks,
                previous_characters + next_characters,
                previous_blocks + next_blocks,
                previous_characters,
                previous_blocks,
                -position,
                -(current_end - position),
            )
            if best_score is None or score > best_score:
                best_score = score
                best_candidate = (position, anchor_end)
        return best_candidate
    return None


def partition_markdown_across_ocr_pages(
    markdown: str,
    ocr_pages: Sequence[Sequence[object]],
) -> tuple[PageMarkdownRange, ...]:
    """Partition Markdown monotonically, respecting exact future-page anchors."""

    page_count = len(ocr_pages)
    if page_count == 0:
        if markdown:
            raise CompactAlignmentRebuildError(
                "non-empty Markdown requires at least one OCR page"
            )
        return ()

    contents_by_page: list[list[str]] = []
    weights: list[int] = []
    anchor_ends: dict[int, int] = {}
    fixed_boundaries: dict[int, int] = {0: 0, page_count: len(markdown)}
    lower_bounds = [0] * (page_count + 1)
    upper_bounds = [len(markdown)] * (page_count + 1)
    page_anchor_starts: dict[int, int] = {}
    accepted_occurrences: dict[int, list[AcceptedExactBlockOccurrence]] = {}
    for blocks in ocr_pages:
        contents = [_block_content(block) for block in blocks]
        contents_by_page.append(contents)
        weights.append(sum(len(content.strip()) for content in contents))

    next_textual_pages: list[int | None] = [None] * page_count
    next_textual_page_index: int | None = None
    for page_index in range(page_count - 1, -1, -1):
        next_textual_pages[page_index] = next_textual_page_index
        if weights[page_index] > 0:
            next_textual_page_index = page_index

    search_cursor = 0
    previous_anchor_start = 0
    for page_index in range(page_count):
        candidate = _page_anchor_candidate(
            markdown,
            contents_by_page,
            page_index=page_index,
            next_textual_page_index=next_textual_pages[page_index],
            search_cursor=search_cursor,
            previous_anchor_start=previous_anchor_start,
        )
        if candidate is None:
            continue
        page_anchor_start, anchor_end = candidate
        page_anchor_starts[page_index] = page_anchor_start
        previous_anchor_start = page_anchor_start
        search_cursor = anchor_end

    # Once the first ordered anchor of each page is known, admit further anchors
    # only before the following page's first anchor. A late block on page N must
    # not consume an earlier, recoverable anchor from page N+1.
    anchored_pages = sorted(page_anchor_starts)
    for anchor_position, page_index in enumerate(anchored_pages):
        page_anchor_start = page_anchor_starts[page_index]
        next_page_anchor_start = (
            page_anchor_starts[anchored_pages[anchor_position + 1]]
            if anchor_position + 1 < len(anchored_pages)
            else len(markdown)
        )
        page_anchor_end = page_anchor_start
        page_search_cursor = page_anchor_start
        for page_block_seq, content in enumerate(contents_by_page[page_index]):
            if not content.strip():
                continue
            position = markdown.find(
                content,
                page_search_cursor,
                next_page_anchor_start,
            )
            if position < 0:
                continue
            page_anchor_end = position + len(content)
            if _has_token_boundaries(markdown, start=position, end=page_anchor_end):
                accepted_occurrences.setdefault(page_index, []).append(
                    AcceptedExactBlockOccurrence(
                        page_block_seq=page_block_seq,
                        content=content,
                        start=position,
                        end=page_anchor_end,
                        search_start=page_search_cursor,
                        search_end=next_page_anchor_start,
                    )
                )
            page_search_cursor = page_anchor_end
        if page_anchor_end == page_anchor_start:
            raise CompactAlignmentRebuildError(
                "OCR page anchor cannot be recovered inside its ownership bounds"
            )
        if page_index > 0:
            fixed_boundaries[page_index] = page_anchor_start
        upper_bounds[page_index] = min(upper_bounds[page_index], page_anchor_start)
        lower_bounds[page_index + 1] = max(
            lower_bounds[page_index + 1], page_anchor_end
        )
        anchor_ends[page_index] = page_anchor_end

    # A following image-only page has no textual extent to pull its boundary
    # forward. End the preceding exact-text page at its last exact block so all
    # remaining Markdown is owned by the non-text page group.
    for page_index, anchor_end in anchor_ends.items():
        next_boundary = page_index + 1
        if (
            next_boundary < page_count
            and weights[next_boundary] == 0
            and next_boundary not in fixed_boundaries
        ):
            fixed_boundaries[next_boundary] = anchor_end

    boundary_indices = sorted(fixed_boundaries)
    boundaries: list[int | None] = [None] * (page_count + 1)
    for boundary_index, offset in fixed_boundaries.items():
        if not lower_bounds[boundary_index] <= offset <= upper_bounds[boundary_index]:
            raise CompactAlignmentRebuildError(
                "OCR page anchors have contradictory ownership bounds"
            )
        boundaries[boundary_index] = offset

    for left_index, right_index in zip(boundary_indices, boundary_indices[1:]):
        left_offset = fixed_boundaries[left_index]
        right_offset = fixed_boundaries[right_index]
        if right_offset < left_offset:
            raise CompactAlignmentRebuildError(
                "OCR page anchors are not monotonic in Markdown"
            )
        page_span = right_index - left_index
        text_span = right_offset - left_offset
        if page_span <= 1:
            continue
        segment_weights = weights[left_index:right_index]
        weight_total = sum(segment_weights)
        if weight_total == 0:
            segment_weights = [1] * page_span
            weight_total = page_span
        for relative_boundary in range(1, page_span):
            consumed_weight = sum(segment_weights[:relative_boundary])
            target = left_offset + round(text_span * consumed_weight / weight_total)
            if text_span >= page_span:
                minimum = left_offset + relative_boundary
                maximum = right_offset - (page_span - relative_boundary)
            else:
                minimum = left_offset
                maximum = right_offset
            boundary_index = left_index + relative_boundary
            minimum = max(minimum, lower_bounds[boundary_index])
            maximum = min(maximum, upper_bounds[boundary_index])
            if minimum > maximum:
                raise CompactAlignmentRebuildError(
                    "OCR page anchors cannot form monotonic Markdown ownership"
                )
            boundaries[boundary_index] = max(minimum, min(target, maximum))

    finalized = [int(offset) for offset in boundaries if offset is not None]
    if len(finalized) != page_count + 1 or any(
        start > end for start, end in zip(finalized, finalized[1:])
    ):
        raise CompactAlignmentRebuildError("Markdown page partition is incomplete")
    return tuple(
        PageMarkdownRange(start, end, tuple(accepted_occurrences.get(page_index, ())))
        for page_index, (start, end) in enumerate(zip(finalized, finalized[1:]))
    )


def _bbox(value: object, *, field_name: str) -> tuple[float, float, float, float]:
    if (
        not isinstance(value, Sequence)
        or isinstance(value, (str, bytes))
        or len(value) != 4
    ):
        raise CompactAlignmentRebuildError(f"{field_name} is malformed")
    coordinates = (
        float(value[0]),
        float(value[1]),
        float(value[2]),
        float(value[3]),
    )
    if not all(math.isfinite(item) for item in coordinates) or not (
        coordinates[0] <= coordinates[2] and coordinates[1] <= coordinates[3]
    ):
        raise CompactAlignmentRebuildError(f"{field_name} is malformed")
    return coordinates


def _union_bbox(
    boxes: Sequence[tuple[float, float, float, float]],
) -> list[float] | None:
    if not boxes:
        return None
    return [
        min(box[0] for box in boxes),
        min(box[1] for box in boxes),
        max(box[2] for box in boxes),
        max(box[3] for box in boxes),
    ]


def bounded_page_geometry_bbox(
    *,
    ocr_page: Sequence[object],
    page_width: float,
    page_height: float,
    pdf_line_bboxes: Sequence[object] = (),
) -> list[float] | None:
    """Return PDF-space page geometry, including image-only OCR blocks."""

    ocr_boxes: list[tuple[float, float, float, float]] = []
    for block in ocr_page:
        _block_content(block)
        assert isinstance(block, Mapping)
        x0, y0, x1, y1 = _bbox(
            block.get("bbox_2d"), field_name="canonical OCR block bbox"
        )
        ocr_boxes.append(
            (
                x0 * page_width / 1000.0,
                y0 * page_height / 1000.0,
                x1 * page_width / 1000.0,
                y1 * page_height / 1000.0,
            )
        )
    if ocr_boxes:
        return _union_bbox(ocr_boxes)
    return _union_bbox(
        [
            _bbox(value, field_name="canonical PDF line bbox")
            for value in pdf_line_bboxes
        ]
    )


def build_total_compact_alignment_pages(
    *,
    markdown: str,
    ocr_blocks: object,
    pdf_line_index: object,
) -> dict[int, dict[str, Any]]:
    """Rebuild total coarse compact mappings from canonical primitive artifacts."""

    if not isinstance(markdown, str) or not isinstance(ocr_blocks, list):
        raise CompactAlignmentRebuildError("canonical OCR artifact is malformed")
    if not isinstance(pdf_line_index, dict):
        raise CompactAlignmentRebuildError("canonical PDF-line artifact is malformed")
    pages = pdf_line_index.get("pages")
    lines = pdf_line_index.get("lines")
    if not isinstance(pages, list) or not isinstance(lines, list):
        raise CompactAlignmentRebuildError("canonical PDF-line artifact is malformed")
    if len(pages) != len(ocr_blocks):
        raise CompactAlignmentRebuildError("canonical OCR/PDF page counts differ")

    page_sizes: dict[int, tuple[float, float]] = {}
    for expected_index, page in enumerate(pages):
        if not isinstance(page, dict) or page.get("page_index") != expected_index:
            raise CompactAlignmentRebuildError("canonical PDF pages are malformed")
        width = page.get("width")
        height = page.get("height")
        if (
            not isinstance(width, (int, float))
            or isinstance(width, bool)
            or not isinstance(height, (int, float))
            or isinstance(height, bool)
            or not math.isfinite(float(width))
            or not math.isfinite(float(height))
            or width <= 0
            or height <= 0
        ):
            raise CompactAlignmentRebuildError("canonical PDF page size is malformed")
        page_sizes[expected_index] = (float(width), float(height))

    line_boxes: dict[int, list[tuple[float, float, float, float]]] = {
        page_index: [] for page_index in page_sizes
    }
    line_identities: set[int] = set()
    for line in lines:
        if not isinstance(line, dict):
            raise CompactAlignmentRebuildError("canonical PDF line is malformed")
        page_index = line.get("page_index")
        global_index = line.get("global_line_index")
        if (
            not isinstance(page_index, int)
            or isinstance(page_index, bool)
            or page_index not in page_sizes
            or not isinstance(global_index, int)
            or isinstance(global_index, bool)
            or global_index in line_identities
        ):
            raise CompactAlignmentRebuildError(
                "canonical PDF line identity is malformed"
            )
        line_identities.add(global_index)
        line_boxes[page_index].append(
            _bbox(line.get("bbox_2d"), field_name="canonical PDF line bbox")
        )

    typed_ocr_pages: list[list[object]] = []
    page_geometry: dict[int, list[float] | None] = {}
    for page_index, raw_page in enumerate(ocr_blocks):
        if not isinstance(raw_page, list):
            raise CompactAlignmentRebuildError("canonical OCR page is malformed")
        typed_ocr_pages.append(raw_page)
        page_width, page_height = page_sizes[page_index]
        page_geometry[page_index] = bounded_page_geometry_bbox(
            ocr_page=raw_page,
            page_width=page_width,
            page_height=page_height,
            pdf_line_bboxes=line_boxes[page_index],
        )

    owned_ranges = partition_markdown_across_ocr_pages(markdown, typed_ocr_pages)
    output: dict[int, dict[str, Any]] = {}
    for page_index, owned in enumerate(owned_ranges):
        bbox = page_geometry[page_index]
        mappings: list[dict[str, Any]] = []
        if owned.start < owned.end and markdown[owned.start : owned.end].strip():
            if bbox is None:
                raise CompactAlignmentRebuildError(
                    "nonblank page-owned Markdown has no bounded geometry"
                )
            mappings.append(
                {
                    "markdown_start": owned.start,
                    "markdown_end": owned.end,
                    "global_pdf_line_index": None,
                    "page_index": page_index,
                    "inferred_bbox": bbox,
                }
            )
        output[page_index] = {"mappings": mappings}
    return output


__all__ = [
    "AcceptedExactBlockOccurrence",
    "CompactAlignmentRebuildError",
    "PageMarkdownRange",
    "bounded_page_geometry_bbox",
    "build_total_compact_alignment_pages",
    "partition_markdown_across_ocr_pages",
]
