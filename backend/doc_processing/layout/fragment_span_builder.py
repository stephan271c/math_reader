from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import partial

from .bbox_index import BboxIndex, IndexedOcrBlock, block_positions_for_page
from .candidate_lines import candidate_line_groups
from .fragment_interpolation import (
    fragment_owner_region,
    interpolated_fragment_spans,
    line_region_from_candidate,
    resolve_unanchored_segment,
)
from .geometry import block_to_pdf_region, required_page_meta_by_index
from .layout_region_types import (
    DocumentFragmentSpan,
    LineRegion,
    MarkdownBlockSpan,
    OcrBlockRegion,
    PdfBlockRegion,
    PdfRegion,
    block_to_ocr_region,
)
from .line_match_modes import is_fuzzy_line_anchor, is_strong_line_anchor
from .line_candidate_selection import select_monotonic_line_candidates
from .line_span_candidates import line_span_candidates_for_window
from .pdf_line_index import PdfLineIndex, normalize_geometry_match_text
from doc_processing.matching.text_spans import find_strict_full_text_span
from doc_processing.matching.tokens import normalize_tokens_with_spans, token_values


# ---------------------------------------------------------------------------
# Page-local OCR block windows
# ---------------------------------------------------------------------------


def _window_block_regions(
    block_spans: list[MarkdownBlockSpan],
    page_meta: dict[int, dict[str, float]],
) -> list[PdfBlockRegion] | None:
    regions: list[PdfBlockRegion] = []
    for block_span in block_spans:
        region = block_to_pdf_region(block_span.block, page_meta)
        if region is None:
            return None
        regions.append(region)
    return regions


def _required_pdf_region_for_block(
    block: IndexedOcrBlock,
    *,
    page_meta: dict[int, dict[str, float]],
) -> PdfBlockRegion:
    region = block_to_pdf_region(block, page_meta)
    if region is None:
        raise ValueError("PDF block region requested without PDF page geometry")
    return region


def _window_markdown_text(
    document_markdown: str, block_spans: list[MarkdownBlockSpan]
) -> str:
    if not block_spans:
        return ""
    return document_markdown[block_spans[0].start : block_spans[-1].end]


def _window_region_bounds(block_spans: list[MarkdownBlockSpan]) -> tuple[int, int]:
    return block_spans[0].start, block_spans[-1].end


def _window_alignment_is_weak(fragments: list[DocumentFragmentSpan]) -> bool:
    if not fragments:
        return True

    strong_anchors = 0
    fuzzy_anchors = 0
    for fragment in fragments:
        for line_region in fragment.line_regions:
            if not isinstance(line_region, dict):
                continue
            if is_strong_line_anchor(line_region):
                strong_anchors += 1
            elif is_fuzzy_line_anchor(line_region):
                fuzzy_anchors += 1
    return strong_anchors == 0


# ---------------------------------------------------------------------------
# PDF-line to markdown-fragment alignment
# ---------------------------------------------------------------------------


def _align_block_line_fragments(
    *,
    document_markdown: str,
    block_spans: list[MarkdownBlockSpan],
    pdf_line_index: PdfLineIndex,
    page_meta: dict[int, dict[str, float]],
) -> list[DocumentFragmentSpan]:
    if not block_spans:
        return []

    window_start, window_end = _window_region_bounds(block_spans)
    block_text = _window_markdown_text(document_markdown, block_spans)
    block_regions = _window_block_regions(block_spans, page_meta)
    if block_regions is None:
        return []
    candidate_groups = candidate_line_groups(pdf_line_index, block_regions)
    lines = [line for group in candidate_groups for line in group]
    if not lines:
        return []
    pdf_region_for_block = partial(_required_pdf_region_for_block, page_meta=page_meta)

    block_tokens = normalize_tokens_with_spans(
        block_text, normalize_geometry_match_text
    )
    block_values = token_values(block_tokens)
    if not block_tokens:
        return []

    candidates_by_line = [
        line_span_candidates_for_window(
            line,
            line_offset=line_index,
            block_tokens=block_tokens,
            block_values=block_values,
            start_token=0,
            end_token=len(block_tokens),
        )
        for line_index, line in enumerate(lines)
    ]
    monotonic_mapping = select_monotonic_line_candidates(candidates_by_line)

    segment_start = 0
    while segment_start < len(monotonic_mapping):
        if monotonic_mapping[segment_start] is not None:
            segment_start += 1
            continue
        segment_end = segment_start
        while (
            segment_end < len(monotonic_mapping)
            and monotonic_mapping[segment_end] is None
        ):
            segment_end += 1

        left_boundary = 0
        right_boundary = len(block_tokens)
        if segment_start > 0 and monotonic_mapping[segment_start - 1] is not None:
            left_boundary = monotonic_mapping[segment_start - 1].token_end
        if (
            segment_end < len(monotonic_mapping)
            and monotonic_mapping[segment_end] is not None
        ):
            right_boundary = monotonic_mapping[segment_end].token_start

        # This is the block-window interpolation layer: unresolved lines are
        # retried only inside the token bounds supplied by neighboring anchors.
        resolved_segment = resolve_unanchored_segment(
            lines=lines,
            segment_indices=list(range(segment_start, segment_end)),
            block_tokens=block_tokens,
            block_values=block_values,
            left_boundary=left_boundary,
            right_boundary=right_boundary,
        )
        for line_index, candidate in zip(
            range(segment_start, segment_end), resolved_segment, strict=True
        ):
            if candidate is not None:
                monotonic_mapping[line_index] = candidate
        segment_start = segment_end

    fragments: list[DocumentFragmentSpan] = []
    unresolved: list[int] = []
    for line_index, (line, candidate) in enumerate(
        zip(lines, monotonic_mapping, strict=True)
    ):
        if candidate is None:
            unresolved.append(line_index)
            continue
        if unresolved:
            fragments.extend(
                interpolated_fragment_spans(
                    block_start=window_start,
                    block_end=window_end,
                    block_spans=block_spans,
                    lines=lines,
                    unresolved_line_indices=unresolved,
                    selected=monotonic_mapping,
                    block_tokens=block_tokens,
                    pdf_region_for_block=pdf_region_for_block,
                )
            )
            unresolved = []

        fragments.append(
            DocumentFragmentSpan(
                start=window_start + candidate.raw_start,
                end=window_start + candidate.raw_end,
                pdf_block_region=fragment_owner_region(
                    window_start + candidate.raw_start,
                    window_start + candidate.raw_end,
                    block_spans,
                    pdf_region_for_block,
                ),
                ocr_block_region=None,
                line_regions=(line_region_from_candidate(line, mode=candidate.mode),),
            )
        )

    if unresolved:
        fragments.extend(
            interpolated_fragment_spans(
                block_start=window_start,
                block_end=window_end,
                block_spans=block_spans,
                lines=lines,
                unresolved_line_indices=unresolved,
                selected=monotonic_mapping,
                block_tokens=block_tokens,
                pdf_region_for_block=pdf_region_for_block,
            )
        )

    if fragments:
        fragments.sort(key=lambda fragment: (fragment.start, fragment.end))
        return fragments

    return []


def _window_alignment_score(
    fragments: list[DocumentFragmentSpan],
) -> tuple[int, int, int]:
    anchors = 0
    lines = 0
    covered_chars = 0
    for fragment in fragments:
        covered_chars += max(0, fragment.end - fragment.start)
        for line_region in fragment.line_regions:
            if not isinstance(line_region, dict):
                continue
            lines += 1
            if is_strong_line_anchor(line_region, include_fuzzy=True):
                anchors += 1
    return anchors, lines, covered_chars


def _find_strict_ocr_block_span_near_cursor(
    markdown_text: str,
    content: str,
    *,
    cursor: int,
    fallback_start: int | None,
) -> tuple[int, int] | None:
    span = find_strict_full_text_span(
        markdown_text,
        content,
        start_at=cursor,
    )
    if span is not None:
        return span
    if fallback_start is None:
        return None

    clamped_fallback_start = max(0, min(fallback_start, len(markdown_text)))
    clamped_cursor = max(0, min(cursor, len(markdown_text)))
    if clamped_fallback_start >= clamped_cursor:
        return None
    return find_strict_full_text_span(
        markdown_text,
        content,
        start_at=clamped_fallback_start,
        end_at=clamped_cursor,
    )


# ---------------------------------------------------------------------------
# Public fragment-span builders
# ---------------------------------------------------------------------------


def build_document_fragment_spans(
    document_markdown: str,
    bbox_index: BboxIndex | None,
    pdf_line_index: PdfLineIndex,
    *,
    line_region_matcher: Callable[[str, Sequence[PdfRegion]], list[LineRegion]]
    | None = None,
) -> list[DocumentFragmentSpan]:
    return build_pdf_backed_document_fragment_spans(
        document_markdown,
        bbox_index,
        pdf_line_index,
        line_region_matcher=line_region_matcher,
    )


def build_pdf_backed_document_fragment_spans(
    document_markdown: str,
    bbox_index: BboxIndex | None,
    pdf_line_index: PdfLineIndex,
    *,
    line_region_matcher: Callable[[str, Sequence[PdfRegion]], list[LineRegion]]
    | None = None,
) -> list[DocumentFragmentSpan]:
    if not document_markdown or bbox_index is None:
        return []

    page_meta = required_page_meta_by_index(pdf_line_index)
    block_spans: list[MarkdownBlockSpan] = []
    cursor = 0

    for block in bbox_index["blocks"]:
        content = block["content"]
        if not content.strip():
            continue

        block_span = _find_strict_ocr_block_span_near_cursor(
            document_markdown,
            content,
            cursor=cursor,
            fallback_start=None,
        )
        if block_span is None:
            continue

        start, end = block_span
        cursor = max(cursor, end)
        block_spans.append(MarkdownBlockSpan(block=block, start=start, end=end))

    page_to_positions: dict[int, list[int]] = {}
    for position, block_span in enumerate(block_spans):
        page_to_positions.setdefault(int(block_span.block["page_index"]), []).append(
            position
        )

    fragments: list[DocumentFragmentSpan] = []
    for page_index in sorted(page_to_positions):
        page_block_spans = [
            block_spans[position] for position in page_to_positions[page_index]
        ]
        fragments.extend(
            align_ordered_block_spans(
                document_markdown=document_markdown,
                block_spans=page_block_spans,
                pdf_line_index=pdf_line_index,
                page_meta=page_meta,
                line_region_matcher=line_region_matcher,
            )
        )

    return fragments


def build_text_document_fragment_spans(
    document_markdown: str,
    bbox_index: BboxIndex | None,
) -> list[DocumentFragmentSpan]:
    if not document_markdown or bbox_index is None:
        return []

    block_spans: list[MarkdownBlockSpan] = []
    cursor = 0
    for block in bbox_index["blocks"]:
        content = block["content"]
        if not content.strip():
            continue

        block_span = _find_strict_ocr_block_span_near_cursor(
            document_markdown,
            content,
            cursor=cursor,
            fallback_start=None,
        )
        if block_span is None:
            continue

        start, end = block_span
        cursor = max(cursor, end)
        block_spans.append(MarkdownBlockSpan(block=block, start=start, end=end))

    return align_text_ordered_block_spans(block_spans=block_spans)


def _block_spans_for_page(
    *,
    document_markdown: str,
    bbox_index: BboxIndex,
    page_index: int,
    start_cursor: int,
    fallback_start: int | None = None,
) -> tuple[list[MarkdownBlockSpan], int]:
    block_spans: list[MarkdownBlockSpan] = []
    cursor = start_cursor

    page_block_indices = block_positions_for_page(bbox_index, page_index)
    for local_block_index in page_block_indices:
        block = bbox_index["blocks"][local_block_index]
        content = block["content"]
        if not content.strip():
            continue

        block_span = _find_strict_ocr_block_span_near_cursor(
            document_markdown,
            content,
            cursor=cursor,
            fallback_start=fallback_start,
        )
        if block_span is None:
            continue

        start, end = block_span
        cursor = max(cursor, end)
        block_spans.append(MarkdownBlockSpan(block=block, start=start, end=end))

    return block_spans, cursor


def align_ordered_block_spans(
    *,
    document_markdown: str,
    block_spans: list[MarkdownBlockSpan],
    pdf_line_index: PdfLineIndex,
    page_meta: dict[int, dict[str, float]],
    line_region_matcher: Callable[[str, Sequence[PdfRegion]], list[LineRegion]]
    | None = None,
) -> list[DocumentFragmentSpan]:
    fragments: list[DocumentFragmentSpan] = []
    consumed_positions: set[int] = set()
    local_index = 0

    while local_index < len(block_spans):
        position = local_index
        if position in consumed_positions:
            local_index += 1
            continue

        single_window = [block_spans[position]]
        best_positions = [position]
        best_window = single_window
        best_fragments = _align_block_line_fragments(
            document_markdown=document_markdown,
            block_spans=single_window,
            pdf_line_index=pdf_line_index,
            page_meta=page_meta,
        )
        best_score = _window_alignment_score(best_fragments)
        single_score = best_score

        if _window_alignment_is_weak(best_fragments):
            candidate_windows: list[tuple[list[int], list[MarkdownBlockSpan]]] = []
            for size in (2, 3):
                for start_local in range(
                    max(0, local_index - size + 1),
                    min(local_index + 1, len(block_spans) - size + 1),
                ):
                    end_local = start_local + size
                    if not (start_local <= local_index < end_local):
                        continue
                    window_positions = list(range(start_local, end_local))
                    if any(
                        window_position in consumed_positions
                        for window_position in window_positions
                    ):
                        continue
                    candidate_windows.append(
                        (
                            window_positions,
                            [
                                block_spans[window_position]
                                for window_position in window_positions
                            ],
                        )
                    )

            for candidate_positions, candidate_window in candidate_windows:
                candidate_fragments = _align_block_line_fragments(
                    document_markdown=document_markdown,
                    block_spans=candidate_window,
                    pdf_line_index=pdf_line_index,
                    page_meta=page_meta,
                )
                candidate_score = _window_alignment_score(candidate_fragments)
                if candidate_score > best_score:
                    best_positions = candidate_positions
                    best_window = candidate_window
                    best_fragments = candidate_fragments
                    best_score = candidate_score

        use_expanded_window = len(best_window) > 1 and best_score > single_score
        if best_fragments and (
            not _window_alignment_is_weak(best_fragments) or use_expanded_window
        ):
            fragments.extend(best_fragments)
            consumed_positions.update(best_positions)
            local_index = max(
                local_index + 1,
                best_positions[-1] + 1,
            )
            continue

        block_span = block_spans[position]
        pdf_block_region = block_to_pdf_region(block_span.block, page_meta)
        ocr_block_region: OcrBlockRegion | None = None
        if pdf_block_region is None:
            ocr_block_region = block_to_ocr_region(block_span.block)
        content = block_span.block["content"]
        line_regions = (
            tuple(line_region_matcher(str(content), [pdf_block_region]))
            if line_region_matcher is not None and pdf_block_region is not None
            else ()
        )
        fragments.append(
            DocumentFragmentSpan(
                start=block_span.start,
                end=block_span.end,
                pdf_block_region=pdf_block_region,
                ocr_block_region=ocr_block_region,
                line_regions=line_regions,
            )
        )
        consumed_positions.add(position)
        local_index += 1

    return fragments


def align_text_ordered_block_spans(
    *,
    block_spans: list[MarkdownBlockSpan],
) -> list[DocumentFragmentSpan]:
    fragments: list[DocumentFragmentSpan] = []
    for block_span in block_spans:
        fragments.append(
            DocumentFragmentSpan(
                start=block_span.start,
                end=block_span.end,
                pdf_block_region=None,
                ocr_block_region=block_to_ocr_region(block_span.block),
                line_regions=(),
            )
        )
    return fragments


def build_page_fragment_spans(
    *,
    document_markdown: str,
    bbox_index: BboxIndex | None,
    pdf_line_index: PdfLineIndex,
    page_index: int,
    start_cursor: int,
    fallback_start: int | None = None,
    line_region_matcher: Callable[[str, Sequence[PdfRegion]], list[LineRegion]]
    | None = None,
) -> tuple[list[DocumentFragmentSpan], int]:
    return build_pdf_backed_page_fragment_spans(
        document_markdown=document_markdown,
        bbox_index=bbox_index,
        pdf_line_index=pdf_line_index,
        page_index=page_index,
        start_cursor=start_cursor,
        fallback_start=fallback_start,
        line_region_matcher=line_region_matcher,
    )


def build_pdf_backed_page_fragment_spans(
    *,
    document_markdown: str,
    bbox_index: BboxIndex | None,
    pdf_line_index: PdfLineIndex,
    page_index: int,
    start_cursor: int,
    fallback_start: int | None = None,
    line_region_matcher: Callable[[str, Sequence[PdfRegion]], list[LineRegion]]
    | None = None,
) -> tuple[list[DocumentFragmentSpan], int]:
    if not document_markdown or bbox_index is None:
        return [], start_cursor

    page_meta = required_page_meta_by_index(pdf_line_index)
    block_spans, next_cursor = _block_spans_for_page(
        document_markdown=document_markdown,
        bbox_index=bbox_index,
        page_index=page_index,
        start_cursor=start_cursor,
        fallback_start=fallback_start,
    )
    if not block_spans:
        return [], next_cursor

    return (
        align_ordered_block_spans(
            document_markdown=document_markdown,
            block_spans=block_spans,
            pdf_line_index=pdf_line_index,
            page_meta=page_meta,
            line_region_matcher=line_region_matcher,
        ),
        next_cursor,
    )


def build_text_page_fragment_spans(
    *,
    document_markdown: str,
    bbox_index: BboxIndex | None,
    page_index: int,
    start_cursor: int,
    fallback_start: int | None = None,
) -> tuple[list[DocumentFragmentSpan], int]:
    if not document_markdown or bbox_index is None:
        return [], start_cursor

    block_spans, next_cursor = _block_spans_for_page(
        document_markdown=document_markdown,
        bbox_index=bbox_index,
        page_index=page_index,
        start_cursor=start_cursor,
        fallback_start=fallback_start,
    )
    return align_text_ordered_block_spans(block_spans=block_spans), next_cursor
