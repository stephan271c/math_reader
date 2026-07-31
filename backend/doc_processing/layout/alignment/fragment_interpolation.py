from __future__ import annotations

from collections.abc import Callable

from ..artifacts.bbox_index import IndexedOcrBlock
from ..layout_region_types import (
    CandidateLine,
    DocumentFragmentSpan,
    LineRegion,
    LineRegionSourceMode,
    MarkdownBlockSpan,
    PdfBlockRegion,
    LineSpanCandidate,
    line_to_region,
)
from .line_match_modes import line_match_kind_from_region_source_mode
from .line_candidate_selection import select_monotonic_line_candidates
from .line_span_candidates import line_span_candidates_for_window
from doc_processing.matching.tokens import TokenWindow


def fragment_owner_region(
    fragment_start: int,
    fragment_end: int,
    block_spans: list[MarkdownBlockSpan],
    pdf_region_for_block: Callable[[IndexedOcrBlock], PdfBlockRegion],
) -> PdfBlockRegion:
    best_region = pdf_region_for_block(block_spans[0].block)
    best_overlap = -1
    for block_span in block_spans:
        overlap = max(
            0, min(fragment_end, block_span.end) - max(fragment_start, block_span.start)
        )
        if overlap > best_overlap:
            best_overlap = overlap
            best_region = pdf_region_for_block(block_span.block)
    return best_region


def line_region_from_candidate(
    line: CandidateLine,
    *,
    mode: LineRegionSourceMode,
) -> LineRegion:
    match_kind = line_match_kind_from_region_source_mode(mode)
    region = line_to_region(
        line.line,
        match_mode=match_kind.match_mode,
        inference_reason=match_kind.inference_reason,
        geometry_relation=line.geometry_relation,
    )
    return region


def interpolated_fragment_spans(
    *,
    block_start: int,
    block_end: int,
    block_spans: list[MarkdownBlockSpan],
    lines: list[CandidateLine],
    unresolved_line_indices: list[int],
    selected: list[LineSpanCandidate | None],
    token_window: TokenWindow,
    pdf_region_for_block: Callable[[IndexedOcrBlock], PdfBlockRegion],
) -> list[DocumentFragmentSpan]:
    """Assign unresolved PDF lines to bounded markdown spans between anchors."""
    if not unresolved_line_indices:
        return []

    fragments: list[DocumentFragmentSpan] = []
    left_boundary = token_window.start_token
    right_boundary = token_window.end_token
    left_anchored = False
    right_anchored = False

    if unresolved_line_indices[0] > 0:
        previous = selected[unresolved_line_indices[0] - 1]
        if previous is not None:
            left_boundary = previous.token_end
            left_anchored = True
    if unresolved_line_indices[-1] + 1 < len(selected):
        following = selected[unresolved_line_indices[-1] + 1]
        if following is not None:
            right_boundary = following.token_start
            right_anchored = True
    interpolation_anchor_status = (
        "anchored" if left_anchored and right_anchored else "unanchored"
    )

    if left_boundary >= right_boundary and token_window.has_tokens:
        left_boundary = max(0, min(left_boundary, token_window.end_token - 1))
        right_boundary = max(
            left_boundary + 1,
            min(token_window.end_token, right_boundary),
        )

    available_tokens = max(0, right_boundary - left_boundary)
    weights = [
        max(1, len(lines[index].line_tokens)) for index in unresolved_line_indices
    ]
    total_weight = max(1, sum(weights))
    consumed_weight = 0

    for unresolved_index, weight in zip(unresolved_line_indices, weights, strict=True):
        if token_window.has_tokens and available_tokens > 0:
            token_start = left_boundary + round(
                available_tokens * consumed_weight / total_weight
            )
            consumed_weight += weight
            token_end = left_boundary + round(
                available_tokens * consumed_weight / total_weight
            )
            token_end = max(token_start + 1, token_end)
            token_end = min(right_boundary, token_end)
            token_start = min(token_start, token_end - 1)
            raw_span = token_window.raw_span_for_absolute_strict(token_start, token_end)
            if raw_span is None:
                raw_start = block_start
                raw_end = block_end
            else:
                raw_start = block_start + raw_span[0]
                raw_end = block_start + raw_span[1]
        else:
            raw_start = block_start
            raw_end = block_end

        line_region = line_region_from_candidate(
            lines[unresolved_index],
            mode="interpolated",
        )
        line_region["interpolation_anchor_status"] = interpolation_anchor_status
        fragments.append(
            DocumentFragmentSpan(
                start=raw_start,
                end=raw_end,
                pdf_block_region=fragment_owner_region(
                    raw_start,
                    raw_end,
                    block_spans,
                    pdf_region_for_block,
                ),
                ocr_block_region=None,
                line_regions=(line_region,),
            )
        )

    return fragments


def resolve_unanchored_segment(
    *,
    lines: list[CandidateLine],
    segment_indices: list[int],
    token_window: TokenWindow,
    left_boundary: int,
    right_boundary: int,
) -> list[LineSpanCandidate | None]:
    """Retry unmatched lines inside the token interval fenced by neighboring anchors."""
    if not segment_indices or left_boundary >= right_boundary:
        return [None] * len(segment_indices)

    candidates_by_line = [
        line_span_candidates_for_window(
            lines[line_index],
            line_offset=line_index,
            token_window=token_window.slice_absolute(left_boundary, right_boundary),
            include_gapped_edge=True,
        )
        for line_index in segment_indices
    ]
    return select_monotonic_line_candidates(candidates_by_line)
