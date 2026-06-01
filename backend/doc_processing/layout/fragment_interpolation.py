from __future__ import annotations

from typing import Any

from .layout_region_types import (
    CandidateLine,
    DocumentFragmentSpan,
    LineSpanCandidate,
    MarkdownBlockSpan,
    block_to_region,
    line_to_region,
)
from .line_candidate_selection import _select_monotonic_line_candidates
from .line_span_candidates import _line_span_candidates_for_window
from doc_processing.matching.tokens import NormalizedToken, raw_span_for_token_range


def _fragment_owner_region(
    fragment_start: int,
    fragment_end: int,
    block_spans: list[MarkdownBlockSpan],
) -> dict[str, Any]:
    best_region = block_to_region(block_spans[0].block)
    best_overlap = -1
    for block_span in block_spans:
        overlap = max(
            0, min(fragment_end, block_span.end) - max(fragment_start, block_span.start)
        )
        if overlap > best_overlap:
            best_overlap = overlap
            best_region = block_to_region(block_span.block)
    return best_region


def _line_region_from_candidate(
    line: CandidateLine,
    *,
    mode: str,
) -> dict[str, Any]:
    if mode in {"full", "compact_full"}:
        return line_to_region(
            line.line, match_mode="direct", geometry_relation=line.geometry_relation
        )
    if mode in {"prefix", "suffix"}:
        return line_to_region(
            line.line,
            match_mode="inferred",
            inference_reason="edge_match",
            geometry_relation=line.geometry_relation,
        )
    if mode.startswith("fuzzy_"):
        return line_to_region(
            line.line,
            match_mode="inferred",
            inference_reason="fuzzy_anchor",
            geometry_relation=line.geometry_relation,
        )
    if mode == "gapped_edge":
        return line_to_region(
            line.line,
            match_mode="inferred",
            inference_reason="gapped_edge",
            geometry_relation=line.geometry_relation,
        )
    return line_to_region(
        line.line,
        match_mode="inferred",
        inference_reason="anchor_interpolation",
        geometry_relation=line.geometry_relation,
    )


def _interpolated_fragment_spans(
    *,
    block_start: int,
    block_end: int,
    block_spans: list[MarkdownBlockSpan],
    lines: list[CandidateLine],
    unresolved_line_indices: list[int],
    selected: list[LineSpanCandidate | None],
    block_tokens: list[NormalizedToken],
) -> list[DocumentFragmentSpan]:
    if not unresolved_line_indices:
        return []

    fragments: list[DocumentFragmentSpan] = []
    left_boundary = 0
    right_boundary = len(block_tokens)

    if unresolved_line_indices[0] > 0:
        previous = selected[unresolved_line_indices[0] - 1]
        if previous is not None:
            left_boundary = previous.token_end
    if unresolved_line_indices[-1] + 1 < len(selected):
        following = selected[unresolved_line_indices[-1] + 1]
        if following is not None:
            right_boundary = following.token_start

    if left_boundary >= right_boundary and block_tokens:
        left_boundary = max(0, min(left_boundary, len(block_tokens) - 1))
        right_boundary = max(left_boundary + 1, min(len(block_tokens), right_boundary))

    available_tokens = max(0, right_boundary - left_boundary)
    weights = [
        max(1, len(lines[index].line_tokens)) for index in unresolved_line_indices
    ]
    total_weight = max(1, sum(weights))
    consumed_weight = 0

    for unresolved_index, weight in zip(unresolved_line_indices, weights, strict=True):
        if block_tokens and available_tokens > 0:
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
            raw_span = raw_span_for_token_range(
                block_tokens,
                token_start=token_start,
                token_end=token_end,
            )
            if raw_span is None:
                raw_start = block_start
                raw_end = block_end
            else:
                raw_start = block_start + raw_span[0]
                raw_end = block_start + raw_span[1]
        else:
            raw_start = block_start
            raw_end = block_end

        fragments.append(
            DocumentFragmentSpan(
                start=raw_start,
                end=raw_end,
                block_region=_fragment_owner_region(raw_start, raw_end, block_spans),
                line_regions=(
                    _line_region_from_candidate(
                        lines[unresolved_index], mode="interpolated"
                    ),
                ),
            )
        )

    return fragments


def _resolve_unanchored_segment(
    *,
    lines: list[CandidateLine],
    segment_indices: list[int],
    block_tokens: list[NormalizedToken],
    block_values: list[str],
    left_boundary: int,
    right_boundary: int,
) -> list[LineSpanCandidate | None]:
    if not segment_indices or left_boundary >= right_boundary:
        return [None] * len(segment_indices)

    candidates_by_line = [
        _line_span_candidates_for_window(
            lines[line_index],
            line_offset=line_index,
            block_tokens=block_tokens,
            block_values=block_values,
            start_token=left_boundary,
            end_token=right_boundary,
            include_gapped_edge=True,
        )
        for line_index in segment_indices
    ]
    return _select_monotonic_line_candidates(candidates_by_line)


line_region_from_candidate = _line_region_from_candidate
