from __future__ import annotations

from collections.abc import Callable
from typing import Any

from .candidate_lines import candidate_line_groups
from .fragment_interpolation import (
    _fragment_owner_region,
    _interpolated_fragment_spans,
    _line_region_from_candidate,
    _resolve_unanchored_segment,
)
from .layout_region_types import (
    DocumentFragmentSpan,
    MarkdownBlockSpan,
    block_to_region,
)
from .line_candidate_selection import _select_monotonic_line_candidates
from .line_span_candidates import _line_span_candidates_for_window
from .pdf_line_index import normalize_geometry_match_text
from doc_processing.extraction.statement_offsets import find_statement_span_near
from doc_processing.matching.tokens import normalize_tokens_with_spans, token_values


def _window_block_regions(block_spans: list[MarkdownBlockSpan]) -> list[dict[str, Any]]:
    return [block_to_region(block_span.block) for block_span in block_spans]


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
            match_mode = line_region.get("match_mode")
            inference_reason = line_region.get("inference_reason")
            if match_mode == "direct" or inference_reason in {
                "edge_match",
                "gapped_edge",
            }:
                strong_anchors += 1
            elif inference_reason == "fuzzy_anchor":
                fuzzy_anchors += 1
    return strong_anchors == 0


def _align_block_line_fragments(
    *,
    document_markdown: str,
    block_spans: list[MarkdownBlockSpan],
    pdf_line_index: dict[str, Any] | None,
) -> list[DocumentFragmentSpan]:
    if not pdf_line_index:
        return []

    if not block_spans:
        return []

    window_start, window_end = _window_region_bounds(block_spans)
    block_text = _window_markdown_text(document_markdown, block_spans)
    block_regions = _window_block_regions(block_spans)
    candidate_groups = candidate_line_groups(pdf_line_index, block_regions)
    lines = [line for group in candidate_groups for line in group]
    if not lines:
        return []

    block_tokens = normalize_tokens_with_spans(
        block_text, normalize_geometry_match_text
    )
    block_values = token_values(block_tokens)
    if not block_tokens:
        return []

    candidates_by_line = [
        _line_span_candidates_for_window(
            line,
            line_offset=line_index,
            block_tokens=block_tokens,
            block_values=block_values,
            start_token=0,
            end_token=len(block_tokens),
        )
        for line_index, line in enumerate(lines)
    ]
    selected = _select_monotonic_line_candidates(candidates_by_line)

    segment_start = 0
    while segment_start < len(selected):
        if selected[segment_start] is not None:
            segment_start += 1
            continue
        segment_end = segment_start
        while segment_end < len(selected) and selected[segment_end] is None:
            segment_end += 1

        left_boundary = 0
        right_boundary = len(block_tokens)
        if segment_start > 0 and selected[segment_start - 1] is not None:
            left_boundary = selected[segment_start - 1].token_end
        if segment_end < len(selected) and selected[segment_end] is not None:
            right_boundary = selected[segment_end].token_start

        resolved_segment = _resolve_unanchored_segment(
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
                selected[line_index] = candidate
        segment_start = segment_end

    fragments: list[DocumentFragmentSpan] = []
    unresolved: list[int] = []
    for line_index, (line, candidate) in enumerate(zip(lines, selected, strict=True)):
        if candidate is None:
            unresolved.append(line_index)
            continue
        if unresolved:
            fragments.extend(
                _interpolated_fragment_spans(
                    block_start=window_start,
                    block_end=window_end,
                    block_spans=block_spans,
                    lines=lines,
                    unresolved_line_indices=unresolved,
                    selected=selected,
                    block_tokens=block_tokens,
                )
            )
            unresolved = []

        fragments.append(
            DocumentFragmentSpan(
                start=window_start + candidate.raw_start,
                end=window_start + candidate.raw_end,
                block_region=_fragment_owner_region(
                    window_start + candidate.raw_start,
                    window_start + candidate.raw_end,
                    block_spans,
                ),
                line_regions=(_line_region_from_candidate(line, mode=candidate.mode),),
            )
        )

    if unresolved:
        fragments.extend(
            _interpolated_fragment_spans(
                block_start=window_start,
                block_end=window_end,
                block_spans=block_spans,
                lines=lines,
                unresolved_line_indices=unresolved,
                selected=selected,
                block_tokens=block_tokens,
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
            match_mode = line_region.get("match_mode")
            inference_reason = line_region.get("inference_reason")
            if match_mode == "direct" or inference_reason in {
                "edge_match",
                "fuzzy_anchor",
                "gapped_edge",
            }:
                anchors += 1
    return anchors, lines, covered_chars


def _build_document_fragment_spans(
    document_markdown: str,
    bbox_index: dict[str, Any] | None,
    pdf_line_index: dict[str, Any] | None,
    *,
    line_region_matcher: Callable[[str, list[dict[str, Any]]], list[dict[str, Any]]]
    | None = None,
) -> list[DocumentFragmentSpan]:
    if not document_markdown or not bbox_index:
        return []

    block_spans: list[MarkdownBlockSpan] = []
    cursor = 0

    for block in bbox_index.get("blocks", []):
        if not isinstance(block, dict):
            continue
        content = block.get("content")
        if not isinstance(content, str) or not content.strip():
            continue

        block_span = find_statement_span_near(
            document_markdown,
            content,
            start_at=cursor,
        )
        if block_span is None:
            continue

        start, end = block_span
        cursor = max(cursor, end)
        block_spans.append(MarkdownBlockSpan(block=block, start=start, end=end))

    fragments: list[DocumentFragmentSpan] = []
    page_to_positions: dict[int, list[int]] = {}
    for position, block_span in enumerate(block_spans):
        page_to_positions.setdefault(int(block_span.block["page_index"]), []).append(
            position
        )

    consumed_positions: set[int] = set()
    for page_index in sorted(page_to_positions):
        positions = page_to_positions[page_index]
        position_to_local = {position: idx for idx, position in enumerate(positions)}
        local_index = 0
        while local_index < len(positions):
            position = positions[local_index]
            if position in consumed_positions:
                local_index += 1
                continue

            single_window = [block_spans[position]]
            best_window = single_window
            best_fragments = _align_block_line_fragments(
                document_markdown=document_markdown,
                block_spans=single_window,
                pdf_line_index=pdf_line_index,
            )
            best_score = _window_alignment_score(best_fragments)
            single_score = best_score

            if _window_alignment_is_weak(best_fragments):
                candidate_windows: list[list[MarkdownBlockSpan]] = []
                for size in (2, 3):
                    for start_local in range(
                        max(0, local_index - size + 1),
                        min(local_index + 1, len(positions) - size + 1),
                    ):
                        end_local = start_local + size
                        if not (start_local <= local_index < end_local):
                            continue
                        window_positions = positions[start_local:end_local]
                        if any(
                            window_position in consumed_positions
                            for window_position in window_positions
                        ):
                            continue
                        candidate_windows.append(
                            [
                                block_spans[window_position]
                                for window_position in window_positions
                            ]
                        )

                for candidate_window in candidate_windows:
                    candidate_fragments = _align_block_line_fragments(
                        document_markdown=document_markdown,
                        block_spans=candidate_window,
                        pdf_line_index=pdf_line_index,
                    )
                    candidate_score = _window_alignment_score(candidate_fragments)
                    if candidate_score > best_score:
                        best_window = candidate_window
                        best_fragments = candidate_fragments
                        best_score = candidate_score

            use_expanded_window = len(best_window) > 1 and best_score > single_score
            if best_fragments and (
                not _window_alignment_is_weak(best_fragments) or use_expanded_window
            ):
                fragments.extend(best_fragments)
                for block_span in best_window:
                    consumed_positions.add(block_spans.index(block_span))
                local_index = max(
                    local_index + 1,
                    position_to_local[block_spans.index(best_window[-1])] + 1,
                )
                continue

            block_span = block_spans[position]
            block_region = block_to_region(block_span.block)
            content = block_span.block.get("content", "")
            fragments.append(
                DocumentFragmentSpan(
                    start=block_span.start,
                    end=block_span.end,
                    block_region=block_region,
                    line_regions=tuple(
                        line_region_matcher(str(content), [block_region])
                        if line_region_matcher is not None
                        else ()
                    ),
                )
            )
            consumed_positions.add(position)
            local_index += 1

    return fragments


def _block_spans_for_page(
    *,
    document_markdown: str,
    bbox_index: dict[str, Any],
    page_index: int,
    start_cursor: int,
) -> tuple[list[MarkdownBlockSpan], int]:
    block_spans: list[MarkdownBlockSpan] = []
    cursor = start_cursor

    page_block_indices = bbox_index.get("page_to_blocks", {}).get(page_index, [])
    for local_block_index in page_block_indices:
        try:
            block = bbox_index["blocks"][local_block_index]
        except (IndexError, KeyError, TypeError):
            continue
        if not isinstance(block, dict):
            continue
        content = block.get("content")
        if not isinstance(content, str) or not content.strip():
            continue

        block_span = find_statement_span_near(
            document_markdown,
            content,
            start_at=cursor,
        )
        if block_span is None:
            continue

        start, end = block_span
        cursor = max(cursor, end)
        block_spans.append(MarkdownBlockSpan(block=block, start=start, end=end))

    return block_spans, cursor


def _build_page_fragment_spans_from_block_spans(
    *,
    document_markdown: str,
    block_spans: list[MarkdownBlockSpan],
    pdf_line_index: dict[str, Any] | None,
    line_region_matcher: Callable[[str, list[dict[str, Any]]], list[dict[str, Any]]]
    | None = None,
) -> list[DocumentFragmentSpan]:
    fragments: list[DocumentFragmentSpan] = []
    consumed_positions: set[int] = set()
    local_index = 0
    position_to_local = {position: position for position in range(len(block_spans))}

    while local_index < len(block_spans):
        position = local_index
        if position in consumed_positions:
            local_index += 1
            continue

        single_window = [block_spans[position]]
        best_window = single_window
        best_fragments = _align_block_line_fragments(
            document_markdown=document_markdown,
            block_spans=single_window,
            pdf_line_index=pdf_line_index,
        )
        best_score = _window_alignment_score(best_fragments)
        single_score = best_score

        if _window_alignment_is_weak(best_fragments):
            candidate_windows: list[list[MarkdownBlockSpan]] = []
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
                        [
                            block_spans[window_position]
                            for window_position in window_positions
                        ]
                    )

            for candidate_window in candidate_windows:
                candidate_fragments = _align_block_line_fragments(
                    document_markdown=document_markdown,
                    block_spans=candidate_window,
                    pdf_line_index=pdf_line_index,
                )
                candidate_score = _window_alignment_score(candidate_fragments)
                if candidate_score > best_score:
                    best_window = candidate_window
                    best_fragments = candidate_fragments
                    best_score = candidate_score

        use_expanded_window = len(best_window) > 1 and best_score > single_score
        if best_fragments and (
            not _window_alignment_is_weak(best_fragments) or use_expanded_window
        ):
            fragments.extend(best_fragments)
            for block_span in best_window:
                consumed_positions.add(block_spans.index(block_span))
            local_index = max(
                local_index + 1,
                position_to_local[block_spans.index(best_window[-1])] + 1,
            )
            continue

        block_span = block_spans[position]
        block_region = block_to_region(block_span.block)
        content = block_span.block.get("content", "")
        fragments.append(
            DocumentFragmentSpan(
                start=block_span.start,
                end=block_span.end,
                block_region=block_region,
                line_regions=tuple(
                    line_region_matcher(str(content), [block_region])
                    if line_region_matcher is not None
                    else ()
                ),
            )
        )
        consumed_positions.add(position)
        local_index += 1

    return fragments


def build_document_fragment_spans_for_page(
    *,
    document_markdown: str,
    bbox_index: dict[str, Any] | None,
    pdf_line_index: dict[str, Any] | None,
    page_index: int,
    start_cursor: int,
    line_region_matcher: Callable[[str, list[dict[str, Any]]], list[dict[str, Any]]]
    | None = None,
) -> tuple[list[DocumentFragmentSpan], int]:
    if not document_markdown or not bbox_index:
        return [], start_cursor

    block_spans, next_cursor = _block_spans_for_page(
        document_markdown=document_markdown,
        bbox_index=bbox_index,
        page_index=page_index,
        start_cursor=start_cursor,
    )
    if not block_spans:
        return [], next_cursor

    return (
        _build_page_fragment_spans_from_block_spans(
            document_markdown=document_markdown,
            block_spans=block_spans,
            pdf_line_index=pdf_line_index,
            line_region_matcher=line_region_matcher,
        ),
        next_cursor,
    )


build_document_fragment_spans = _build_document_fragment_spans
build_page_fragment_spans = build_document_fragment_spans_for_page
