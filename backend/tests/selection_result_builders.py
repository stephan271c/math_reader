from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from doc_processing.selection.resolution import (
    MatchedBlocksByPage,
    SelectionLineRegion,
    SelectionOffsets,
    SelectionResolutionDebugMetrics,
    SelectionResolutionMethod,
    SelectionResolutionResult,
)
from doc_processing.selection.raw_edge_policy import apply_raw_edge_policy


def selection_resolution_result(
    *,
    text: str,
    raw_pdf_text: str | None = None,
    source_offsets: SelectionOffsets | None = None,
    sentence_indices: Sequence[int] = (),
    line_regions: Sequence[SelectionLineRegion] = (),
    matched_page_indices: Sequence[int] = (),
    matched_blocks_by_page: Sequence[MatchedBlocksByPage] = (),
    resolution_method: SelectionResolutionMethod = "alignment",
    selected_page_indices: Sequence[int] = (),
    debug_overrides: dict[str, Any] | None = None,
) -> SelectionResolutionResult:
    offsets = source_offsets or SelectionOffsets(start=None, end=None)
    raw = raw_pdf_text if raw_pdf_text is not None else text
    line_region_tuple = tuple(line_regions)
    matched_page_tuple = tuple(matched_page_indices)
    selected_page_tuple = tuple(selected_page_indices)
    matched_blocks_tuple = tuple(matched_blocks_by_page)
    debug_values: dict[str, Any] = {
        "resolution_method": resolution_method,
        "raw_text_length": len(raw),
        "resolved_text_length": len(text),
        "selected_line_count": len(line_region_tuple),
        "mapped_line_count": len(line_region_tuple)
        if resolution_method != "raw_pdf_text"
        else 0,
        "raw_line_count": 0
        if resolution_method != "raw_pdf_text"
        else len(line_region_tuple),
        "selected_page_indices": selected_page_tuple,
        "partial_line_expanded": False,
        "partial_line_expansion_count": 0,
        "has_source_offsets": offsets.has_valid_span,
        "raw_edge_policy": apply_raw_edge_policy(
            raw_text=raw,
            result_text="" if resolution_method == "raw_pdf_text" else text,
        ),
    }
    if debug_overrides:
        debug_values.update(debug_overrides)

    return SelectionResolutionResult(
        text=text,
        raw_pdf_text=raw,
        sentence_indices=tuple(sentence_indices),
        source_offsets=offsets,
        matched_page_indices=matched_page_tuple,
        line_regions=line_region_tuple,
        matched_blocks_by_page=matched_blocks_tuple,
        resolution_method=resolution_method,
        debug_metrics=SelectionResolutionDebugMetrics(**debug_values),
    )
