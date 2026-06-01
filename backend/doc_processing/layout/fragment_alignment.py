from __future__ import annotations

from .fragment_interpolation import (
    _fragment_owner_region,
    _interpolated_fragment_spans,
    _line_region_from_candidate,
    _resolve_unanchored_segment,
    line_region_from_candidate,
)
from .fragment_span_builder import (
    _align_block_line_fragments,
    _block_spans_for_page,
    _build_document_fragment_spans,
    _build_page_fragment_spans_from_block_spans,
    _window_alignment_is_weak,
    _window_alignment_score,
    _window_block_regions,
    _window_markdown_text,
    _window_region_bounds,
    build_document_fragment_spans,
    build_document_fragment_spans_for_page,
    build_page_fragment_spans,
)
from .line_candidate_selection import (
    _select_monotonic_line_candidates,
    select_monotonic_line_candidates,
)
from .line_span_candidates import (
    _compact_line_span_candidates,
    _fuzzy_line_span_candidates,
    _gapped_edge_line_span_candidates,
    _line_span_candidates_for_window,
    _variant_span_candidates,
    _window_length_bounds,
    compact_line_span_candidates,
    gapped_edge_line_span_candidates,
    line_span_candidates_for_window,
)

__all__ = [
    "_align_block_line_fragments",
    "_block_spans_for_page",
    "_build_document_fragment_spans",
    "_build_page_fragment_spans_from_block_spans",
    "_compact_line_span_candidates",
    "_fragment_owner_region",
    "_fuzzy_line_span_candidates",
    "_gapped_edge_line_span_candidates",
    "_interpolated_fragment_spans",
    "_line_region_from_candidate",
    "_line_span_candidates_for_window",
    "_resolve_unanchored_segment",
    "_select_monotonic_line_candidates",
    "_variant_span_candidates",
    "_window_alignment_is_weak",
    "_window_alignment_score",
    "_window_block_regions",
    "_window_length_bounds",
    "_window_markdown_text",
    "_window_region_bounds",
    "build_document_fragment_spans",
    "build_document_fragment_spans_for_page",
    "build_page_fragment_spans",
    "compact_line_span_candidates",
    "gapped_edge_line_span_candidates",
    "line_region_from_candidate",
    "line_span_candidates_for_window",
    "select_monotonic_line_candidates",
]
