"""Sanitized app payload shape for selection-resolution debug telemetry.

Document selection resolution builds canonical metrics in doc_processing and
the response serializer projects this temporary flat-v1 contract. The same flat
shape is accepted on chat requests and copied into structured logs after
sanitization; persisted chat selection snapshots intentionally omit it.
"""

from __future__ import annotations

import math
from typing import NotRequired, TypedDict, cast

from doc_processing.selection.resolution import (
    SELECTION_RESOLUTION_METHODS,
    SelectionResolutionMethod,
)


class SelectionDebugMetrics(TypedDict, total=False):
    """Optional diagnostics for selection resolution and statement expansion.

    Page and statement index lists use the same zero-based conventions as the
    resolved selection payload; malformed telemetry fields are dropped.
    """

    resolution_method: SelectionResolutionMethod
    final_resolution_method: SelectionResolutionMethod
    text_match_score: float
    raw_text_length: int
    resolved_text_length: int
    selected_line_count: int
    mapped_line_count: int
    raw_line_count: int
    selected_page_indices: list[int]
    preserved_raw_edges: bool
    fell_back_to_raw: bool
    partial_line_expanded: bool
    partial_line_expansion_count: int
    has_source_offsets: bool
    statement_expanded: bool
    expanded_statement_indices: NotRequired[list[int]]
    text_match_score_semantics: str
    raw_coverage: float
    candidate_excess_token_count: int
    candidate_excess_ratio: float
    candidate_extra_token_budget: int
    unmatched_raw_only_at_edges: bool
    raw_edge_outcome_reason: str
    ordered_correspondence_count: int
    raw_edge_policy_id: str
    normalization_profile_id: str
    partial_line_outcome: str
    partial_line_ambiguous: bool
    partial_line_genuinely_partial_width: bool
    inpainting_gap_count: int
    inpainting_accepted_gap_count: int
    inpainting_rejected_gap_count: int
    inpainting_crossing_gap_count: int
    inpainting_over_budget_gap_count: int


_ALLOWED_METHODS = set(SELECTION_RESOLUTION_METHODS)
_METHOD_FIELDS = {"resolution_method", "final_resolution_method"}
_FLOAT_FIELDS = {"text_match_score", "raw_coverage", "candidate_excess_ratio"}
_INT_FIELDS = {
    "raw_text_length",
    "resolved_text_length",
    "selected_line_count",
    "mapped_line_count",
    "raw_line_count",
    "partial_line_expansion_count",
    "candidate_excess_token_count",
    "candidate_extra_token_budget",
    "ordered_correspondence_count",
    "inpainting_gap_count",
    "inpainting_accepted_gap_count",
    "inpainting_rejected_gap_count",
    "inpainting_crossing_gap_count",
    "inpainting_over_budget_gap_count",
}
_INDEX_LIST_FIELDS = {"selected_page_indices", "expanded_statement_indices"}
_BOOL_FIELDS = {
    "preserved_raw_edges",
    "fell_back_to_raw",
    "partial_line_expanded",
    "has_source_offsets",
    "statement_expanded",
    "unmatched_raw_only_at_edges",
    "partial_line_ambiguous",
    "partial_line_genuinely_partial_width",
}
_STRING_FIELD_VALUES = {
    "text_match_score_semantics": {
        "legacy_sequence_matcher_ratio_v1_not_used_for_policy"
    },
    "raw_edge_outcome_reason": {
        "empty_raw_kept_aligned",
        "empty_candidate_used_raw",
        "punctuation_exact_kept_aligned",
        "punctuation_only_used_raw",
        "raw_fully_explained",
        "raw_edges_spliced",
        "inpainted_markdown_preserved",
        "candidate_excess_used_raw",
        "raw_middle_missing_used_raw",
        "raw_coverage_too_low_used_raw",
    },
    "raw_edge_policy_id": {
        "selection-directional-evidence-v1",
        "selection-directional-evidence-v2",
    },
    "normalization_profile_id": {"rendered-alignment-tokens-v1"},
    "partial_line_outcome": {
        "not_applicable",
        "smallest_mapped_fragment",
        "whole_mapped_line",
        "raw_selected_text",
    },
}
# Metrics are observability data, not source-of-truth selection state, so large
# index lists are dropped before they can be logged or round-tripped.
_MAX_INDEX_LIST_LENGTH = 100


def sanitize_selection_debug_metrics(value: object) -> SelectionDebugMetrics | None:
    """Keep recognized metric fields from untrusted app payloads.

    Invalid fields are omitted instead of rejecting the surrounding selection
    because debug metrics should not control selection replay behavior.
    """

    if not isinstance(value, dict):
        return None

    clean: dict[str, object] = {}
    for key, item in value.items():
        if key in _METHOD_FIELDS:
            if isinstance(item, str) and item in _ALLOWED_METHODS:
                clean[key] = item
        elif key in _FLOAT_FIELDS:
            number = _finite_number(item)
            if number is not None:
                clean[key] = number
        elif key in _INT_FIELDS:
            integer = _non_negative_int(item)
            if integer is not None:
                clean[key] = integer
        elif key in _INDEX_LIST_FIELDS:
            indices = _index_list(item)
            if indices is not None:
                clean[key] = indices
        elif key in _BOOL_FIELDS and isinstance(item, bool):
            clean[key] = item
        elif (
            key in _STRING_FIELD_VALUES
            and isinstance(item, str)
            and item in _STRING_FIELD_VALUES[key]
        ):
            clean[key] = item

    crossing = clean.get("inpainting_crossing_gap_count")
    over_budget = clean.get("inpainting_over_budget_gap_count")
    accepted = clean.get("inpainting_accepted_gap_count")
    if isinstance(crossing, int) and isinstance(over_budget, int):
        rejected = crossing + over_budget
        clean["inpainting_rejected_gap_count"] = rejected
        if isinstance(accepted, int):
            clean["inpainting_gap_count"] = accepted + rejected

    return cast(SelectionDebugMetrics, clean) if clean else None


def _finite_number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _non_negative_int(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _index_list(value: object) -> list[int] | None:
    if not isinstance(value, list) or len(value) > _MAX_INDEX_LIST_LENGTH:
        return None
    if any(
        isinstance(item, bool) or not isinstance(item, int) or item < 0
        for item in value
    ):
        return None
    return list(value)
