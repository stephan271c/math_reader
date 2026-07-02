"""Sanitized app payload shape for selection-resolution debug telemetry.

Document selection resolution builds these metrics in doc_processing. The app
keeps only known, JSON-safe fields before logging or echoing request metadata.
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


_ALLOWED_METHODS = set(SELECTION_RESOLUTION_METHODS)
_METHOD_FIELDS = {"resolution_method", "final_resolution_method"}
_FLOAT_FIELDS = {"text_match_score"}
_INT_FIELDS = {
    "raw_text_length",
    "resolved_text_length",
    "selected_line_count",
    "mapped_line_count",
    "raw_line_count",
    "partial_line_expansion_count",
}
_INDEX_LIST_FIELDS = {"selected_page_indices", "expanded_statement_indices"}
_BOOL_FIELDS = {
    "preserved_raw_edges",
    "fell_back_to_raw",
    "partial_line_expanded",
    "has_source_offsets",
    "statement_expanded",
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
