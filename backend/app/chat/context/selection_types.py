from __future__ import annotations

from typing import Any, NotRequired, TypedDict

from app.selection_debug_metrics import SelectionDebugMetrics


class RectInput(TypedDict):
    x0: float
    y0: float
    x1: float
    y1: float


class SelectionPageInput(TypedDict):
    page_index: int
    rects: list[RectInput]


class SelectionOffsetRange(TypedDict):
    start: int | None
    end: int | None


class SelectionStatementInput(TypedDict):
    statement_index: int
    name: str
    statement_type: NotRequired[str | None]
    author_label: NotRequired[str | None]
    system_number: NotRequired[str | None]
    labels: NotRequired[list[dict[str, Any]]]
    references: NotRequired[list[int]]
    used_by: NotRequired[list[int]]
    reference_names: NotRequired[list[str]]
    used_by_names: NotRequired[list[str]]
    matched_parts: NotRequired[list[str]]
    coverage: NotRequired[float | None]


class SelectionExpansionInput(TypedDict):
    original_offsets: SelectionOffsetRange
    expanded_offsets: SelectionOffsetRange
    threshold: float
    expanded_statement_indices: list[int]
    expanded_statement_names: NotRequired[list[str]]


class SelectionInput(TypedDict):
    document_id: str
    document_title: NotRequired[str | None]
    pages: list[SelectionPageInput]
    text: str
    raw_pdf_text: NotRequired[str | None]
    statements: NotRequired[list[SelectionStatementInput]]
    selection_expansion: NotRequired[SelectionExpansionInput | None]
    debug_metrics: NotRequired[SelectionDebugMetrics | None]
