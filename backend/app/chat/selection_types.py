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


class SelectionInput(TypedDict):
    document_id: str
    document_title: NotRequired[str | None]
    pages: list[SelectionPageInput]
    text: str
    raw_pdf_text: NotRequired[str | None]
    statements: NotRequired[list[dict[str, Any]]]
    selection_expansion: NotRequired[dict[str, Any] | None]
    debug_metrics: NotRequired[SelectionDebugMetrics | None]
