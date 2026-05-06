from __future__ import annotations

from dataclasses import dataclass
from typing import Any, NotRequired, TypedDict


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
    pages: list[SelectionPageInput]
    text: str
    raw_pdf_text: NotRequired[str | None]


class SelectionToolResult(TypedDict, total=False):
    selection_available: bool
    message: str
    document_id: str
    matched_page_index: int
    matched_page_indices: list[int]
    matched_block_indices: list[int]
    matched_blocks_by_page: list[dict[str, Any]]
    snippet: str
    source_offsets: dict[str, Any] | None
    text_match_score: float


@dataclass(slots=True)
class DocumentSummary:
    id: str
    title: str
    status: str
    has_ocr: bool


class PdfChatContext(TypedDict):
    project_id: str
    document_ids: list[str]
    selection: SelectionInput | None
    agentModel: str | None
    agentApiKey: str | None
    agentProvider: NotRequired[str | None]
    agentBaseUrl: str | None
    agentReasoningEffort: NotRequired[str | None]
