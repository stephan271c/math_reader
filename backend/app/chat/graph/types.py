from __future__ import annotations

from dataclasses import dataclass
from typing import NotRequired, TypedDict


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
    currentPdfName: NotRequired[str | None]
    currentPdfDocumentId: NotRequired[str | None]
    agentModel: str | None
    agentApiKey: str | None
    agentProvider: NotRequired[str | None]
    agentBaseUrl: str | None
    agentReasoningEffort: NotRequired[str | None]
