from __future__ import annotations

from dataclasses import dataclass
from typing import TypedDict

from app.chat.context.model_document_status import ModelDocumentStatus


@dataclass(slots=True)
class DocumentSummary:
    id: str
    title: str
    status: ModelDocumentStatus


class ProjectDocumentContextItem(TypedDict):
    id: str
    title: str
    status: ModelDocumentStatus
    is_current: bool


class ProjectDocumentSnapshotContext(TypedDict):
    id: str
    title: str
    status: str
    checksum_sha256: str | None
    source_pdf_sha256: str | None
    ocr_markdown_sha256: str | None
    ocr_blocks_sha256: str | None


class ProjectDocumentContextEvent(TypedDict):
    item: ProjectDocumentContextItem
    snapshot: ProjectDocumentSnapshotContext


class ProjectDocumentsContext(TypedDict):
    total_count: int
    rendered_count: int
    truncated: bool
    items: list[ProjectDocumentContextItem]
