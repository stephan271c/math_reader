from __future__ import annotations

from datetime import datetime
from typing import Any
from uuid import UUID

from pydantic import BaseModel, Field

from app.documents.enums import DocumentStatus
from app.selection.schemas import SelectionPageRequest
from app.shared.schemas import ORMModel


class DocumentRead(ORMModel):
    id: UUID
    title: str
    original_filename: str
    content_type: str | None
    file_size: int
    checksum_sha256: str
    status: DocumentStatus
    created_at: datetime
    updated_at: datetime
    project_ids: list[UUID] = Field(default_factory=list)


class DocumentAnnotationMetadata(BaseModel):
    document_id: UUID
    annotation_revision: int
    annotated_pdf_sha256: str | None = None
    has_annotated_pdf: bool


class DocumentChatAnchorCreate(BaseModel):
    thread_id: UUID
    message_id: UUID | None = None
    selected_text: str | None = None
    pages: list[SelectionPageRequest] = Field(min_length=1)
    source_offsets: dict[str, Any] | None = None
    sentence_indices: list[int] | None = None


class DocumentChatAnchorRead(ORMModel):
    id: UUID
    document_id: UUID
    thread_id: UUID
    message_id: UUID | None
    selected_text: str | None
    pages: list[SelectionPageRequest]
    source_offsets: dict[str, Any] | None = None
    sentence_indices: list[int] | None = None
    created_at: datetime
    updated_at: datetime
