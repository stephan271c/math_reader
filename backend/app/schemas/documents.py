from __future__ import annotations

from datetime import datetime
from typing import Any
from uuid import UUID

from pydantic import BaseModel, Field

from app.models.enums import DocumentStatus
from app.schemas.common import ORMModel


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
    project_ids: list[UUID] = []


class LinkExistingDocumentsRequest(BaseModel):
    document_ids: list[UUID] = Field(min_length=1)


class DocumentArtifactUpdate(BaseModel):
    ocr_markdown: str | None = None
    ocr_blocks_json: dict[str, Any] | list[Any] | None = None
    resolved_statements_json: dict[str, Any] | None = None
    statement_highlights_json: list[dict[str, Any]] | None = None
    rag_manifest_json: dict[str, Any] | None = None
    status: DocumentStatus


class SelectionContextResponse(BaseModel):
    document_id: UUID
    matched_page_index: int
    matched_page_indices: list[int]
    matched_block_indices: list[int]
    matched_blocks_by_page: list[dict[str, Any]]
    snippet: str
    source_offsets: dict[str, int | None]
    text_match_score: float
