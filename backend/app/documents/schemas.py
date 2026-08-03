"""Pydantic API schemas for document workflows and selection provenance."""

from __future__ import annotations

from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field

from app.core.schemas import ORMModel
from app.documents.enums import DocumentStatus, RAGIndexingState
from app.documents.progress import DocumentProcessingProgress
from app.selection.contracts import SelectionOffsetRange
from app.selection.geometry import StrictSelectionRect
from app.selection.sentence_indices import SentenceIndex
from app.statement_index.identifier_presentations import (
    StatementNameIdentifierProjection,
)


class PdfRegion(BaseModel):
    """API region payload in PDF coordinate space for a zero-based page."""

    page_index: int = Field(ge=0)
    bbox_2d: list[float] = Field(min_length=4, max_length=4)


class LineRegion(BaseModel):
    """API line-region payload resolved by geometry or line identity."""

    page_index: int = Field(ge=0)
    bbox_2d: list[float] | None = Field(
        default=None,
        min_length=4,
        max_length=4,
    )
    global_line_index: int | None = None
    block_index: int | None = None
    line_index: int | None = None


class SelectionResolvePageRequest(BaseModel):
    """Client selection rectangles for one zero-based PDF page."""

    page_index: int = Field(strict=True, ge=0)
    rects: list[StrictSelectionRect] = Field(min_length=1)


class DocumentChatAnchorPageCreate(BaseModel):
    """Selection geometry persisted with a chat anchor for one PDF page."""

    page_index: int = Field(strict=True, ge=0)
    rects: list[StrictSelectionRect] = Field(min_length=1)


class SelectionPageRead(BaseModel):
    """Persisted selection rectangles grouped by zero-based PDF page."""

    page_index: int = Field(strict=True, ge=0)
    rects: list[StrictSelectionRect]


class ResolvedSelectionPageRead(BaseModel):
    """Complete drawable geometry for one resolved-selection response page."""

    page_index: int = Field(strict=True, ge=0)
    rects: list[StrictSelectionRect] = Field(min_length=1)


class SelectionResolveRequest(BaseModel):
    """Body schema for ``POST /documents/{document_id}/selection/resolve``.

    ``document_id`` comes from the URL path.
    """

    pages: list[SelectionResolvePageRequest] = Field(min_length=1)
    text: str = Field(min_length=1)


class ResolvedSelectionResponse(BaseModel):
    """Compact browser contract for resolved text and durable selection anchors."""

    document_id: UUID
    text: str
    pages: list[ResolvedSelectionPageRead] = Field(min_length=1)
    sentence_indices: list[int]
    source_offsets: SelectionOffsetRange


class DocumentRead(ORMModel):
    """Document list/detail response with validated transient progress data."""

    id: UUID
    title: str
    original_filename: str
    file_size: int
    status: DocumentStatus
    processing_progress: DocumentProcessingProgress | None = None
    rag_indexing_state: RAGIndexingState | None = None
    created_at: datetime
    updated_at: datetime
    project_ids: list[UUID] = Field(default_factory=list)


class DocumentAnnotationMetadata(BaseModel):
    """Revision metadata for the mutable annotated PDF copy."""

    document_id: UUID
    annotation_revision: int
    has_annotated_pdf: bool


class DocumentStatementNameIdentifier(StatementNameIdentifierProjection):
    """API projection retaining display fields outside the resolver model."""


class DocumentStatementCatalogItem(BaseModel):
    document_id: UUID
    document_title: str
    statement_index: int
    name: str
    statement_type: str
    author_label: str | None = None
    system_number: str
    identifiers: list[DocumentStatementNameIdentifier] = Field(default_factory=list)
    aliases: list[str] = Field(default_factory=list)


class DocumentStatementDetailRead(BaseModel):
    """Full statement payload including statement/proof provenance geometry."""

    document_id: UUID
    document_title: str
    statement_index: int
    name: str
    statement_type: str
    author_label: str | None = None
    system_number: str
    identifiers: list[DocumentStatementNameIdentifier] = Field(default_factory=list)
    aliases: list[str] = Field(default_factory=list)
    statement_text: str
    statement_text_origin: Literal["llm", "ocr", "tex"] = "llm"
    body_repair: dict[str, object] | None = None
    proof_text: str | None = None
    references: list[int] = Field(default_factory=list)
    used_by: list[int] = Field(default_factory=list)
    page_indices: list[int] = Field(default_factory=list)
    pdf_regions: list[PdfRegion] = Field(default_factory=list)
    line_regions: list[LineRegion] = Field(default_factory=list)
    markdown_start_line: int | None = None
    markdown_end_line: int | None = None
    proof_page_indices: list[int] = Field(default_factory=list)
    proof_pdf_regions: list[PdfRegion] = Field(default_factory=list)
    proof_line_regions: list[LineRegion] = Field(default_factory=list)
    proof_markdown_start_line: int | None = None
    proof_markdown_end_line: int | None = None


class DocumentChatAnchorCreate(BaseModel):
    """Create payload for preserving a chat selection against a document."""

    thread_id: UUID
    message_id: UUID | None = None
    selected_text: str | None = None
    pages: list[DocumentChatAnchorPageCreate] = Field(min_length=1)
    source_offsets: SelectionOffsetRange | None = None
    sentence_indices: list[SentenceIndex] | None = None


class DocumentChatAnchorRead(ORMModel):
    """Persisted chat anchor rehydrated with selection geometry and source offsets."""

    id: UUID
    document_id: UUID
    thread_id: UUID
    message_id: UUID | None
    selection_index: int | None = Field(ge=0)
    selected_text: str | None
    pages: list[SelectionPageRead]
    source_offsets: SelectionOffsetRange | None = None
    sentence_indices: list[SentenceIndex] | None = None
    created_at: datetime
    updated_at: datetime
