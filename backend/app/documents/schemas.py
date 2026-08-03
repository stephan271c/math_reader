"""Pydantic API schemas for document workflows and selection provenance."""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.core.schemas import ORMModel
from app.documents.enums import DocumentStatus, RAGIndexingState
from app.documents.regions import MAX_CITATION_TARGET_REGIONS
from app.selection.contracts import SelectionOffsetRange
from app.selection.geometry import StrictSelectionRect
from app.selection.sentence_indices import SentenceIndex

PROJECT_DOCUMENT_PAGE_DEFAULT = 50
PROJECT_DOCUMENT_PAGE_MAX = 100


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


class ProjectDocumentProcessingProgress(BaseModel):
    """Compact pipeline progress consumed by project document navigation."""

    phase: Literal["statement_extraction", "embedding", "ocr"]
    completed: int = Field(ge=0)
    total: int | None = Field(default=None, ge=0)
    unit: Literal["parts", "chunks", "pages"]


class ProjectDocumentSummaryRead(BaseModel):
    """Stable identity and display state for one project-owned document."""

    id: UUID
    title: str
    status: DocumentStatus
    processing_progress: ProjectDocumentProcessingProgress | None = None
    rag_indexing_state: RAGIndexingState | None = None


class ProjectDocumentSummaryPageRead(BaseModel):
    """One bounded keyset page of project document summaries."""

    items: list[ProjectDocumentSummaryRead] = Field(
        max_length=PROJECT_DOCUMENT_PAGE_MAX
    )
    next_cursor: UUID | None = None


class ProjectDocumentStatusRequest(BaseModel):
    """Bounded document identities whose mutable processing state is requested."""

    model_config = ConfigDict(extra="forbid")

    document_ids: list[UUID] = Field(
        min_length=1,
        max_length=PROJECT_DOCUMENT_PAGE_MAX,
    )

    @model_validator(mode="after")
    def deduplicate_document_ids(self) -> "ProjectDocumentStatusRequest":
        self.document_ids = list(dict.fromkeys(self.document_ids))
        return self


class ProjectDocumentSummaryRequest(BaseModel):
    """Bounded identities to hydrate with project-owned navigation summaries."""

    model_config = ConfigDict(extra="forbid")

    document_ids: list[UUID] = Field(
        min_length=1,
        max_length=PROJECT_DOCUMENT_PAGE_MAX,
    )

    @model_validator(mode="after")
    def deduplicate_document_ids(self) -> "ProjectDocumentSummaryRequest":
        self.document_ids = list(dict.fromkeys(self.document_ids))
        return self


class ProjectDocumentStatusRead(BaseModel):
    """Mutable processing fields used to patch cached project summaries."""

    id: UUID
    status: DocumentStatus
    processing_progress: ProjectDocumentProcessingProgress | None = None
    rag_indexing_state: RAGIndexingState | None = None


class DocumentAnnotationMetadata(BaseModel):
    """Revision metadata for the mutable annotated PDF copy."""

    document_id: UUID
    annotation_revision: int
    has_annotated_pdf: bool


class DocumentStatementLinesCitationTarget(BaseModel):
    """Preferred statement target resolved through document line identity."""

    kind: Literal["lines"]
    regions: list[LineRegion] = Field(
        min_length=1,
        max_length=MAX_CITATION_TARGET_REGIONS,
    )


class DocumentStatementPdfCitationTarget(BaseModel):
    """Fallback statement target in PDF coordinate space."""

    kind: Literal["pdf"]
    page_indices: list[int] = Field(
        alias="pageIndices",
        max_length=MAX_CITATION_TARGET_REGIONS,
    )
    regions: list[PdfRegion] = Field(max_length=MAX_CITATION_TARGET_REGIONS)


DocumentStatementCitationTarget = Annotated[
    DocumentStatementLinesCitationTarget | DocumentStatementPdfCitationTarget,
    Field(discriminator="kind"),
]


class DocumentStatementCitationTargetRead(BaseModel):
    """Minimal identity and navigation data for a statement citation."""

    document_id: UUID
    statement_index: int
    name: str
    target: DocumentStatementCitationTarget | None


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
