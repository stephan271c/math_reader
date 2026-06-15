from __future__ import annotations

from datetime import datetime
from math import isfinite
from typing import Any
from uuid import UUID

from pydantic import BaseModel, Field, model_validator

from app.core.schemas import ORMModel
from app.documents.enums import DocumentStatus
from app.documents.progress import DocumentProcessingProgress
from app.selection_debug_metrics import SelectionDebugMetrics


class Rect(BaseModel):
    x0: float = Field(strict=True)
    y0: float = Field(strict=True)
    x1: float = Field(strict=True)
    y1: float = Field(strict=True)

    @model_validator(mode="after")
    def normalize_and_validate_area(self) -> Rect:
        if not all(isfinite(value) for value in (self.x0, self.y0, self.x1, self.y1)):
            raise ValueError("rectangle coordinates must be finite")

        x0, x1 = sorted((self.x0, self.x1))
        y0, y1 = sorted((self.y0, self.y1))
        if x1 <= x0 or y1 <= y0:
            raise ValueError("rectangle must have positive area")

        self.x0 = x0
        self.y0 = y0
        self.x1 = x1
        self.y1 = y1
        return self


class PdfRegion(BaseModel):
    page_index: int = Field(ge=0)
    bbox_2d: list[float] = Field(min_length=4, max_length=4)


class LineRegion(BaseModel):
    page_index: int = Field(ge=0)
    bbox_2d: list[float] | None = Field(
        default=None,
        min_length=4,
        max_length=4,
    )
    global_line_index: int | None = None
    block_index: int | None = None
    line_index: int | None = None


class SelectionPageRequest(BaseModel):
    page_index: int = Field(strict=True, ge=0)
    rects: list[Rect] = Field(min_length=1)


class SelectionResolveRequest(BaseModel):
    """Body schema for ``POST /documents/{document_id}/selection/resolve``.

    ``document_id`` comes from the URL path.
    """

    pages: list[SelectionPageRequest] = Field(min_length=1)
    text: str = Field(min_length=1)


class SelectionMarkdownLocation(BaseModel):
    start_line: int | None
    end_line: int | None
    start_offset: int | None
    end_offset: int | None


def empty_selection_markdown_location() -> SelectionMarkdownLocation:
    return SelectionMarkdownLocation(
        start_line=None,
        end_line=None,
        start_offset=None,
        end_offset=None,
    )


class SelectionStatementContext(BaseModel):
    statement_index: int
    name: str
    statement_type: str | None = None
    author_label: str | None = None
    system_number: str | None = None
    labels: list[dict[str, Any]] = Field(default_factory=list)
    references: list[int] = Field(default_factory=list)
    used_by: list[int] = Field(default_factory=list)
    reference_names: list[str] = Field(default_factory=list)
    used_by_names: list[str] = Field(default_factory=list)
    matched_parts: list[str] = Field(default_factory=list)
    coverage: float | None = None
    markdown_location: SelectionMarkdownLocation = Field(
        default_factory=empty_selection_markdown_location
    )
    proof_markdown_location: SelectionMarkdownLocation = Field(
        default_factory=empty_selection_markdown_location
    )


class SelectionOffsetRange(BaseModel):
    start: int | None
    end: int | None


class MatchedBlocksByPagePayload(BaseModel):
    page_index: int
    block_indices: list[int]


class SelectionExpansion(BaseModel):
    original_offsets: SelectionOffsetRange
    expanded_offsets: SelectionOffsetRange
    threshold: float
    expanded_statement_indices: list[int]
    expanded_statement_names: list[str] = Field(default_factory=list)


class ResolvedSelectionResponse(BaseModel):
    document_id: UUID
    text: str
    raw_pdf_text: str
    sentence_indices: list[int]
    source_offsets: SelectionOffsetRange
    matched_page_indices: list[int]
    line_regions: list[LineRegion]
    matched_blocks_by_page: list[MatchedBlocksByPagePayload]
    text_match_score: float
    resolution_method: str
    statements: list[SelectionStatementContext] = Field(default_factory=list)
    selection_expansion: SelectionExpansion | None = None
    resolved_pages: list[SelectionPageRequest] | None = None
    debug_metrics: SelectionDebugMetrics | None = None


class DocumentRead(ORMModel):
    id: UUID
    title: str
    original_filename: str
    content_type: str | None
    file_size: int
    checksum_sha256: str
    status: DocumentStatus
    processing_progress: DocumentProcessingProgress | None = None
    created_at: datetime
    updated_at: datetime
    project_ids: list[UUID] = Field(default_factory=list)


class DocumentAnnotationMetadata(BaseModel):
    document_id: UUID
    annotation_revision: int
    annotated_pdf_sha256: str | None = None
    has_annotated_pdf: bool


class DocumentStatementCatalogItem(BaseModel):
    document_id: UUID
    document_title: str
    statement_index: int
    name: str
    statement_type: str | None = None
    author_label: str | None = None
    system_number: str | None = None
    aliases: list[str] = Field(default_factory=list)


class DocumentStatementDetailRead(BaseModel):
    document_id: UUID
    document_title: str
    statement_index: int
    name: str
    statement_type: str | None = None
    author_label: str | None = None
    system_number: str | None = None
    aliases: list[str] = Field(default_factory=list)
    statement_text: str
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
