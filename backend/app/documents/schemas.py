"""Pydantic API schemas for document workflows and selection provenance."""

from __future__ import annotations

from datetime import datetime
import math
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.core.schemas import ORMModel
from app.documents.enums import DocumentStatus
from app.documents.progress import DocumentProcessingProgress
from app.selection.geometry import StrictSelectionRect
from app.selection.sentence_indices import SentenceIndex
from app.selection.debug_metrics import SelectionDebugMetrics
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


class SelectionRectRead(BaseModel):
    x0: float
    y0: float
    x1: float
    y1: float


class SelectionPageRead(BaseModel):
    """Resolved selection rectangles grouped by zero-based PDF page."""

    page_index: int = Field(ge=0)
    rects: list[SelectionRectRead]


class SelectionResolveRequest(BaseModel):
    """Body schema for ``POST /documents/{document_id}/selection/resolve``.

    ``document_id`` comes from the URL path.
    """

    pages: list[SelectionResolvePageRequest] = Field(min_length=1)
    text: str = Field(min_length=1)


class SelectionMarkdownLocation(BaseModel):
    """Markdown citation span with one-based lines and zero-based half-open offsets."""

    start_line: int | None
    end_line: int | None
    start_offset: int | None
    end_offset: int | None


class SelectionStatementLabelInput(BaseModel):
    """Exact canonical lookup label transported through selection workflows."""

    model_config = ConfigDict(extra="forbid")

    kind: str = Field(strict=True)
    type: str = Field(strict=True)
    label: str = Field(strict=True)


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
    statement_type: str
    author_label: str | None = None
    system_number: str
    labels: list[SelectionStatementLabelInput] = Field(default_factory=list)
    references: list[int] = Field(default_factory=list)
    used_by: list[int] = Field(default_factory=list)
    reference_names: list[str] = Field(default_factory=list)
    used_by_names: list[str] = Field(default_factory=list)
    matched_parts: list[str] = Field(default_factory=list)
    coverage: float | None = None
    statement_coverage: float | None = None
    proof_coverage: float | None = None
    record_coverage: float | None = None
    selection_precision: float | None = None
    coverage_method: Literal["offsets", "line_identity", "bbox"] | None = None
    markdown_location: SelectionMarkdownLocation = Field(
        default_factory=empty_selection_markdown_location
    )
    proof_markdown_location: SelectionMarkdownLocation = Field(
        default_factory=empty_selection_markdown_location
    )

    @model_validator(mode="after")
    def validate_coverage_compatibility_alias(self) -> "SelectionStatementContext":
        if (
            self.coverage is not None
            and self.record_coverage is not None
            and not math.isclose(self.coverage, self.record_coverage)
        ):
            raise ValueError("coverage and record_coverage must not disagree")
        return self


class SelectionOffsetRange(BaseModel):
    """Nullable pair of zero-based half-open offsets for resolved source text."""

    model_config = ConfigDict(extra="forbid")

    start: int | None
    end: int | None

    @field_validator("start", "end", mode="before")
    @classmethod
    def reject_coerced_offsets(cls, value: object) -> object:
        if value is None:
            return value
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError("selection offsets must be strict integers or null")
        if value < 0:
            raise ValueError("selection offsets must be non-negative")
        return value

    @model_validator(mode="after")
    def validate_offset_range(self) -> "SelectionOffsetRange":
        if self.start is None and self.end is None:
            return self
        if self.start is None or self.end is None:
            raise ValueError("selection offsets must include both start and end")
        if self.end <= self.start:
            raise ValueError("selection offsets must satisfy start < end")
        return self

    @property
    def has_known_span(self) -> bool:
        return self.start is not None and self.end is not None


class MatchedBlocksByPagePayload(BaseModel):
    page_index: int
    block_indices: list[int]


class SelectionExpansion(BaseModel):
    original_offsets: SelectionOffsetRange
    expanded_offsets: SelectionOffsetRange
    threshold: float
    policy: Literal["majority_record", "partwise", "either_part_record_trigger"] = (
        "majority_record"
    )
    expanded_statement_indices: list[int]
    expanded_statement_names: list[str] = Field(default_factory=list)


class ResolvedSelectionResponse(BaseModel):
    """Selection resolution result with text, geometry, provenance, and metrics."""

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
    resolved_pages: list[SelectionPageRead] | None = None
    debug_metrics: SelectionDebugMetrics | None = None

    @model_validator(mode="after")
    def validate_text_match_score_compatibility(
        self,
    ) -> "ResolvedSelectionResponse":
        debug_score = (
            self.debug_metrics.get("text_match_score")
            if self.debug_metrics is not None
            else None
        )
        if debug_score is not None and not math.isclose(
            self.text_match_score,
            debug_score,
        ):
            raise ValueError(
                "text_match_score must match the canonical debug projection"
            )
        return self


class DocumentRead(ORMModel):
    """Document list/detail response with validated transient progress data."""

    id: UUID
    title: str
    original_filename: str
    file_size: int
    checksum_sha256: str
    status: DocumentStatus
    processing_progress: DocumentProcessingProgress | None = None
    created_at: datetime
    updated_at: datetime
    project_ids: list[UUID] = Field(default_factory=list)


class DocumentAnnotationMetadata(BaseModel):
    """Revision metadata for the mutable annotated PDF copy."""

    document_id: UUID
    annotation_revision: int
    annotated_pdf_sha256: str | None = None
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
    fidelity: dict[str, object] | None = None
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
