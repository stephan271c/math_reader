"""Pydantic API schemas for document workflows and selection provenance."""

from __future__ import annotations

from datetime import UTC, datetime
import json
import math
from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.core.schemas import ORMModel
from app.documents.enums import DocumentStatus, RAGIndexingState
from app.documents.regions import MAX_CITATION_TARGET_REGIONS
from app.selection.contracts import SelectionOffsetRange
from app.selection.geometry import StrictSelectionRect
from app.selection.sentence_indices import SentenceIndex

PROJECT_DOCUMENT_PAGE_DEFAULT = 50
PROJECT_DOCUMENT_PAGE_MAX = 100
DOCUMENT_ANNOTATION_MAX_COUNT = 1_000
DOCUMENT_ANNOTATION_MAX_GEOMETRY_POINTS = 4_096
DOCUMENT_ANNOTATION_MAX_TEXT_LENGTH = 16_384
DOCUMENT_ANNOTATION_MAX_SNAPSHOT_BYTES = 2 * 1024 * 1024
DOCUMENT_ANNOTATION_MAX_REQUEST_BYTES = DOCUMENT_ANNOTATION_MAX_SNAPSHOT_BYTES + 256
DOCUMENT_ANNOTATION_MAX_ID_LENGTH = 256
DOCUMENT_ANNOTATION_MAX_TIMESTAMP_LENGTH = 64
DOCUMENT_ANNOTATION_MAX_EXPECTED_REVISION = 2_147_483_646


class _StrictAnnotationModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class DocumentAnnotationPosition(_StrictAnnotationModel):
    x: float
    y: float

    @model_validator(mode="after")
    def require_finite_coordinates(self) -> "DocumentAnnotationPosition":
        if not math.isfinite(self.x) or not math.isfinite(self.y):
            raise ValueError("annotation coordinates must be finite")
        return self


class DocumentAnnotationSize(_StrictAnnotationModel):
    width: float = Field(ge=0)
    height: float = Field(ge=0)

    @model_validator(mode="after")
    def require_finite_dimensions(self) -> "DocumentAnnotationSize":
        if not math.isfinite(self.width) or not math.isfinite(self.height):
            raise ValueError("annotation dimensions must be finite")
        return self


class DocumentAnnotationRect(_StrictAnnotationModel):
    origin: DocumentAnnotationPosition
    size: DocumentAnnotationSize


class DocumentAnnotationInkStroke(_StrictAnnotationModel):
    points: list[DocumentAnnotationPosition] = Field(
        min_length=1,
        max_length=DOCUMENT_ANNOTATION_MAX_GEOMETRY_POINTS,
    )


class DocumentAnnotationLinePoints(_StrictAnnotationModel):
    start: DocumentAnnotationPosition
    end: DocumentAnnotationPosition


class DocumentAnnotationLineEndings(_StrictAnnotationModel):
    start: int
    end: int


class DocumentAnnotationRectDifferences(_StrictAnnotationModel):
    left: float
    top: float
    right: float
    bottom: float

    @model_validator(mode="after")
    def require_finite_differences(self) -> "DocumentAnnotationRectDifferences":
        if not all(
            math.isfinite(value)
            for value in (self.left, self.top, self.right, self.bottom)
        ):
            raise ValueError("annotation rectangle differences must be finite")
        return self


class DocumentAnnotationObject(_StrictAnnotationModel):
    """JSON-safe allowlist for one durable EmbedPDF annotation object."""

    id: str = Field(min_length=1, max_length=DOCUMENT_ANNOTATION_MAX_ID_LENGTH)
    page_index: int = Field(ge=0)
    type: Literal[1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 15, 28]
    rect: DocumentAnnotationRect
    unrotated_rect: DocumentAnnotationRect | None = None
    created: str | None = Field(
        default=None,
        max_length=DOCUMENT_ANNOTATION_MAX_TIMESTAMP_LENGTH,
        json_schema_extra={"format": "date-time"},
    )
    modified: str | None = Field(
        default=None,
        max_length=DOCUMENT_ANNOTATION_MAX_TIMESTAMP_LENGTH,
        json_schema_extra={"format": "date-time"},
    )
    author: str | None = Field(
        default=None,
        max_length=DOCUMENT_ANNOTATION_MAX_TEXT_LENGTH,
    )
    contents: str | None = Field(
        default=None,
        max_length=DOCUMENT_ANNOTATION_MAX_TEXT_LENGTH,
    )
    subject: str | None = Field(
        default=None,
        max_length=DOCUMENT_ANNOTATION_MAX_TEXT_LENGTH,
    )
    intent: str | None = Field(
        default=None,
        max_length=DOCUMENT_ANNOTATION_MAX_TEXT_LENGTH,
    )
    flags: list[
        Literal[
            "invisible",
            "hidden",
            "print",
            "noZoom",
            "noRotate",
            "noView",
            "readOnly",
            "locked",
            "toggleNoView",
            "lockedContents",
        ]
    ] = Field(default_factory=list, max_length=10)
    rotation: float | None = None
    in_reply_to_id: str | None = Field(
        default=None,
        max_length=DOCUMENT_ANNOTATION_MAX_ID_LENGTH,
    )
    reply_type: int | None = None
    blend_mode: int | None = None
    state: (
        Literal[
            "Marked",
            "Unmarked",
            "Accepted",
            "Rejected",
            "Completed",
            "Cancelled",
            "None",
        ]
        | None
    ) = None
    state_model: Literal["Marked", "Review"] | None = None
    name: int | None = Field(default=None, ge=-1, le=37)
    icon: int | None = Field(default=None, ge=-1, le=37)
    stroke_color: str | None = Field(default=None, max_length=64)
    color: str | None = Field(default=None, max_length=64)
    background_color: str | None = Field(default=None, max_length=64)
    font_color: str | None = Field(default=None, max_length=64)
    overlay_color: str | None = Field(default=None, max_length=64)
    overlay_text: str | None = Field(
        default=None,
        max_length=DOCUMENT_ANNOTATION_MAX_TEXT_LENGTH,
    )
    opacity: float | None = None
    stroke_width: float | None = None
    font_size: float | None = None
    cloudy_border_intensity: float | None = None
    stroke_style: int | None = None
    font_family: int | None = None
    text_align: int | None = None
    vertical_align: int | None = None
    line_ending: int | None = None
    stroke_dash_array: list[float] | None = Field(
        default=None,
        max_length=DOCUMENT_ANNOTATION_MAX_GEOMETRY_POINTS,
    )
    overlay_text_repeat: bool | None = None
    segment_rects: list[DocumentAnnotationRect] | None = Field(
        default=None,
        max_length=DOCUMENT_ANNOTATION_MAX_GEOMETRY_POINTS,
    )
    vertices: list[DocumentAnnotationPosition] | None = Field(
        default=None,
        max_length=DOCUMENT_ANNOTATION_MAX_GEOMETRY_POINTS,
    )
    ink_list: list[DocumentAnnotationInkStroke] | None = Field(
        default=None,
        max_length=DOCUMENT_ANNOTATION_MAX_GEOMETRY_POINTS,
    )
    line_points: DocumentAnnotationLinePoints | None = None
    line_endings: DocumentAnnotationLineEndings | None = None
    rectangle_differences: DocumentAnnotationRectDifferences | None = None
    callout_line: list[DocumentAnnotationPosition] | None = Field(
        default=None,
        max_length=3,
    )
    default_style: str | None = Field(
        default=None,
        max_length=DOCUMENT_ANNOTATION_MAX_TEXT_LENGTH,
    )
    rich_content: str | None = Field(
        default=None,
        max_length=DOCUMENT_ANNOTATION_MAX_TEXT_LENGTH,
    )

    @field_validator("type", mode="before")
    @classmethod
    def require_strict_integer_type(cls, value: object) -> object:
        if type(value) is not int:
            raise ValueError("annotation type must be an integer")
        return value

    @field_validator("created", "modified")
    @classmethod
    def require_timezone_aware_iso_timestamp(cls, value: str | None) -> str | None:
        if value is None:
            return None
        normalized = f"{value[:-1]}+00:00" if value.endswith("Z") else value
        try:
            parsed = datetime.fromisoformat(normalized)
            if parsed.tzinfo is None or parsed.utcoffset() is None:
                raise ValueError("annotation timestamps must include a timezone")
            return (
                parsed.astimezone(UTC)
                .isoformat(timespec="milliseconds")
                .replace("+00:00", "Z")
            )
        except (OverflowError, ValueError) as exc:
            raise ValueError(
                "annotation timestamps must be timezone-aware ISO date-times "
                "within the supported UTC range"
            ) from exc

    @model_validator(mode="after")
    def enforce_numeric_and_geometry_limits(self) -> "DocumentAnnotationObject":
        scalar_numbers = (
            self.rotation,
            self.opacity,
            self.stroke_width,
            self.font_size,
            self.cloudy_border_intensity,
        )
        if any(
            value is not None and not math.isfinite(value) for value in scalar_numbers
        ):
            raise ValueError("annotation numeric properties must be finite")
        if self.stroke_dash_array is not None and any(
            not math.isfinite(value) for value in self.stroke_dash_array
        ):
            raise ValueError("annotation dash values must be finite")
        point_count = len(self.vertices or ()) + len(self.callout_line or ())
        point_count += sum(len(stroke.points) for stroke in self.ink_list or ())
        point_count += 4 * len(self.segment_rects or ())
        if point_count > DOCUMENT_ANNOTATION_MAX_GEOMETRY_POINTS:
            raise ValueError("annotation geometry exceeds the maximum point count")
        return self


class DocumentAnnotationSnapshot(_StrictAnnotationModel):
    """Complete bounded materialized overlay for one immutable source PDF."""

    version: Literal[1]
    annotations: list[DocumentAnnotationObject] = Field(
        max_length=DOCUMENT_ANNOTATION_MAX_COUNT,
    )
    deleted_annotation_ids: list[str] = Field(
        max_length=DOCUMENT_ANNOTATION_MAX_COUNT,
    )

    @field_validator("version", mode="before")
    @classmethod
    def require_strict_integer_version(cls, value: object) -> object:
        if type(value) is not int:
            raise ValueError("annotation snapshot version must be an integer")
        return value

    @model_validator(mode="after")
    def enforce_snapshot_invariants(self) -> "DocumentAnnotationSnapshot":
        if len(self.annotations) + len(self.deleted_annotation_ids) > (
            DOCUMENT_ANNOTATION_MAX_COUNT
        ):
            raise ValueError("annotation snapshot exceeds the maximum item count")
        annotation_ids = [annotation.id for annotation in self.annotations]
        if len(set(annotation_ids)) != len(annotation_ids):
            raise ValueError("annotation IDs must be unique")
        if any(
            not annotation_id or len(annotation_id) > DOCUMENT_ANNOTATION_MAX_ID_LENGTH
            for annotation_id in self.deleted_annotation_ids
        ):
            raise ValueError("deleted annotation IDs must be bounded non-empty strings")
        if len(set(self.deleted_annotation_ids)) != len(self.deleted_annotation_ids):
            raise ValueError("deleted annotation IDs must be unique")
        if set(annotation_ids).intersection(self.deleted_annotation_ids):
            raise ValueError("saved and deleted annotation IDs must be disjoint")
        serialized = json.dumps(
            self.model_dump(
                mode="json",
                exclude_none=True,
                exclude_defaults=True,
            ),
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
        if len(serialized) > DOCUMENT_ANNOTATION_MAX_SNAPSHOT_BYTES:
            raise ValueError("annotation snapshot exceeds the maximum size")
        return self


class DocumentAnnotationsRead(_StrictAnnotationModel):
    revision: int = Field(ge=0)
    snapshot: DocumentAnnotationSnapshot


class SaveDocumentAnnotationsRequest(_StrictAnnotationModel):
    expected_revision: int = Field(
        ge=0,
        le=DOCUMENT_ANNOTATION_MAX_EXPECTED_REVISION,
    )
    snapshot: DocumentAnnotationSnapshot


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
