"""Pydantic API schemas for document workflows and selection provenance."""

from __future__ import annotations

import base64
import binascii
import json
import math
from typing import Annotated, Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.documents.enums import DocumentStatus, RAGIndexingState
from app.documents.regions import MAX_CITATION_TARGET_REGIONS
from app.selection.contracts import SelectionOffsetRange
from app.selection.geometry import StrictSelectionRect

PROJECT_DOCUMENT_PAGE_DEFAULT = 50
PROJECT_DOCUMENT_PAGE_MAX = 100
CHAT_ANCHOR_OVERLAY_PAGE_RANGE_MAX = 9
CHAT_ANCHOR_OVERLAY_PAGE_INDEX_MAX = 9_223_372_036_854_775_807
CHAT_ANCHOR_OVERLAY_RESULT_MAX = 100
CHAT_ANCHOR_OVERLAY_PREVIEW_MAX_CODE_POINTS = 80
THREAD_SELECTION_HIGHLIGHT_RESULT_MAX = 100
DOCUMENT_ANNOTATION_MAX_COUNT = 1_000
DOCUMENT_ANNOTATION_MAX_GEOMETRY_POINTS = 4_096
DOCUMENT_ANNOTATION_MAX_TEXT_LENGTH = 16_384
DOCUMENT_ANNOTATION_MAX_APPEARANCE_BYTES = 8 * 1024 * 1024
DOCUMENT_ANNOTATION_MAX_SNAPSHOT_BYTES = 12 * 1024 * 1024
DOCUMENT_ANNOTATION_MAX_REQUEST_BYTES = DOCUMENT_ANNOTATION_MAX_SNAPSHOT_BYTES + 512
DOCUMENT_ANNOTATION_MAX_ID_LENGTH = 256
DOCUMENT_ANNOTATION_MAX_EXPECTED_REVISION = 2_147_483_646


class _StrictAnnotationModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


def _decode_annotation_appearance(data_base64: str) -> bytes:
    try:
        return base64.b64decode(data_base64, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("annotation appearance data must be valid base64") from exc


def _appearance_matches_mime_type(data: bytes, mime_type: str) -> bool:
    if mime_type == "image/png":
        return data.startswith(b"\x89PNG\r\n\x1a\n")
    if mime_type == "image/jpeg":
        return data.startswith(b"\xff\xd8\xff")
    if mime_type == "application/pdf":
        return data.startswith(b"%PDF-")
    return False


def _validate_annotation_json(value: object, *, field: str, depth: int = 0) -> None:
    if depth > 64:
        raise ValueError("annotation JSON nesting exceeds the supported depth")
    if value is None or isinstance(value, bool):
        return
    if isinstance(value, str):
        if len(value) > DOCUMENT_ANNOTATION_MAX_TEXT_LENGTH:
            raise ValueError(f"annotation text exceeds the maximum length at {field}")
        return
    if type(value) in {int, float}:
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f"annotation numeric value must be finite at {field}")
        return
    if isinstance(value, list):
        if len(value) > DOCUMENT_ANNOTATION_MAX_GEOMETRY_POINTS:
            raise ValueError(f"annotation array exceeds the maximum length at {field}")
        for index, item in enumerate(value):
            _validate_annotation_json(item, field=f"{field}[{index}]", depth=depth + 1)
        return
    if isinstance(value, dict):
        if len(value) > DOCUMENT_ANNOTATION_MAX_GEOMETRY_POINTS:
            raise ValueError(f"annotation object exceeds the maximum size at {field}")
        for key, item in value.items():
            if not isinstance(key, str) or not key or len(key) > 256:
                raise ValueError(f"annotation field name is invalid at {field}")
            _validate_annotation_json(item, field=f"{field}.{key}", depth=depth + 1)
        return
    raise ValueError(f"annotation value is not JSON-compatible at {field}")


def _finite_annotation_number(value: object, *, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"annotation {field} must be numeric")
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError(f"annotation {field} must be finite")
    return numeric


class DocumentAnnotationAppearance(_StrictAnnotationModel):
    """Bounded binary context needed to recreate one native stamp."""

    mime_type: Literal["application/pdf", "image/png", "image/jpeg"]
    data_base64: str = Field(min_length=1)

    @model_validator(mode="after")
    def validate_encoded_appearance(self) -> "DocumentAnnotationAppearance":
        data = _decode_annotation_appearance(self.data_base64)
        if not data:
            raise ValueError("annotation appearance data must not be empty")
        if len(data) > DOCUMENT_ANNOTATION_MAX_APPEARANCE_BYTES:
            raise ValueError("annotation appearance exceeds the maximum size")
        if not _appearance_matches_mime_type(data, self.mime_type):
            raise ValueError("annotation appearance bytes do not match their MIME type")
        return self


class DocumentAnnotationTransferItem(_StrictAnnotationModel):
    """JSON wire form of EmbedPDF's symmetric AnnotationTransferItem."""

    annotation: dict[str, Any]
    appearance: DocumentAnnotationAppearance | None = None

    @model_validator(mode="after")
    def validate_native_transfer_item(self) -> "DocumentAnnotationTransferItem":
        annotation_id = self.annotation.get("id")
        if (
            not isinstance(annotation_id, str)
            or not annotation_id
            or len(annotation_id) > DOCUMENT_ANNOTATION_MAX_ID_LENGTH
        ):
            raise ValueError("annotation id must be a bounded non-empty string")
        page_index = self.annotation.get("pageIndex")
        if type(page_index) is not int or page_index < 0:
            raise ValueError("annotation pageIndex must be a nonnegative integer")
        annotation_type = self.annotation.get("type")
        if type(annotation_type) is not int or not 0 <= annotation_type <= 28:
            raise ValueError("annotation type must be a supported integer subtype")
        rect = self.annotation.get("rect")
        if not isinstance(rect, dict):
            raise ValueError("annotation rect must be an object")
        origin = rect.get("origin")
        size = rect.get("size")
        if not isinstance(origin, dict) or not isinstance(size, dict):
            raise ValueError("annotation rect origin and size must be objects")
        _ = tuple(
            _finite_annotation_number(origin.get(key), field=f"rect.origin.{key}")
            for key in ("x", "y")
        )
        dimensions = tuple(
            _finite_annotation_number(size.get(key), field=f"rect.size.{key}")
            for key in ("width", "height")
        )
        if any(value < 0 for value in dimensions):
            raise ValueError("annotation rect dimensions must be nonnegative")
        _validate_annotation_json(self.annotation, field="annotation")
        if annotation_type == 13 and self.appearance is None:
            raise ValueError("stamp annotations require appearance data")
        if annotation_type != 13 and self.appearance is not None:
            raise ValueError("appearance data is only supported for stamp annotations")
        return self


class DocumentAnnotationSnapshot(_StrictAnnotationModel):
    """Complete bounded materialized overlay for one immutable source PDF."""

    version: Literal[1]
    annotations: list[DocumentAnnotationTransferItem] = Field(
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
        annotation_ids = [
            annotation.annotation["id"] for annotation in self.annotations
        ]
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
        appearance_bytes = sum(
            len(_decode_annotation_appearance(item.appearance.data_base64))
            for item in self.annotations
            if item.appearance is not None
        )
        if appearance_bytes > DOCUMENT_ANNOTATION_MAX_APPEARANCE_BYTES:
            raise ValueError("annotation appearances exceed the aggregate size limit")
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
    statement_extraction_active: bool = Field(
        default=False,
        exclude_if=lambda value: not value,
    )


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
    statement_extraction_active: bool = Field(
        default=False,
        exclude_if=lambda value: not value,
    )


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


class ChatAnchorOverlayTargetRead(BaseModel):
    """One page-local union rectangle used to position a chat overlay."""

    model_config = ConfigDict(extra="forbid")

    page_index: int = Field(strict=True, ge=0)
    rect: StrictSelectionRect


class ChatAnchorOverlayRead(BaseModel):
    """Compact public projection for one persisted chat selection anchor."""

    model_config = ConfigDict(extra="forbid")

    id: UUID
    thread_id: UUID
    preview: str = Field(max_length=CHAT_ANCHOR_OVERLAY_PREVIEW_MAX_CODE_POINTS)
    pages: list[ChatAnchorOverlayTargetRead] = Field(min_length=1, max_length=1)


class ChatAnchorOverlayPageRead(BaseModel):
    """One hard-bounded keyset page of visible chat-anchor overlays."""

    model_config = ConfigDict(extra="forbid")

    items: list[ChatAnchorOverlayRead] = Field(
        max_length=CHAT_ANCHOR_OVERLAY_RESULT_MAX
    )
    next_cursor: str | None = None


class ThreadSelectionHighlightRead(BaseModel):
    """One exact submitted-selection rectangle in PDF coordinates."""

    model_config = ConfigDict(extra="forbid")

    page_index: int = Field(strict=True, ge=0)
    rect: StrictSelectionRect


class ThreadSelectionHighlightPageRead(BaseModel):
    """One hard-bounded keyset page of selected-thread rectangles."""

    model_config = ConfigDict(extra="forbid")

    items: list[ThreadSelectionHighlightRead] = Field(
        max_length=THREAD_SELECTION_HIGHLIGHT_RESULT_MAX
    )
    next_cursor: str | None = None
