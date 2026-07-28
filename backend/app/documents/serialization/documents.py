"""Document API serializers for persisted rows and chat-anchor JSON.

Chat anchor geometry and offsets are stored as JSON, so this boundary validates
those payloads before exposing them as app-owned response models.
"""

from __future__ import annotations

from datetime import UTC, datetime
from math import isfinite
from typing import Self
from uuid import UUID

from pydantic import BaseModel
from pydantic import ConfigDict
from pydantic import Field
from pydantic import TypeAdapter
from pydantic import ValidationError
from pydantic import field_validator
from pydantic import model_validator
from pydantic_core import ErrorDetails

from app.documents.exceptions import DocumentSelectionInvariantError
from app.documents.enums import RAGIndexingState
from app.documents.schemas import (
    DocumentChatAnchorRead,
    DocumentRead,
    SelectionPageRead,
    SelectionRectRead,
)
from app.rag.ownership import RAGAuthorityInvariantError
from app.selection.contracts import SelectionOffsetRange
from app.selection.sentence_indices import validate_optional_sentence_index_list


class _PersistedChatAnchorRect(BaseModel):
    """Stored selection rectangle from a chat anchor's ``pages_json`` payload."""

    model_config = ConfigDict(extra="forbid")

    x0: float
    y0: float
    x1: float
    y1: float

    @field_validator("x0", "y0", "x1", "y1", mode="before")
    @classmethod
    def reject_coerced_coordinates(cls, value: object) -> object:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("persisted anchor coordinates must be numeric")
        return value

    @model_validator(mode="after")
    def validate_persisted_area(self) -> Self:
        if not all(isfinite(value) for value in (self.x0, self.y0, self.x1, self.y1)):
            raise ValueError("persisted anchor coordinates must be finite")
        if self.x1 <= self.x0 or self.y1 <= self.y0:
            raise ValueError(
                "persisted anchor rect must have positive non-reversed area"
            )
        return self

    def to_read_model(self) -> SelectionRectRead:
        return SelectionRectRead(x0=self.x0, y0=self.y0, x1=self.x1, y1=self.y1)


class _PersistedChatAnchorPage(BaseModel):
    """Stored anchor geometry grouped by zero-based PDF page index."""

    model_config = ConfigDict(extra="forbid")

    page_index: int = Field(strict=True, ge=0)
    rects: list[_PersistedChatAnchorRect]

    def to_read_model(self) -> SelectionPageRead:
        return SelectionPageRead(
            page_index=self.page_index,
            rects=[rect.to_read_model() for rect in self.rects],
        )


_PERSISTED_CHAT_ANCHOR_PAGES = TypeAdapter(list[_PersistedChatAnchorPage])


def serialize_document(
    document,
    project_ids: list[UUID] | None = None,
) -> DocumentRead:
    """Project a document ORM row into the API shape without changing provenance."""

    if project_ids is None:
        project_ids = [link.project_id for link in document.project_links]
    rag_state = document.rag_indexing_state
    lease = document.rag_indexing_lease_expires_at
    if rag_state in {RAGIndexingState.queued, RAGIndexingState.active}:
        if document.rag_indexing_run_token is None:
            raise RAGAuthorityInvariantError(
                f"Document {document.id} canonical {rag_state} RAG state is missing "
                "rag_indexing_run_token."
            )
        if lease is None:
            raise RAGAuthorityInvariantError(
                f"Document {document.id} canonical {rag_state} RAG state is missing "
                "rag_indexing_lease_expires_at."
            )
        lease_utc = (
            lease.replace(tzinfo=UTC) if lease.tzinfo is None else lease.astimezone(UTC)
        )
        if lease_utc <= datetime.now(UTC):
            rag_state = RAGIndexingState.interrupted
    return DocumentRead.model_validate(document).model_copy(
        update={"project_ids": project_ids, "rag_indexing_state": rag_state}
    )


def serialize_chat_anchor(anchor) -> DocumentChatAnchorRead:
    """Expose a persisted chat anchor without recomputing its selection result.

    Identity, thread linkage, and timestamps come from the row; geometry,
    offsets, and sentence indices are validated from the stored JSON payloads.
    """

    return DocumentChatAnchorRead(
        id=anchor.id,
        document_id=anchor.document_id,
        thread_id=anchor.thread_id,
        message_id=anchor.message_id,
        selection_index=anchor.selection_index,
        selected_text=anchor.selected_text,
        pages=_anchor_pages_from_persisted_json(anchor.pages_json, anchor=anchor),
        source_offsets=_anchor_source_offsets_from_persisted_json(
            anchor.source_offsets_json,
            anchor=anchor,
        ),
        sentence_indices=_anchor_sentence_indices_from_persisted_json(
            anchor.sentence_indices_json,
            anchor=anchor,
        ),
        created_at=anchor.created_at,
        updated_at=anchor.updated_at,
    )


def _anchor_context(anchor) -> str:
    return f"document_id={anchor.document_id} anchor_id={anchor.id}"


def _anchor_pages_from_persisted_json(
    value: object,
    *,
    anchor,
) -> list[SelectionPageRead]:
    """Validate stored page geometry before returning response models."""

    try:
        pages = _PERSISTED_CHAT_ANCHOR_PAGES.validate_python(value)
    except ValidationError as exc:
        raise DocumentSelectionInvariantError(
            f"Malformed chat anchor pages_json for {_anchor_context(anchor)}: "
            f"{_validation_error_details(exc, root='pages_json')}."
        ) from exc
    return [page.to_read_model() for page in pages]


def _anchor_source_offsets_from_persisted_json(
    value: object,
    *,
    anchor,
) -> SelectionOffsetRange | None:
    """Validate the persisted half-open source span, if one was resolved."""

    if value is None:
        return None
    try:
        offsets = SelectionOffsetRange.model_validate(value)
    except ValidationError as exc:
        raise DocumentSelectionInvariantError(
            f"Malformed chat anchor source_offsets_json for {_anchor_context(anchor)}: "
            f"{_validation_error_details(exc, root='source_offsets_json')}."
        ) from exc
    if not offsets.has_known_span:
        return None
    return offsets


def _anchor_sentence_indices_from_persisted_json(
    value: object,
    *,
    anchor,
) -> list[int] | None:
    try:
        return validate_optional_sentence_index_list(value)
    except ValidationError as exc:
        raise DocumentSelectionInvariantError(
            f"Malformed chat anchor sentence_indices_json for {_anchor_context(anchor)}: "
            f"{_validation_error_details(exc, root='sentence_indices_json')}."
        ) from exc


def _validation_error_details(exc: ValidationError, *, root: str) -> str:
    details = [
        (
            f"{_format_validation_path(error.get('loc', ()), root=root)}: "
            f"{_validation_error_reason(error)}"
        )
        for error in exc.errors()
    ]
    unique_details = list(dict.fromkeys(details))
    if not unique_details:
        return root
    return ", ".join(unique_details)


def _validation_error_reason(error: ErrorDetails) -> str:
    ctx = error.get("ctx")
    if isinstance(ctx, dict):
        custom_error = ctx.get("error")
        if custom_error is not None:
            return str(custom_error)
    message = error.get("msg")
    if isinstance(message, str) and message:
        return message
    error_type = error.get("type")
    if isinstance(error_type, str) and error_type:
        return error_type
    return "validation failed"


def _format_validation_path(location: tuple[object, ...], *, root: str) -> str:
    path = root
    for part in location:
        if isinstance(part, int):
            path += f"[{part}]"
        else:
            path += f".{part}"
    return path
