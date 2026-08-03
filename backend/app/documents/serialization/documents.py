"""Compact API projections for persisted chat-anchor geometry."""

from __future__ import annotations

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
from app.documents.repositories.chat_anchors import ChatAnchorOverlayRow
from app.documents.schemas import (
    CHAT_ANCHOR_OVERLAY_PREVIEW_MAX_CODE_POINTS,
    ChatAnchorOverlayRead,
    ChatAnchorOverlayTargetRead,
)
from app.selection.geometry import StrictSelectionRect

_EMPTY_CHAT_ANCHOR_PREVIEW = "Open conversation"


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


class _PersistedChatAnchorPage(BaseModel):
    """Stored anchor geometry grouped by zero-based PDF page index."""

    model_config = ConfigDict(extra="forbid")

    page_index: int = Field(strict=True, ge=0)
    rects: list[_PersistedChatAnchorRect] = Field(min_length=1)


_PERSISTED_CHAT_ANCHOR_PAGES = TypeAdapter(list[_PersistedChatAnchorPage])


def serialize_chat_anchor_overlay(
    anchor: ChatAnchorOverlayRow,
    *,
    document_id: UUID,
    page_start: int,
    page_end: int,
) -> ChatAnchorOverlayRead | None:
    """Validate, range-filter, and union a scalar anchor projection."""

    pages = _anchor_pages_from_persisted_json(
        anchor.pages_json,
        document_id=document_id,
        anchor_id=anchor.id,
    )
    rects_by_page: dict[int, list[_PersistedChatAnchorRect]] = {}
    for page in pages:
        if page_start <= page.page_index <= page_end and page.rects:
            rects_by_page.setdefault(page.page_index, []).extend(page.rects)
    if not rects_by_page:
        return None

    targets = [
        ChatAnchorOverlayTargetRead(
            page_index=page_index,
            rect=_union_rectangles(rects),
        )
        for page_index, rects in sorted(rects_by_page.items())
    ]
    preview = (anchor.preview or _EMPTY_CHAT_ANCHOR_PREVIEW)[
        :CHAT_ANCHOR_OVERLAY_PREVIEW_MAX_CODE_POINTS
    ]
    return ChatAnchorOverlayRead(
        id=anchor.id,
        thread_id=anchor.thread_id,
        preview=preview,
        pages=targets,
    )


def _union_rectangles(
    rects: list[_PersistedChatAnchorRect],
) -> StrictSelectionRect:
    return StrictSelectionRect(
        x0=min(rect.x0 for rect in rects),
        y0=min(rect.y0 for rect in rects),
        x1=max(rect.x1 for rect in rects),
        y1=max(rect.y1 for rect in rects),
    )


def _anchor_pages_from_persisted_json(
    value: object,
    *,
    document_id: UUID,
    anchor_id: UUID,
) -> list[_PersistedChatAnchorPage]:
    """Validate stored page geometry before compacting the public projection."""

    try:
        return _PERSISTED_CHAT_ANCHOR_PAGES.validate_python(value)
    except ValidationError as exc:
        raise DocumentSelectionInvariantError(
            f"Malformed chat anchor pages_json for document_id={document_id} "
            f"anchor_id={anchor_id}: "
            f"{_validation_error_details(exc, root='pages_json')}."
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
