"""Compact API projections for persisted chat-anchor geometry."""

from __future__ import annotations

from collections.abc import Mapping
import json
from typing import Annotated
from uuid import UUID

from pydantic import BaseModel
from pydantic import BeforeValidator
from pydantic import ConfigDict
from pydantic import Field
from pydantic import TypeAdapter
from pydantic import ValidationError
from pydantic_core import ErrorDetails

from app.documents.exceptions import DocumentSelectionInvariantError
from app.documents.repositories.chat_anchors import (
    ChatAnchorOverlayRow,
    ThreadSelectionHighlightRow,
)
from app.documents.schemas import (
    CHAT_ANCHOR_OVERLAY_PREVIEW_MAX_CODE_POINTS,
    ChatAnchorOverlayRead,
    ChatAnchorOverlayTargetRead,
    ThreadSelectionHighlightRead,
)
from app.selection.geometry import StrictSelectionRect

_EMPTY_CHAT_ANCHOR_PREVIEW = "Open conversation"
_PERSISTED_RECTANGLE_FIELDS = frozenset({"x0", "y0", "x1", "y1"})


def _reject_unexpected_persisted_rectangle_fields(value: object) -> object:
    """Keep stored rectangle hydration strict without duplicating its semantics."""

    if isinstance(value, Mapping):
        unexpected = set(value) - _PERSISTED_RECTANGLE_FIELDS
        if unexpected:
            fields = ", ".join(sorted(str(field) for field in unexpected))
            raise ValueError(f"unexpected persisted rectangle fields: {fields}")
    return value


_PersistedStrictSelectionRect = Annotated[
    StrictSelectionRect,
    BeforeValidator(_reject_unexpected_persisted_rectangle_fields),
]
_PERSISTED_STRICT_SELECTION_RECT = TypeAdapter(_PersistedStrictSelectionRect)


class _PersistedChatAnchorPage(BaseModel):
    """Stored anchor geometry grouped by zero-based PDF page index."""

    model_config = ConfigDict(extra="forbid")

    page_index: int = Field(strict=True, ge=0)
    rects: list[_PersistedStrictSelectionRect] = Field(min_length=1)


_PERSISTED_CHAT_ANCHOR_PAGES = TypeAdapter(list[_PersistedChatAnchorPage])


def serialize_chat_anchor_overlay(
    anchor: ChatAnchorOverlayRow,
    *,
    document_id: UUID,
    page_start: int,
    page_end: int,
) -> ChatAnchorOverlayRead | None:
    """Validate and expose one frozen stable thread-anchor rectangle."""

    pages = _anchor_pages_from_persisted_json(
        anchor.pages_json,
        document_id=document_id,
        anchor_id=anchor.id,
    )
    if len(pages) != 1 or len(pages[0].rects) != 1:
        raise DocumentSelectionInvariantError(
            f"Malformed stable chat anchor geometry for document_id={document_id} "
            f"anchor_id={anchor.id}: pages_json must contain exactly one page "
            "and one rectangle."
        )
    page = pages[0]
    if not page_start <= page.page_index <= page_end:
        return None
    preview = (anchor.preview or _EMPTY_CHAT_ANCHOR_PREVIEW)[
        :CHAT_ANCHOR_OVERLAY_PREVIEW_MAX_CODE_POINTS
    ]
    return ChatAnchorOverlayRead(
        id=anchor.id,
        thread_id=anchor.thread_id,
        preview=preview,
        pages=[
            ChatAnchorOverlayTargetRead(
                page_index=page.page_index,
                rect=page.rects[0],
            )
        ],
    )


def serialize_thread_selection_highlight(
    row: ThreadSelectionHighlightRow,
    *,
    document_id: UUID,
) -> ThreadSelectionHighlightRead:
    """Validate one scalar JSON rectangle selected by the bounded query."""

    try:
        raw_rect = (
            json.loads(row.rect_json)
            if isinstance(row.rect_json, str)
            else row.rect_json
        )
        rect = _PERSISTED_STRICT_SELECTION_RECT.validate_python(raw_rect)
    except (json.JSONDecodeError, ValidationError) as exc:
        detail = (
            _validation_error_details(exc, root="rect")
            if isinstance(exc, ValidationError)
            else "rect: invalid JSON"
        )
        raise DocumentSelectionInvariantError(
            f"Malformed submitted selection rectangle for document_id={document_id} "
            f"anchor_id={row.anchor_id}: "
            f"{detail}."
        ) from exc
    return ThreadSelectionHighlightRead(
        page_index=row.page_index,
        rect=rect,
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
