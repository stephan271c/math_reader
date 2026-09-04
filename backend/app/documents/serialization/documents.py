"""Mechanical API projections of canonical, application-written chat anchors."""

from __future__ import annotations

import json
from uuid import UUID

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


def _rectangle_from_storage(value: object) -> StrictSelectionRect:
    """Reconstruct the exact numeric fields admitted by ChatSelectionRect."""

    if not isinstance(value, dict) or set(value) != {"x0", "y0", "x1", "y1"}:
        raise ValueError("rectangle must contain exactly x0, y0, x1, y1")
    if any(type(coordinate) not in (int, float) for coordinate in value.values()):
        raise ValueError("rectangle coordinates must be numbers")
    return StrictSelectionRect.model_construct(
        x0=value["x0"], y0=value["y0"], x1=value["x1"], y1=value["y1"]
    )


def serialize_chat_anchor_overlay(
    anchor: ChatAnchorOverlayRow,
    *,
    document_id: UUID,
    page_start: int,
    page_end: int,
) -> ChatAnchorOverlayRead | None:
    """Expose the one page and rectangle frozen by the stable-anchor writer."""

    try:
        pages = (
            json.loads(anchor.pages_json)
            if isinstance(anchor.pages_json, str)
            else anchor.pages_json
        )
        if not isinstance(pages, list) or len(pages) != 1:
            raise ValueError(
                "pages_json must contain exactly one page and one rectangle"
            )
        page = pages[0]
        if not isinstance(page, dict) or set(page) != {"page_index", "rects"}:
            raise ValueError("page must contain exactly page_index and rects")
        page_index = page["page_index"]
        if type(page_index) is not int:
            raise ValueError("page_index must be an integer")
        rects = page["rects"]
        if not isinstance(rects, list) or len(rects) != 1:
            raise ValueError(
                "pages_json must contain exactly one page and one rectangle"
            )
        rect = _rectangle_from_storage(rects[0])
    except (TypeError, ValueError) as exc:
        raise DocumentSelectionInvariantError(
            f"Malformed stable chat anchor geometry for document_id={document_id} "
            f"anchor_id={anchor.id}: {exc}."
        ) from exc
    if not page_start <= page_index <= page_end:
        return None
    preview = (anchor.preview or _EMPTY_CHAT_ANCHOR_PREVIEW)[
        :CHAT_ANCHOR_OVERLAY_PREVIEW_MAX_CODE_POINTS
    ]
    return ChatAnchorOverlayRead.model_construct(
        id=anchor.id,
        thread_id=anchor.thread_id,
        preview=preview,
        pages=[
            ChatAnchorOverlayTargetRead.model_construct(
                page_index=page_index, rect=rect
            )
        ],
    )


def serialize_thread_selection_highlight(
    row: ThreadSelectionHighlightRow,
    *,
    document_id: UUID,
) -> ThreadSelectionHighlightRead:
    """Project the exact rectangle selected by the bounded SQL query."""

    try:
        raw_rect = (
            json.loads(row.rect_json)
            if isinstance(row.rect_json, str)
            else row.rect_json
        )
        rect = _rectangle_from_storage(raw_rect)
    except (TypeError, ValueError) as exc:
        raise DocumentSelectionInvariantError(
            f"Malformed submitted selection rectangle for document_id={document_id} "
            f"anchor_id={row.anchor_id}: {exc}."
        ) from exc
    return ThreadSelectionHighlightRead.model_construct(
        page_index=row.page_index,
        rect=rect,
    )
