from __future__ import annotations

from collections.abc import Iterable
from collections.abc import Mapping
from math import isfinite
from typing import Any
from uuid import UUID

from app.documents.schemas import (
    DocumentChatAnchorRead,
    DocumentRead,
    SelectionPageRead,
    SelectionRectRead,
)


def serialize_document(
    document,
    project_ids: list[UUID] | None = None,
) -> DocumentRead:
    if project_ids is None:
        project_ids = [link.project_id for link in document.project_links]
    return DocumentRead.model_validate(document).model_copy(
        update={"project_ids": project_ids}
    )


def serialize_documents(documents: Iterable) -> list[DocumentRead]:
    return [serialize_document(document) for document in documents]


def serialize_chat_anchor(anchor) -> DocumentChatAnchorRead:
    return DocumentChatAnchorRead(
        id=anchor.id,
        document_id=anchor.document_id,
        thread_id=anchor.thread_id,
        message_id=anchor.message_id,
        selected_text=anchor.selected_text,
        pages=_anchor_pages_from_persisted_json(anchor.pages_json),
        source_offsets=anchor.source_offsets_json,
        sentence_indices=anchor.sentence_indices_json,
        created_at=anchor.created_at,
        updated_at=anchor.updated_at,
    )


def _anchor_pages_from_persisted_json(value: object) -> list[SelectionPageRead]:
    if not isinstance(value, list):
        return []

    pages: list[SelectionPageRead] = []
    for raw_page in value:
        page = _anchor_page_from_persisted_json(raw_page)
        if page is not None:
            pages.append(page)
    return pages


def _anchor_page_from_persisted_json(value: object) -> SelectionPageRead | None:
    if not isinstance(value, Mapping):
        return None

    page_index = value.get("page_index")
    rects = value.get("rects")
    if (
        isinstance(page_index, bool)
        or not isinstance(page_index, int)
        or page_index < 0
        or not isinstance(rects, list)
    ):
        return None

    clean_rects: list[SelectionRectRead] = []
    for raw_rect in rects:
        rect = _anchor_rect_from_persisted_json(raw_rect)
        if rect is not None:
            clean_rects.append(rect)
    return SelectionPageRead(page_index=page_index, rects=clean_rects)


def _anchor_rect_from_persisted_json(value: object) -> SelectionRectRead | None:
    if not isinstance(value, Mapping):
        return None

    coordinates: dict[str, float] = {}
    for key in ("x0", "y0", "x1", "y1"):
        coordinate = _persisted_anchor_coordinate(value.get(key))
        if coordinate is None:
            return None
        coordinates[key] = coordinate

    x0, x1 = sorted((coordinates["x0"], coordinates["x1"]))
    y0, y1 = sorted((coordinates["y0"], coordinates["y1"]))
    if x1 <= x0 or y1 <= y0:
        return None
    return SelectionRectRead(x0=x0, y0=y0, x1=x1, y1=y1)


def _persisted_anchor_coordinate(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        coordinate = float(value)
    except (OverflowError, ValueError):
        return None
    if not isfinite(coordinate):
        return None
    return coordinate
