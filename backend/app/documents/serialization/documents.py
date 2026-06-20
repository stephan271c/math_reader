from __future__ import annotations

from collections.abc import Iterable
from collections.abc import Mapping
from math import isfinite
from typing import Any
from uuid import UUID

from pydantic import ValidationError

from app.documents.exceptions import DocumentSelectionInvariantError
from app.documents.schemas import (
    DocumentChatAnchorRead,
    DocumentRead,
    SelectionOffsetRange,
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
        pages=_anchor_pages_from_persisted_json(anchor.pages_json, anchor=anchor),
        source_offsets=_anchor_source_offsets_from_persisted_json(
            anchor.source_offsets_json,
            anchor=anchor,
        ),
        sentence_indices=anchor.sentence_indices_json,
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
    if not isinstance(value, list):
        raise DocumentSelectionInvariantError(
            f"Malformed chat anchor pages_json for {_anchor_context(anchor)}: "
            f"pages_json must be a list; got {type(value).__name__}."
        )

    pages: list[SelectionPageRead] = []
    for page_index, raw_page in enumerate(value):
        pages.append(
            _anchor_page_from_persisted_json(
                raw_page,
                anchor=anchor,
                page_position=page_index,
            )
        )
    return pages


def _anchor_page_from_persisted_json(
    value: object,
    *,
    anchor,
    page_position: int,
) -> SelectionPageRead:
    field_path = f"pages_json[{page_position}]"
    if not isinstance(value, Mapping):
        raise DocumentSelectionInvariantError(
            f"Malformed chat anchor pages_json for {_anchor_context(anchor)}: "
            f"{field_path} must be a mapping; got {type(value).__name__}."
        )

    page_index = value.get("page_index")
    rects = value.get("rects")
    if (
        isinstance(page_index, bool)
        or not isinstance(page_index, int)
        or page_index < 0
    ):
        raise DocumentSelectionInvariantError(
            f"Malformed chat anchor pages_json for {_anchor_context(anchor)}: "
            f"{field_path}.page_index must be a strict non-negative integer."
        )
    if not isinstance(rects, list):
        raise DocumentSelectionInvariantError(
            f"Malformed chat anchor pages_json for {_anchor_context(anchor)}: "
            f"{field_path}.rects must be a list; got {type(rects).__name__}."
        )

    clean_rects: list[SelectionRectRead] = []
    for rect_index, raw_rect in enumerate(rects):
        clean_rects.append(
            _anchor_rect_from_persisted_json(
                raw_rect,
                anchor=anchor,
                field_path=f"{field_path}.rects[{rect_index}]",
            )
        )
    return SelectionPageRead(page_index=page_index, rects=clean_rects)


def _anchor_rect_from_persisted_json(
    value: object,
    *,
    anchor,
    field_path: str,
) -> SelectionRectRead:
    if not isinstance(value, Mapping):
        raise DocumentSelectionInvariantError(
            f"Malformed chat anchor pages_json for {_anchor_context(anchor)}: "
            f"{field_path} must be a mapping; got {type(value).__name__}."
        )

    coordinates: dict[str, float] = {}
    for key in ("x0", "y0", "x1", "y1"):
        coordinate = _persisted_anchor_coordinate(
            value.get(key),
            anchor=anchor,
            field_path=f"{field_path}.{key}",
        )
        coordinates[key] = coordinate

    x0 = coordinates["x0"]
    y0 = coordinates["y0"]
    x1 = coordinates["x1"]
    y1 = coordinates["y1"]
    if x1 <= x0 or y1 <= y0:
        raise DocumentSelectionInvariantError(
            f"Malformed chat anchor pages_json for {_anchor_context(anchor)}: "
            f"{field_path} must have positive non-reversed area."
        )
    return SelectionRectRead(x0=x0, y0=y0, x1=x1, y1=y1)


def _persisted_anchor_coordinate(
    value: Any,
    *,
    anchor,
    field_path: str,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise DocumentSelectionInvariantError(
            f"Malformed chat anchor pages_json for {_anchor_context(anchor)}: "
            f"{field_path} must be a finite numeric coordinate."
        )
    try:
        coordinate = float(value)
    except (OverflowError, ValueError):
        raise DocumentSelectionInvariantError(
            f"Malformed chat anchor pages_json for {_anchor_context(anchor)}: "
            f"{field_path} must be a finite numeric coordinate."
        ) from None
    if not isfinite(coordinate):
        raise DocumentSelectionInvariantError(
            f"Malformed chat anchor pages_json for {_anchor_context(anchor)}: "
            f"{field_path} must be finite."
        )
    return coordinate


def _anchor_source_offsets_from_persisted_json(
    value: object,
    *,
    anchor,
) -> SelectionOffsetRange | None:
    if value is None:
        return None
    try:
        offsets = SelectionOffsetRange.model_validate(value)
    except ValidationError as exc:
        raise DocumentSelectionInvariantError(
            f"Malformed chat anchor source_offsets_json for {_anchor_context(anchor)}."
        ) from exc
    if not offsets.has_known_span:
        return None
    return offsets
