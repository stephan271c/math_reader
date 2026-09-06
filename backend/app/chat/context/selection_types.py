"""Compact immutable chat-selection domain and exact current SQL codec."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Final, NoReturn, cast
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from app.selection.geometry import StrictSelectionRect
from app.chat.context.chat_annotation_types import MAX_ATTACHMENT_COMMENT_CHARS

if TYPE_CHECKING:
    from app.chat.schemas import ActiveSelectionRequest


MAX_SELECTION_COUNT: Final = 32
MAX_SELECTION_TEXT_CHARS: Final = 50_000
MAX_SELECTION_PAGES_BODY_CHARS: Final = 500

type CompactChatSelectionMetadata = dict[str, object]
type JsonPath = tuple[str | int, ...]


class ChatSelectionDecodeError(ValueError):
    """Raised when canonical stored selection metadata cannot be hydrated."""

    def __init__(self, message: str, *, path: JsonPath = ()) -> None:
        super().__init__(message)
        self.path = path


class ChatSelectionRect(StrictSelectionRect):
    model_config = ConfigDict(frozen=True, extra="forbid")


class ChatSelectionPage(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    page_index: int = Field(strict=True, ge=0)
    rects: tuple[ChatSelectionRect, ...] = Field(min_length=1)


class ChatSelection(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    document_id: UUID
    document_title: str | None = None
    pages: tuple[ChatSelectionPage, ...] = Field(min_length=1)
    text: str
    selected_text: str | None = None
    comment: str | None = Field(default=None, max_length=MAX_ATTACHMENT_COMMENT_CHARS)

    @classmethod
    def from_admitted_request(
        cls,
        request: ActiveSelectionRequest,
        *,
        document_title: str,
    ) -> ChatSelection:
        return cls.model_construct(
            document_id=request.document_id,
            document_title=document_title,
            pages=tuple(request.pages),
            text=request.text,
            selected_text=request.selected_text or request.text,
            comment=request.comment,
        )


def _decode_error(message: str, *, path: JsonPath) -> NoReturn:
    raise ChatSelectionDecodeError(message, path=path)


def _exact_object(
    value: object,
    *,
    keys: set[str],
    path: JsonPath,
) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        _decode_error("Stored compact selection must be an object.", path=path)
    if not all(isinstance(key, str) for key in value):
        _decode_error("Stored compact selection keys must be strings.", path=path)
    if set(value) != keys:
        _decode_error("Stored compact selection has noncanonical fields.", path=path)
    return cast(Mapping[str, object], value)


def _strict_number(value: object, *, path: JsonPath) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        _decode_error("Stored selection coordinate must be numeric.", path=path)
    result = float(cast(int | float, value))
    if not -float("inf") < result < float("inf"):
        _decode_error("Stored selection coordinate must be finite.", path=path)
    return result


def _rect_from_storage(value: object, *, path: JsonPath) -> ChatSelectionRect:
    stored = _exact_object(value, keys={"x0", "y0", "x1", "y1"}, path=path)
    x0 = _strict_number(stored["x0"], path=(*path, "x0"))
    y0 = _strict_number(stored["y0"], path=(*path, "y0"))
    x1 = _strict_number(stored["x1"], path=(*path, "x1"))
    y1 = _strict_number(stored["y1"], path=(*path, "y1"))
    if x1 <= x0 or y1 <= y0:
        _decode_error("Stored selection rectangle must have positive area.", path=path)
    return ChatSelectionRect.model_construct(x0=x0, y0=y0, x1=x1, y1=y1)


def _page_from_storage(value: object, *, path: JsonPath) -> ChatSelectionPage:
    stored = _exact_object(value, keys={"page_index", "rects"}, path=path)
    page_index = stored["page_index"]
    if (
        isinstance(page_index, bool)
        or not isinstance(page_index, int)
        or page_index < 0
    ):
        _decode_error(
            "Stored selection page index must be nonnegative.",
            path=(*path, "page_index"),
        )
    raw_rects = stored["rects"]
    if not isinstance(raw_rects, list) or not raw_rects:
        _decode_error(
            "Stored selection page rectangles must be a non-empty array.",
            path=(*path, "rects"),
        )
    return ChatSelectionPage.model_construct(
        page_index=page_index,
        rects=tuple(
            _rect_from_storage(rect, path=(*path, "rects", index))
            for index, rect in enumerate(raw_rects)
        ),
    )


def compact_chat_selection_from_storage(
    value: object,
    *,
    path: JsonPath = (),
) -> ChatSelection:
    # Existing rows predate comments and retain the old exact four-field shape.
    # New rows extend it explicitly; partial/unknown extensions are corruption.
    extended = isinstance(value, Mapping) and "comment" in value
    stored = _exact_object(
        value,
        keys={"document_id", "document_title", "selected_text", "pages"}
        | ({"resolved_text", "comment"} if extended else set()),
        path=path,
    )
    raw_document_id = stored["document_id"]
    if not isinstance(raw_document_id, str):
        _decode_error(
            "Stored selection document ID must be a UUID string.",
            path=(*path, "document_id"),
        )
    try:
        document_id = UUID(raw_document_id)
    except ValueError as exc:
        raise ChatSelectionDecodeError(
            "Stored selection document ID must be a UUID string.",
            path=(*path, "document_id"),
        ) from exc
    document_title = stored["document_title"]
    if document_title is not None and not isinstance(document_title, str):
        _decode_error(
            "Stored selection title must be text or null.",
            path=(*path, "document_title"),
        )
    selected_text = stored["selected_text"]
    if not isinstance(selected_text, str):
        _decode_error(
            "Stored selection text must be text.",
            path=(*path, "selected_text"),
        )
    resolved_text = stored["resolved_text"] if extended else selected_text
    comment = stored["comment"] if extended else None
    if not isinstance(resolved_text, str) or (
        comment is not None and not isinstance(comment, str)
    ):
        _decode_error("Stored selection resolved text/comment must be text.", path=path)
    raw_pages = stored["pages"]
    if not isinstance(raw_pages, list) or not raw_pages:
        _decode_error(
            "Stored selection pages must be a non-empty array.",
            path=(*path, "pages"),
        )
    return ChatSelection.model_construct(
        document_id=document_id,
        document_title=document_title,
        pages=tuple(
            _page_from_storage(page, path=(*path, "pages", index))
            for index, page in enumerate(raw_pages)
        ),
        text=resolved_text,
        selected_text=selected_text if extended else None,
        comment=comment,
    )


def compact_chat_selections_from_storage(
    value: object,
    *,
    require_non_empty: bool = False,
) -> list[ChatSelection]:
    if not isinstance(value, list) or (require_non_empty and not value):
        raise ChatSelectionDecodeError(
            "Stored compact chat selections must be a"
            f"{' non-empty' if require_non_empty else ''} JSON array."
        )
    return [
        compact_chat_selection_from_storage(item, path=("selections", index))
        for index, item in enumerate(value)
    ]


def compact_chat_selection_to_storage(
    selection: ChatSelection,
) -> CompactChatSelectionMetadata:
    stored: CompactChatSelectionMetadata = {
        "document_id": str(selection.document_id),
        "document_title": selection.document_title,
        "selected_text": selection.selected_text or selection.text,
        "pages": [
            {
                "page_index": page.page_index,
                "rects": [
                    {"x0": rect.x0, "y0": rect.y0, "x1": rect.x1, "y1": rect.y1}
                    for rect in page.rects
                ],
            }
            for page in selection.pages
        ],
    }
    if selection.comment is not None or (
        selection.selected_text is not None
        and selection.selected_text != selection.text
    ):
        stored["resolved_text"] = selection.text
        stored["comment"] = selection.comment
    return stored


def compact_chat_selections_to_storage(
    selections: Sequence[ChatSelection],
) -> list[CompactChatSelectionMetadata]:
    return [compact_chat_selection_to_storage(selection) for selection in selections]


def validate_selection_collection_limits(selection_texts: Sequence[str]) -> None:
    if len(selection_texts) > MAX_SELECTION_COUNT:
        raise ValueError(f"selections must contain at most {MAX_SELECTION_COUNT} items")
    if any(len(text) > MAX_SELECTION_TEXT_CHARS for text in selection_texts):
        raise ValueError(
            "each selection text must contain at most "
            f"{MAX_SELECTION_TEXT_CHARS} characters"
        )


__all__ = [
    "ChatSelection",
    "ChatSelectionDecodeError",
    "ChatSelectionPage",
    "ChatSelectionRect",
    "compact_chat_selection_from_storage",
    "compact_chat_selection_to_storage",
    "compact_chat_selections_from_storage",
    "compact_chat_selections_to_storage",
    "validate_selection_collection_limits",
]
