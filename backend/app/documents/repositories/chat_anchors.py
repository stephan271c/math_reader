"""Persistence boundary for document-scoped chat anchors.

Anchor JSON stores API-validated selection pages, source offsets, and
zero-based sentence indices so reads can validate the persisted contract before
returning chat context.
"""

from __future__ import annotations

from base64 import urlsafe_b64decode, urlsafe_b64encode
from binascii import Error as Base64DecodeError
from collections.abc import Sequence
from dataclasses import dataclass
import json
from uuid import UUID

from sqlalchemy import Integer, and_, cast, exists, func, or_, select, true, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.chat.enums import ChatMessageRole
from app.chat.models import ChatMessage, ChatThread
from app.documents.enums import DocumentChatAnchorSource
from app.documents.exceptions import (
    DocumentChatAnchorCursorInvalidError,
    ThreadSelectionHighlightCursorInvalidError,
)
from app.documents.models import DocumentChatAnchor
from app.documents.schemas import CHAT_ANCHOR_OVERLAY_PREVIEW_MAX_CODE_POINTS


@dataclass(frozen=True, slots=True)
class ChatAnchorOverlayRow:
    """Scalar-only persistence projection consumed by the overlay serializer."""

    id: UUID
    thread_id: UUID
    preview: str | None
    pages_json: object


@dataclass(frozen=True, slots=True)
class ThreadSelectionHighlightRow:
    """One exact persisted rectangle plus its deterministic storage position."""

    anchor_id: UUID
    page_position: int
    rect_position: int
    page_index: int
    rect_json: object


@dataclass(frozen=True, slots=True)
class _ChatAnchorOverlayCursor:
    anchor_id: UUID
    document_id: UUID
    page_start: int
    page_end: int


@dataclass(frozen=True, slots=True)
class _ThreadSelectionHighlightCursor:
    anchor_id: UUID
    document_id: UUID
    page_end: int
    page_position: int
    page_start: int
    rect_position: int
    thread_id: UUID


class DocumentChatAnchorRepository:
    """Stores chat anchors; callers own validation and transaction commit."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def list_submitted_selection_anchors_for_message(
        self,
        *,
        thread_id: UUID,
        message_id: UUID,
    ) -> list[DocumentChatAnchor]:
        """Return a saved human message's server-owned anchors by index."""

        result = await self.session.scalars(
            select(DocumentChatAnchor)
            .where(
                DocumentChatAnchor.thread_id == thread_id,
                DocumentChatAnchor.message_id == message_id,
                DocumentChatAnchor.source
                == DocumentChatAnchorSource.submitted_selection,
            )
            .order_by(DocumentChatAnchor.selection_index.asc())
        )
        return list(result.all())

    async def reconcile_submitted_selection_anchors(
        self,
        *,
        message: ChatMessage,
        desired: Sequence[DocumentChatAnchor],
    ) -> None:
        """Make one message's submitted anchors match the desired indexed rows."""

        thread_id = message.thread_id
        message_id = message.id
        existing = await self.list_submitted_selection_anchors_for_message(
            thread_id=thread_id,
            message_id=message_id,
        )
        self.stage_reconciled_submitted_selection_anchors(
            desired=desired,
            existing=existing,
        )

    def stage_reconciled_submitted_selection_anchors(
        self,
        *,
        desired: Sequence[DocumentChatAnchor],
        existing: Sequence[DocumentChatAnchor],
    ) -> None:
        """Stage an already-read submitted-anchor reconciliation."""

        existing_by_index = {anchor.selection_index: anchor for anchor in existing}

        for desired_anchor in desired:
            anchor = existing_by_index.pop(desired_anchor.selection_index, None)
            if anchor is None:
                self.session.add(desired_anchor)
                continue
            anchor.document_id = desired_anchor.document_id
            anchor.selected_text = desired_anchor.selected_text
            anchor.pages_json = desired_anchor.pages_json
            anchor.source_offsets_json = desired_anchor.source_offsets_json
            anchor.sentence_indices_json = desired_anchor.sentence_indices_json

        for stale_anchor in existing_by_index.values():
            self.session.sync_session.delete(stale_anchor)

    async def create_submitted_selection_anchors(
        self,
        anchors: Sequence[DocumentChatAnchor],
    ) -> None:
        """Insert the known-empty anchor collection for a new human message."""

        self.session.add_all(anchors)

    async def get_thread_anchor(self, thread_id: UUID) -> DocumentChatAnchor | None:
        """Return the one explicit stable anchor for a thread, if present."""

        return await self.session.scalar(
            select(DocumentChatAnchor).where(
                DocumentChatAnchor.thread_id == thread_id,
                DocumentChatAnchor.source == DocumentChatAnchorSource.thread_anchor,
            )
        )

    def add_thread_anchor(self, anchor: DocumentChatAnchor) -> None:
        """Stage one caller-validated explicit stable thread anchor."""

        self.session.add(anchor)

    async def claim_thread_anchor_initialization(self, thread_id: UUID) -> bool:
        """Atomically reserve a thread's one lifetime stable-anchor capture."""

        claimed = await self.session.scalar(
            update(ChatThread)
            .where(
                ChatThread.id == thread_id,
                ChatThread.stable_anchor_initialized.is_(False),
            )
            .values(stable_anchor_initialized=True)
            .returning(ChatThread.id)
        )
        return claimed is not None

    async def list_chat_anchor_overlays(
        self,
        *,
        document_id: UUID,
        page_start: int,
        page_end: int,
        cursor: str | None,
        limit: int,
    ) -> tuple[list[ChatAnchorOverlayRow], str | None]:
        """Read one compact page containing anchors in the requested page range."""

        cursor_value = None
        if cursor is not None:
            decoded = _decode_overlay_cursor(cursor)
            if (
                decoded.document_id != document_id
                or decoded.page_start != page_start
                or decoded.page_end != page_end
            ):
                raise DocumentChatAnchorCursorInvalidError()
            cursor_value = decoded.anchor_id

        statement = select(
            DocumentChatAnchor.id,
            DocumentChatAnchor.thread_id,
            func.substr(
                DocumentChatAnchor.selected_text,
                1,
                CHAT_ANCHOR_OVERLAY_PREVIEW_MAX_CODE_POINTS,
            ).label("preview"),
            DocumentChatAnchor.pages_json,
        ).where(
            DocumentChatAnchor.document_id == document_id,
            DocumentChatAnchor.source == DocumentChatAnchorSource.thread_anchor,
            self._page_overlap_predicate(page_start=page_start, page_end=page_end),
        )
        if cursor_value is not None:
            statement = statement.where(DocumentChatAnchor.id > cursor_value)

        result = await self.session.execute(
            statement.order_by(DocumentChatAnchor.id.asc()).limit(limit + 1)
        )
        rows = [ChatAnchorOverlayRow(*row) for row in result.all()]
        has_more = len(rows) > limit
        page = rows[:limit]
        next_cursor = (
            _encode_overlay_cursor(
                page[-1].id,
                document_id=document_id,
                page_start=page_start,
                page_end=page_end,
            )
            if has_more and page
            else None
        )
        return page, next_cursor

    async def list_thread_selection_highlights(
        self,
        *,
        thread_id: UUID,
        document_id: UUID,
        page_start: int,
        page_end: int,
        cursor: str | None,
        limit: int,
    ) -> tuple[list[ThreadSelectionHighlightRow], str | None]:
        """Read one bounded page of exact linked submitted-selection rectangles."""

        cursor_value = None
        if cursor is not None:
            decoded = _decode_highlight_cursor(cursor)
            if (
                decoded.thread_id != thread_id
                or decoded.document_id != document_id
                or decoded.page_start != page_start
                or decoded.page_end != page_end
            ):
                raise ThreadSelectionHighlightCursorInvalidError()
            cursor_value = decoded

        page, rect, page_position, rect_position, page_index = (
            self._selection_rectangle_projection()
        )
        statement = (
            select(
                DocumentChatAnchor.id,
                page_position.label("page_position"),
                rect_position.label("rect_position"),
                page_index.label("page_index"),
                rect.c.value.label("rect_json"),
            )
            .select_from(DocumentChatAnchor)
            .join(
                ChatMessage,
                and_(
                    ChatMessage.id == DocumentChatAnchor.message_id,
                    ChatMessage.thread_id == DocumentChatAnchor.thread_id,
                ),
            )
            .join(page, true())
            .join(rect, true())
            .where(
                DocumentChatAnchor.thread_id == thread_id,
                DocumentChatAnchor.document_id == document_id,
                DocumentChatAnchor.source
                == DocumentChatAnchorSource.submitted_selection,
                DocumentChatAnchor.message_id.is_not(None),
                ChatMessage.role == ChatMessageRole.human,
                page_index.between(page_start, page_end),
            )
        )
        if cursor_value is not None:
            statement = statement.where(
                or_(
                    DocumentChatAnchor.id > cursor_value.anchor_id,
                    and_(
                        DocumentChatAnchor.id == cursor_value.anchor_id,
                        page_position > cursor_value.page_position,
                    ),
                    and_(
                        DocumentChatAnchor.id == cursor_value.anchor_id,
                        page_position == cursor_value.page_position,
                        rect_position > cursor_value.rect_position,
                    ),
                )
            )

        result = await self.session.execute(
            statement.order_by(
                DocumentChatAnchor.id.asc(),
                page_position.asc(),
                rect_position.asc(),
            ).limit(limit + 1)
        )
        rows = [ThreadSelectionHighlightRow(*row) for row in result.all()]
        has_more = len(rows) > limit
        bounded_page = rows[:limit]
        last = bounded_page[-1] if bounded_page else None
        next_cursor = (
            _encode_highlight_cursor(
                last,
                thread_id=thread_id,
                document_id=document_id,
                page_start=page_start,
                page_end=page_end,
            )
            if has_more and last is not None
            else None
        )
        return bounded_page, next_cursor

    def _selection_rectangle_projection(self):
        """Build page/rectangle JSON table projections for a supported dialect."""

        dialect_name = self.session.get_bind().dialect.name
        if dialect_name == "postgresql":
            page = (
                func.jsonb_array_elements(DocumentChatAnchor.pages_json)
                .table_valued("value", with_ordinality="position")
                .render_derived()
                .alias("selection_page")
            )
            rect = (
                func.jsonb_array_elements(page.c.value.op("->")("rects"))
                .table_valued("value", with_ordinality="position")
                .render_derived()
                .alias("selection_rect")
            )
            page_index = cast(page.c.value.op("->>")("page_index"), Integer)
        else:
            page = (
                func.json_each(DocumentChatAnchor.pages_json)
                .table_valued("key", "value")
                .alias("selection_page")
            )
            rect = (
                func.json_each(func.json_extract(page.c.value, "$.rects"))
                .table_valued("key", "value")
                .alias("selection_rect")
            )
            page_index = cast(func.json_extract(page.c.value, "$.page_index"), Integer)
        return (
            page,
            rect,
            cast(
                page.c.position if dialect_name == "postgresql" else page.c.key, Integer
            ),
            cast(
                rect.c.position if dialect_name == "postgresql" else rect.c.key, Integer
            ),
            page_index,
        )

    def _page_overlap_predicate(self, *, page_start: int, page_end: int):
        """Build the supported-dialect JSON array overlap predicate."""

        dialect_name = self.session.get_bind().dialect.name
        if dialect_name == "postgresql":
            page = (
                func.jsonb_array_elements(DocumentChatAnchor.pages_json)
                .table_valued("value")
                .render_derived()
                .alias("anchor_page")
            )
            page_index = cast(page.c.value.op("->>")("page_index"), Integer)
        else:
            page = (
                func.json_each(DocumentChatAnchor.pages_json)
                .table_valued("key", "value")
                .alias("anchor_page")
            )
            page_index = cast(func.json_extract(page.c.value, "$.page_index"), Integer)
        return exists(
            select(1).select_from(page).where(page_index.between(page_start, page_end))
        )


def _encode_overlay_cursor(
    anchor_id: UUID,
    *,
    document_id: UUID,
    page_start: int,
    page_end: int,
) -> str:
    payload = json.dumps(
        {
            "anchor_id": str(anchor_id),
            "document_id": str(document_id),
            "page_end": page_end,
            "page_start": page_start,
        },
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return urlsafe_b64encode(payload).decode("ascii").rstrip("=")


def _decode_overlay_cursor(value: str) -> _ChatAnchorOverlayCursor:
    if not value or len(value) > 512:
        raise DocumentChatAnchorCursorInvalidError()
    try:
        decoded = urlsafe_b64decode(value + "=" * (-len(value) % 4))
        payload = json.loads(decoded)
        if not isinstance(payload, dict) or set(payload) != {
            "anchor_id",
            "document_id",
            "page_end",
            "page_start",
        }:
            raise ValueError
        page_start = payload["page_start"]
        page_end = payload["page_end"]
        if (
            type(page_start) is not int
            or type(page_end) is not int
            or page_start < 0
            or page_end < page_start
        ):
            raise ValueError
        return _ChatAnchorOverlayCursor(
            anchor_id=UUID(payload["anchor_id"]),
            document_id=UUID(payload["document_id"]),
            page_start=page_start,
            page_end=page_end,
        )
    except (
        Base64DecodeError,
        UnicodeDecodeError,
        json.JSONDecodeError,
        TypeError,
        ValueError,
    ) as exc:
        raise DocumentChatAnchorCursorInvalidError() from exc


def _encode_highlight_cursor(
    row: ThreadSelectionHighlightRow,
    *,
    thread_id: UUID,
    document_id: UUID,
    page_start: int,
    page_end: int,
) -> str:
    payload = json.dumps(
        {
            "anchor_id": str(row.anchor_id),
            "document_id": str(document_id),
            "page_end": page_end,
            "page_position": row.page_position,
            "page_start": page_start,
            "rect_position": row.rect_position,
            "thread_id": str(thread_id),
        },
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return urlsafe_b64encode(payload).decode("ascii").rstrip("=")


def _decode_highlight_cursor(value: str) -> _ThreadSelectionHighlightCursor:
    if not value or len(value) > 512:
        raise ThreadSelectionHighlightCursorInvalidError()
    try:
        decoded = urlsafe_b64decode(value + "=" * (-len(value) % 4))
        payload = json.loads(decoded)
        if not isinstance(payload, dict) or set(payload) != {
            "anchor_id",
            "document_id",
            "page_end",
            "page_position",
            "page_start",
            "rect_position",
            "thread_id",
        }:
            raise ValueError
        integer_fields = (
            payload["page_start"],
            payload["page_end"],
            payload["page_position"],
            payload["rect_position"],
        )
        if any(type(item) is not int or item < 0 for item in integer_fields):
            raise ValueError
        if payload["page_end"] < payload["page_start"]:
            raise ValueError
        return _ThreadSelectionHighlightCursor(
            anchor_id=UUID(payload["anchor_id"]),
            document_id=UUID(payload["document_id"]),
            page_end=payload["page_end"],
            page_position=payload["page_position"],
            page_start=payload["page_start"],
            rect_position=payload["rect_position"],
            thread_id=UUID(payload["thread_id"]),
        )
    except (
        Base64DecodeError,
        UnicodeDecodeError,
        json.JSONDecodeError,
        TypeError,
        ValueError,
    ) as exc:
        raise ThreadSelectionHighlightCursorInvalidError() from exc
