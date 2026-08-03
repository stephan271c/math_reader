from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter, Depends, Query
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.dependencies import get_session
from app.chat.exceptions import ThreadNotFoundError
from app.chat.repository import ChatRepository
from app.documents.exceptions import (
    DocumentChatAnchorPageRangeInvalidError,
    DocumentNotFoundError,
)
from app.documents.repositories.chat_anchors import DocumentChatAnchorRepository
from app.documents.repositories.documents import DocumentsRepository
from app.documents.routes.helpers import require_basic_document
from app.documents.schemas import (
    CHAT_ANCHOR_OVERLAY_PAGE_INDEX_MAX,
    CHAT_ANCHOR_OVERLAY_PAGE_RANGE_MAX,
    CHAT_ANCHOR_OVERLAY_RESULT_MAX,
    THREAD_SELECTION_HIGHLIGHT_RESULT_MAX,
    ChatAnchorOverlayPageRead,
    ThreadSelectionHighlightPageRead,
)
from app.documents.serialization.documents import (
    serialize_chat_anchor_overlay,
    serialize_thread_selection_highlight,
)
from app.projects.repository import ProjectsRepository

router = APIRouter()


@router.get(
    "/documents/{document_id}/chat-anchors",
    response_model=ChatAnchorOverlayPageRead,
    operation_id="listDocumentChatAnchors",
)
async def list_document_chat_anchors(
    document_id: UUID,
    page_start: int = Query(ge=0, le=CHAT_ANCHOR_OVERLAY_PAGE_INDEX_MAX),
    page_end: int = Query(ge=0, le=CHAT_ANCHOR_OVERLAY_PAGE_INDEX_MAX),
    cursor: str | None = Query(default=None, min_length=1, max_length=512),
    session: AsyncSession = Depends(get_session),
) -> ChatAnchorOverlayPageRead:
    if (
        page_end < page_start
        or page_end - page_start + 1 > CHAT_ANCHOR_OVERLAY_PAGE_RANGE_MAX
    ):
        raise DocumentChatAnchorPageRangeInvalidError()
    documents = DocumentsRepository(session)
    chat_anchors = DocumentChatAnchorRepository(session)
    await require_basic_document(documents, document_id)
    anchors, next_cursor = await chat_anchors.list_chat_anchor_overlays(
        document_id=document_id,
        page_start=page_start,
        page_end=page_end,
        cursor=cursor,
        limit=CHAT_ANCHOR_OVERLAY_RESULT_MAX,
    )
    items = [
        overlay
        for anchor in anchors
        if (
            overlay := serialize_chat_anchor_overlay(
                anchor,
                document_id=document_id,
                page_start=page_start,
                page_end=page_end,
            )
        )
        is not None
    ]
    return ChatAnchorOverlayPageRead(
        items=items,
        next_cursor=next_cursor,
    )


@router.get(
    "/documents/{document_id}/chat-threads/{thread_id}/selection-highlights",
    response_model=ThreadSelectionHighlightPageRead,
    operation_id="listDocumentChatThreadSelectionHighlights",
)
async def list_document_chat_thread_selection_highlights(
    document_id: UUID,
    thread_id: UUID,
    page_start: int = Query(ge=0, le=CHAT_ANCHOR_OVERLAY_PAGE_INDEX_MAX),
    page_end: int = Query(ge=0, le=CHAT_ANCHOR_OVERLAY_PAGE_INDEX_MAX),
    cursor: str | None = Query(default=None, min_length=1, max_length=512),
    session: AsyncSession = Depends(get_session),
) -> ThreadSelectionHighlightPageRead:
    """Return exact current submitted rectangles for one selected thread."""

    if (
        page_end < page_start
        or page_end - page_start + 1 > CHAT_ANCHOR_OVERLAY_PAGE_RANGE_MAX
    ):
        raise DocumentChatAnchorPageRangeInvalidError()
    document = await require_basic_document(
        DocumentsRepository(session),
        document_id,
    )
    thread = await ChatRepository(session).get_thread_basic(thread_id)
    if thread is None:
        raise ThreadNotFoundError()
    if not await ProjectsRepository(session).has_document(
        thread.project_id,
        document.id,
    ):
        # Keep project membership details private at the thread/document boundary.
        raise DocumentNotFoundError()

    rows, next_cursor = await DocumentChatAnchorRepository(
        session
    ).list_thread_selection_highlights(
        thread_id=thread_id,
        document_id=document_id,
        page_start=page_start,
        page_end=page_end,
        cursor=cursor,
        limit=THREAD_SELECTION_HIGHLIGHT_RESULT_MAX,
    )
    return ThreadSelectionHighlightPageRead(
        items=[
            serialize_thread_selection_highlight(row, document_id=document_id)
            for row in rows
        ],
        next_cursor=next_cursor,
    )
