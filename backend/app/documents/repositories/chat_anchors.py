"""Persistence boundary for document-scoped chat anchors.

Anchor JSON stores API-validated selection pages, source offsets, and
zero-based sentence indices so reads can validate the persisted contract before
returning chat context.
"""

from __future__ import annotations

from typing import Any
from uuid import UUID

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.chat.models import ChatMessage, ChatThread
from app.documents.enums import DocumentChatAnchorSource
from app.documents.models import DocumentChatAnchor


class DocumentChatAnchorRepository:
    """Stores chat anchors; callers own validation and transaction commit."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def get_thread(self, thread_id: UUID) -> ChatThread | None:
        return await self.session.get(ChatThread, thread_id)

    async def get_thread_message(
        self, *, thread_id: UUID, message_id: UUID
    ) -> ChatMessage | None:
        return await self.session.scalar(
            select(ChatMessage).where(
                ChatMessage.id == message_id,
                ChatMessage.thread_id == thread_id,
            )
        )

    async def create_chat_anchor(
        self,
        *,
        document_id: UUID,
        thread_id: UUID,
        message_id: UUID | None,
        selected_text: str | None,
        pages_json: list[dict[str, Any]],
        source_offsets_json: dict[str, int | None] | None,
        sentence_indices_json: list[int] | None,
    ) -> DocumentChatAnchor:
        """Persist validated anchor JSON without normalizing its shape again."""

        anchor = DocumentChatAnchor(
            document_id=document_id,
            thread_id=thread_id,
            message_id=message_id,
            source=DocumentChatAnchorSource.manual,
            selected_text=selected_text,
            pages_json=pages_json,
            source_offsets_json=source_offsets_json,
            sentence_indices_json=sentence_indices_json,
        )
        self.session.add(anchor)
        await self.session.flush()
        await self.session.refresh(anchor)
        return anchor

    async def get_submitted_selection_anchor_for_message(
        self,
        *,
        document_id: UUID,
        thread_id: UUID,
        message_id: UUID,
    ) -> DocumentChatAnchor | None:
        """Return the server-owned anchor for one saved human message."""

        return await self.session.scalar(
            select(DocumentChatAnchor)
            .where(
                DocumentChatAnchor.document_id == document_id,
                DocumentChatAnchor.thread_id == thread_id,
                DocumentChatAnchor.message_id == message_id,
                DocumentChatAnchor.source
                == DocumentChatAnchorSource.submitted_selection,
            )
            .limit(1)
        )

    async def delete_submitted_selection_anchors_for_message(
        self,
        *,
        thread_id: UUID,
        message_id: UUID,
        keep_anchor_id: UUID | None = None,
    ) -> None:
        """Delete only server-owned anchors for a replaced human message."""

        statement = delete(DocumentChatAnchor).where(
            DocumentChatAnchor.thread_id == thread_id,
            DocumentChatAnchor.message_id == message_id,
            DocumentChatAnchor.source == DocumentChatAnchorSource.submitted_selection,
        )
        if keep_anchor_id is not None:
            statement = statement.where(DocumentChatAnchor.id != keep_anchor_id)
        await self.session.execute(statement)
        await self.session.flush()

    async def update_submitted_selection_anchor(
        self,
        anchor: DocumentChatAnchor,
        *,
        selected_text: str,
        pages_json: list[dict[str, Any]],
        source_offsets_json: dict[str, int | None] | None,
        sentence_indices_json: list[int] | None,
    ) -> DocumentChatAnchor:
        """Update one same-document submitted anchor without changing its identity."""

        if anchor.source != DocumentChatAnchorSource.submitted_selection:
            raise ValueError("Cannot synchronize a manual chat anchor.")
        anchor.selected_text = selected_text
        anchor.pages_json = pages_json
        anchor.source_offsets_json = source_offsets_json
        anchor.sentence_indices_json = sentence_indices_json
        await self.session.flush()
        await self.session.refresh(anchor)
        return anchor

    async def create_submitted_selection_anchor(
        self,
        *,
        document_id: UUID,
        thread_id: UUID,
        message_id: UUID,
        selected_text: str,
        pages_json: list[dict[str, Any]],
        source_offsets_json: dict[str, int | None] | None,
        sentence_indices_json: list[int] | None,
    ) -> DocumentChatAnchor:
        """Create once for a message, relying on the local thread lock for writes."""

        existing = await self.get_submitted_selection_anchor_for_message(
            document_id=document_id,
            thread_id=thread_id,
            message_id=message_id,
        )
        if existing is not None:
            return existing

        anchor = DocumentChatAnchor(
            document_id=document_id,
            thread_id=thread_id,
            message_id=message_id,
            source=DocumentChatAnchorSource.submitted_selection,
            selected_text=selected_text,
            pages_json=pages_json,
            source_offsets_json=source_offsets_json,
            sentence_indices_json=sentence_indices_json,
        )
        self.session.add(anchor)
        await self.session.flush()
        await self.session.refresh(anchor)
        return anchor

    async def list_chat_anchors(self, *, document_id: UUID) -> list[DocumentChatAnchor]:
        result = await self.session.scalars(
            select(DocumentChatAnchor)
            .where(DocumentChatAnchor.document_id == document_id)
            .order_by(DocumentChatAnchor.created_at.asc())
        )
        return list(result.all())

    async def get_chat_anchor(self, anchor_id: UUID) -> DocumentChatAnchor | None:
        return await self.session.get(DocumentChatAnchor, anchor_id)

    async def delete_chat_anchor(self, *, document_id: UUID, anchor_id: UUID) -> None:
        await self.session.execute(
            delete(DocumentChatAnchor).where(
                DocumentChatAnchor.id == anchor_id,
                DocumentChatAnchor.document_id == document_id,
            )
        )
        await self.session.flush()
