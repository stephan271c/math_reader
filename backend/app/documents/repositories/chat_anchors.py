"""Persistence boundary for document-scoped chat anchors.

Anchor JSON stores API-validated selection pages, source offsets, and
zero-based sentence indices so reads can validate the persisted contract before
returning chat context.
"""

from __future__ import annotations

from typing import Any
from uuid import UUID

from sqlalchemy import case, delete, select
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
            selection_index=None,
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

    async def delete_submitted_selection_anchors_from_index(
        self,
        *,
        thread_id: UUID,
        message_id: UUID,
        first_stale_index: int,
    ) -> None:
        """Delete a submitted collection suffix without touching manual anchors."""

        await self.session.execute(
            delete(DocumentChatAnchor).where(
                DocumentChatAnchor.thread_id == thread_id,
                DocumentChatAnchor.message_id == message_id,
                DocumentChatAnchor.source
                == DocumentChatAnchorSource.submitted_selection,
                DocumentChatAnchor.selection_index >= first_stale_index,
            )
        )
        await self.session.flush()

    async def update_submitted_selection_anchor(
        self,
        anchor: DocumentChatAnchor,
        *,
        document_id: UUID,
        selected_text: str,
        pages_json: list[dict[str, Any]],
        source_offsets_json: dict[str, int | None] | None,
        sentence_indices_json: list[int] | None,
    ) -> DocumentChatAnchor:
        """Update one indexed submitted member without changing its identity."""

        if anchor.source != DocumentChatAnchorSource.submitted_selection:
            raise ValueError("Cannot synchronize a manual chat anchor.")
        anchor.document_id = document_id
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
        selection_index: int,
        selected_text: str,
        pages_json: list[dict[str, Any]],
        source_offsets_json: dict[str, int | None] | None,
        sentence_indices_json: list[int] | None,
    ) -> DocumentChatAnchor:
        """Create one submitted collection member at its server-owned index."""

        anchor = DocumentChatAnchor(
            document_id=document_id,
            thread_id=thread_id,
            message_id=message_id,
            selection_index=selection_index,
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
            .outerjoin(
                ChatMessage,
                ChatMessage.id == DocumentChatAnchor.message_id,
            )
            .where(DocumentChatAnchor.document_id == document_id)
            .order_by(
                case(
                    (
                        DocumentChatAnchor.message_id.is_not(None),
                        ChatMessage.created_at,
                    ),
                    else_=DocumentChatAnchor.created_at,
                ).asc(),
                DocumentChatAnchor.message_id.asc(),
                DocumentChatAnchor.selection_index.asc(),
                DocumentChatAnchor.created_at.asc(),
                DocumentChatAnchor.id.asc(),
            )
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
