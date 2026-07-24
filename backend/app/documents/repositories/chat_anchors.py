"""Persistence boundary for document-scoped chat anchors.

Anchor JSON stores API-validated selection pages, source offsets, and
zero-based sentence indices so reads can validate the persisted contract before
returning chat context.
"""

from __future__ import annotations

from collections.abc import Sequence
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
