from __future__ import annotations

from uuid import UUID

from fastapi import HTTPException, status

from app.documents.repository import DocumentsRepository
from app.documents.route_helpers import (
    require_basic_document,
    require_chat_anchor_for_document,
)
from app.documents.schemas import DocumentChatAnchorCreate


class DocumentChatAnchorService:
    def __init__(self, repository: DocumentsRepository) -> None:
        self.repository = repository

    async def validate_scope(
        self,
        *,
        document_id: UUID,
        thread_id: UUID,
        message_id: UUID | None = None,
    ) -> None:
        await require_basic_document(self.repository, document_id)
        if await self.repository.get_thread(thread_id) is None:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Chat thread not found.",
            )
        if message_id is not None and (
            await self.repository.get_thread_message(
                thread_id=thread_id,
                message_id=message_id,
            )
            is None
        ):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Chat message does not belong to this thread.",
            )

    async def create_anchor(
        self,
        *,
        document_id: UUID,
        payload: DocumentChatAnchorCreate,
    ):
        await self.validate_scope(
            document_id=document_id,
            thread_id=payload.thread_id,
            message_id=payload.message_id,
        )
        return await self.repository.create_chat_anchor(
            document_id=document_id,
            thread_id=payload.thread_id,
            message_id=payload.message_id,
            selected_text=payload.selected_text,
            pages_json=[page.model_dump(mode="json") for page in payload.pages],
            source_offsets_json=payload.source_offsets,
            sentence_indices_json=payload.sentence_indices,
        )

    async def require_anchor_for_document(
        self,
        *,
        document_id: UUID,
        anchor_id: UUID,
    ):
        return await require_chat_anchor_for_document(
            self.repository,
            document_id=document_id,
            anchor_id=anchor_id,
        )

    async def delete_anchor(
        self,
        *,
        document_id: UUID,
        anchor_id: UUID,
    ) -> None:
        await self.require_anchor_for_document(
            document_id=document_id,
            anchor_id=anchor_id,
        )
        await self.repository.delete_chat_anchor(
            document_id=document_id,
            anchor_id=anchor_id,
        )
