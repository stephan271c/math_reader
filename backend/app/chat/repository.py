from __future__ import annotations

from collections.abc import Sequence
from uuid import UUID

from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.chat.models import ChatMessage, ChatThread
from app.chat.enums import ChatMessageRole


class ChatRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def create_thread(
        self,
        *,
        project_id: UUID,
        title: str | None,
        document_ids: Sequence[UUID],
    ) -> ChatThread:
        thread = ChatThread(
            project_id=project_id,
            title=title,
            document_ids_json=[str(document_id) for document_id in document_ids],
        )
        self.session.add(thread)
        await self.session.flush()
        await self.session.refresh(thread)
        return thread

    async def list_project_threads(self, project_id: UUID) -> list[ChatThread]:
        result = await self.session.scalars(
            select(ChatThread)
            .options(selectinload(ChatThread.messages))
            .where(ChatThread.project_id == project_id)
            .order_by(ChatThread.updated_at.desc())
        )
        return list(result.all())

    async def get_thread(self, thread_id: UUID) -> ChatThread | None:
        result = await self.session.scalar(
            select(ChatThread)
            .options(selectinload(ChatThread.messages))
            .where(ChatThread.id == thread_id)
        )
        return result

    async def update_thread(
        self,
        thread: ChatThread,
        *,
        title: str | None = None,
        document_ids: Sequence[UUID] | None = None,
    ) -> ChatThread:
        if title is not None:
            thread.title = title
        if document_ids is not None:
            thread.document_ids_json = [
                str(document_id) for document_id in document_ids
            ]
        await self.session.flush()
        await self.session.refresh(thread)
        return thread

    async def list_messages(self, thread_id: UUID) -> list[ChatMessage]:
        result = await self.session.scalars(
            select(ChatMessage)
            .where(ChatMessage.thread_id == thread_id)
            .order_by(ChatMessage.created_at.asc())
        )
        return list(result.all())

    async def get_message(
        self, thread_id: UUID, message_id: UUID
    ) -> ChatMessage | None:
        return await self.session.scalar(
            select(ChatMessage)
            .where(ChatMessage.thread_id == thread_id)
            .where(ChatMessage.id == message_id)
        )

    async def create_message(
        self,
        *,
        thread_id: UUID,
        role: ChatMessageRole,
        content: str,
        message_id: UUID | None = None,
        metadata_json: dict | None = None,
    ) -> ChatMessage:
        values = {
            "thread_id": thread_id,
            "role": role,
            "content": content,
            "metadata_json": metadata_json,
        }
        if message_id is not None:
            values["id"] = message_id
        message = ChatMessage(**values)
        self.session.add(message)
        await self.session.execute(
            update(ChatThread)
            .where(ChatThread.id == thread_id)
            .values(updated_at=func.now())
        )
        await self.session.flush()
        await self.session.refresh(message)
        return message

    async def update_message(
        self,
        message: ChatMessage,
        *,
        content: str,
        metadata_json: dict | None,
    ) -> ChatMessage:
        message.content = content
        message.metadata_json = metadata_json
        await self._touch_thread(UUID(str(message.thread_id)))
        await self.session.flush()
        await self.session.refresh(message)
        return message

    async def delete_messages(self, messages: Sequence[ChatMessage]) -> None:
        thread_ids = {UUID(str(message.thread_id)) for message in messages}
        for message in messages:
            await self.session.delete(message)
        for thread_id in thread_ids:
            await self._touch_thread(thread_id)
        await self.session.flush()

    async def _touch_thread(self, thread_id: UUID) -> None:
        await self.session.execute(
            update(ChatThread)
            .where(ChatThread.id == thread_id)
            .values(updated_at=func.now())
        )
