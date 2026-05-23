from __future__ import annotations

from collections.abc import Sequence
from typing import Any
from uuid import UUID

from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.chat.models import ChatMessage, ChatThread
from app.chat.enums import ChatMessageRole
from app.chat.agent.generated_context import (
    GeneratedContextMessageDraft,
    generated_context_human_message_id,
    sort_chat_messages_with_context,
)


class ChatRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def create_thread(
        self,
        *,
        project_id: UUID,
        title: str | None,
    ) -> ChatThread:
        thread = ChatThread(
            project_id=project_id,
            title=title,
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

    async def get_thread_basic(self, thread_id: UUID) -> ChatThread | None:
        return await self.session.get(ChatThread, thread_id)

    async def update_thread(
        self,
        thread: ChatThread,
        *,
        title: str | None = None,
    ) -> ChatThread:
        if title is not None:
            thread.title = title
        await self.session.flush()
        await self.session.refresh(thread)
        return thread

    async def list_messages(self, thread_id: UUID) -> list[ChatMessage]:
        result = await self.session.scalars(
            select(ChatMessage)
            .where(ChatMessage.thread_id == thread_id)
            .order_by(ChatMessage.created_at.asc())
        )
        return sort_chat_messages_with_context(list(result.all()))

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
        metadata_json: dict[str, Any] | None = None,
        turn_id: UUID | None = None,
    ) -> ChatMessage:
        if message_id is not None:
            message = ChatMessage(
                id=message_id,
                thread_id=thread_id,
                role=role,
                content=content,
                metadata_json=metadata_json,
                turn_id=turn_id,
            )
        else:
            message = ChatMessage(
                thread_id=thread_id,
                role=role,
                content=content,
                metadata_json=metadata_json,
                turn_id=turn_id,
            )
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
        metadata_json: dict[str, Any] | None,
        turn_id: UUID | None = None,
    ) -> ChatMessage:
        message.content = content
        message.metadata_json = metadata_json
        if turn_id is not None:
            message.turn_id = turn_id
        await self._touch_thread(UUID(str(message.thread_id)))
        await self.session.flush()
        await self.session.refresh(message)
        return message

    async def assign_message_turn_id(
        self,
        message: ChatMessage,
        *,
        turn_id: UUID,
    ) -> ChatMessage:
        message.turn_id = turn_id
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

    async def replace_context_messages_for_human(
        self,
        *,
        thread_id: UUID,
        human_message_id: UUID,
        turn_id: UUID,
        context_messages: Sequence[GeneratedContextMessageDraft],
        existing_messages: Sequence[ChatMessage] | None = None,
    ) -> None:
        messages = (
            existing_messages
            if existing_messages is not None
            else await self.list_messages(thread_id)
        )
        previous_context_messages = [
            message
            for message in messages
            if generated_context_human_message_id(message) == str(human_message_id)
        ]
        if previous_context_messages:
            await self.delete_messages(previous_context_messages)
        for context_message in context_messages:
            await self.create_message(
                thread_id=thread_id,
                role=ChatMessageRole.context,
                content=context_message.content,
                metadata_json=context_message.metadata_json,
                turn_id=turn_id,
            )

    async def _touch_thread(self, thread_id: UUID) -> None:
        await self.session.execute(
            update(ChatThread)
            .where(ChatThread.id == thread_id)
            .values(updated_at=func.now())
        )
