"""Create a durable chat branch from a historical assistant response."""

from __future__ import annotations

import asyncio
from contextlib import suppress
from uuid import UUID

from fastapi import Request
from sqlalchemy.ext.asyncio import AsyncSession

from app.chat.agent.runtime import get_pdf_chat_checkpoint_history
from app.chat.agent.checkpoint_history import CanonicalCheckpointError
from app.chat.exceptions import (
    ChatCheckpointUnavailableError,
    ChatTurnReplayUnavailableError,
    InvalidChatForkError,
    ThreadNotFoundError,
)
from app.chat.enums import ChatMessageRole
from app.chat.models import ChatThread
from app.chat.repository import ChatRepository, ChatThreadWorkspaceRead


class ChatForkService:
    """Coordinate relational history cloning with LangGraph checkpoint copying."""

    def __init__(self, session: AsyncSession, request: Request) -> None:
        self.session = session
        self.request = request
        self.repository = ChatRepository(session)

    async def fork_at_assistant_message(
        self,
        *,
        source_thread_id: UUID,
        assistant_message_id: UUID,
    ) -> ChatThreadWorkspaceRead:
        source_thread = await self.repository.get_thread_basic(source_thread_id)
        if source_thread is None:
            raise ThreadNotFoundError()
        assistant_message = await self.repository.get_message_by_role(
            thread_id=source_thread_id,
            message_id=assistant_message_id,
            role=ChatMessageRole.ai,
        )
        if assistant_message is None:
            raise InvalidChatForkError(
                "The fork target is not an assistant response in this thread."
            )
        if assistant_message.turn_id is None:
            raise ChatTurnReplayUnavailableError()

        forked_thread: ChatThread | None = None
        checkpoint_history = await get_pdf_chat_checkpoint_history(self.request)
        try:
            forked_thread = await self.repository.fork_thread_at_message(
                source_thread=source_thread,
                assistant_message=assistant_message,
            )
            forked_thread_id = UUID(str(forked_thread.id))
            try:
                checkpoint_id = await checkpoint_history.fork_thread_at_assistant_turn(
                    source_thread_id=source_thread_id,
                    target_thread_id=forked_thread_id,
                    canonical_assistant=assistant_message,
                )
            except CanonicalCheckpointError as exc:
                raise ChatCheckpointUnavailableError(
                    "Cannot fork this response because its checkpoint history is unavailable."
                ) from exc
            if checkpoint_id is None:
                raise ChatCheckpointUnavailableError(
                    "Cannot fork this response because its checkpoint history is unavailable."
                )
            read = await self.repository.thread_workspace_read(forked_thread)
            await self.session.commit()
            return read
        except BaseException:
            await self.session.rollback()
            if forked_thread is not None:
                with suppress(Exception):
                    await asyncio.shield(
                        checkpoint_history.delete_thread(UUID(str(forked_thread.id)))
                    )
            raise


__all__ = ["ChatForkService"]
