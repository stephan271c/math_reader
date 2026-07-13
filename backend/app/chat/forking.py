"""Create a durable chat branch from a historical assistant response."""

from __future__ import annotations

import asyncio
from contextlib import suppress
from uuid import UUID

from fastapi import Request
from sqlalchemy import select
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
from app.chat.models import ChatMessage, ChatThread
from app.chat.repository import ChatRepository, ChatThreadWorkspaceRead
from app.projects.exceptions import ProjectNotFoundError
from app.projects.repository import ProjectsRepository


class ChatForkService:
    """Coordinate relational history cloning with LangGraph checkpoint copying.

    The checkpoint API needs the target thread and cloned message ID mapping
    produced by the relational clone. The local chat mutation authority therefore
    remains held through this copy; the supported single-user deployment
    accepts that global membership-serialization cost.
    """

    def __init__(self, session: AsyncSession, request: Request) -> None:
        self.session = session
        self.request = request
        self.repository = ChatRepository(session)

    async def require_persisted_assistant_target(
        self,
        *,
        source_thread_id: UUID,
        assistant_message_id: UUID,
    ) -> UUID:
        """Reject ids that are not already persisted assistant responses."""

        source_thread, _assistant = await self._load_assistant_target(
            source_thread_id=source_thread_id,
            assistant_message_id=assistant_message_id,
        )
        return UUID(str(source_thread.project_id))

    async def fork_at_assistant_message(
        self,
        *,
        source_thread_id: UUID,
        assistant_message_id: UUID,
        project_id: UUID,
    ) -> ChatThreadWorkspaceRead:
        if await ProjectsRepository(self.session).get(project_id) is None:
            raise ProjectNotFoundError()
        source_thread, assistant_message = await self._load_assistant_target(
            source_thread_id=source_thread_id,
            assistant_message_id=assistant_message_id,
            expected_project_id=project_id,
        )
        if assistant_message.turn_id is None:
            raise ChatTurnReplayUnavailableError()

        forked_thread: ChatThread | None = None
        checkpoint_history = await get_pdf_chat_checkpoint_history(self.request)
        try:
            source_ref = await checkpoint_history.resolve_canonical_head(
                thread_id=source_thread_id,
                assistant_message=assistant_message,
            )
        except CanonicalCheckpointError as exc:
            raise ChatCheckpointUnavailableError(
                "Cannot fork this response because its checkpoint history is unavailable."
            ) from exc
        try:
            clone = await self.repository.fork_thread_at_message(
                source_thread=source_thread,
                assistant_message=assistant_message,
            )
            forked_thread = clone.thread
            forked_thread_id = UUID(str(forked_thread.id))
            try:
                copied_head = await checkpoint_history.fork_thread_at_assistant_turn(
                    source_thread_id=source_thread_id,
                    target_thread_id=forked_thread_id,
                    canonical_ref=source_ref,
                    message_id_map=clone.message_id_map,
                )
                cloned_target_id = clone.message_id_map[UUID(str(assistant_message.id))]
                resolved_target_head = None
                for cloned_assistant in clone.canonical_assistants:
                    resolved = await checkpoint_history.resolve_canonical_head(
                        thread_id=forked_thread_id,
                        assistant_message=cloned_assistant,
                    )
                    if UUID(str(cloned_assistant.id)) == cloned_target_id:
                        resolved_target_head = resolved
                if resolved_target_head != copied_head:
                    raise CanonicalCheckpointError(
                        "The fork canonical head does not match its target assistant."
                    )
            except CanonicalCheckpointError as exc:
                raise ChatCheckpointUnavailableError(
                    "Cannot fork this response because its checkpoint history is unavailable."
                ) from exc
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

    async def _load_assistant_target(
        self,
        *,
        source_thread_id: UUID,
        assistant_message_id: UUID,
        expected_project_id: UUID | None = None,
    ) -> tuple[ChatThread, ChatMessage]:
        source_thread = await self.session.scalar(
            select(ChatThread)
            .where(ChatThread.id == source_thread_id)
            .execution_options(populate_existing=True)
        )
        if source_thread is None or (
            expected_project_id is not None
            and UUID(str(source_thread.project_id)) != expected_project_id
        ):
            raise ThreadNotFoundError()
        assistant_message = await self.session.scalar(
            select(ChatMessage)
            .where(ChatMessage.thread_id == source_thread_id)
            .where(ChatMessage.id == assistant_message_id)
            .where(ChatMessage.role == ChatMessageRole.ai)
            .execution_options(populate_existing=True)
        )
        if assistant_message is None:
            raise InvalidChatForkError(
                "The fork target is not an assistant response in this thread."
            )
        return source_thread, assistant_message


__all__ = ["ChatForkService"]
