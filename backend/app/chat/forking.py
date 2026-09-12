"""Create a durable chat branch from a historical assistant response."""

from __future__ import annotations

from uuid import UUID

from fastapi import Request
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.chat.agent.runtime import (
    get_pdf_chat_checkpoint_forker,
)
from app.chat.checkpoints import (
    CanonicalCheckpointError,
    canonical_ref_from_assistant,
)
from app.chat.exceptions import (
    ChatCheckpointUnavailableError,
    ChatTurnReplayUnavailableError,
    InvalidChatForkError,
    ThreadNotFoundError,
)
from app.chat.enums import ChatMessageRole
from app.chat.models import ChatMessage, ChatThread
from app.chat.repository import ChatRepository, ChatThreadWorkspaceRead
from app.chat.schemas import ChatThreadWorkspaceStateUpdate


class ChatForkService:
    """Publish a copied transcript only after its independent state is saved.

    The checkpoint API needs the target thread and cloned message ID mapping
    produced by the relational clone. The local chat mutation authority therefore
    remains held through this copy; the supported single-user deployment
    accepts that global membership-serialization cost.
    """

    def __init__(self, session: AsyncSession, request: Request) -> None:
        self.session = session
        self.request = request
        self.repository = ChatRepository(session)
        self.failed_checkpoint_cleanup_target_id: UUID | None = None

    async def fork_at_assistant_message(
        self,
        *,
        source_thread_id: UUID,
        assistant_message_id: UUID,
        workspace_state: ChatThreadWorkspaceStateUpdate,
    ) -> ChatThreadWorkspaceRead:
        self.failed_checkpoint_cleanup_target_id = None
        source_thread, assistant_message = await self._load_assistant_target(
            source_thread_id=source_thread_id,
            assistant_message_id=assistant_message_id,
        )
        if assistant_message.turn_id is None:
            raise ChatTurnReplayUnavailableError()

        checkpoint_forker = await get_pdf_chat_checkpoint_forker(self.request)
        try:
            source_ref = canonical_ref_from_assistant(
                assistant_message,
                thread_id=source_thread_id,
            )
        except CanonicalCheckpointError as exc:
            raise ChatCheckpointUnavailableError(
                "Cannot fork this response because its checkpoint history is unavailable."
            ) from exc
        try:
            try:
                clone = await self.repository.fork_thread_at_message(
                    source_thread=source_thread,
                    assistant_message=assistant_message,
                    open_document_ids=workspace_state.open_document_ids,
                    active_document_id=workspace_state.active_document_id,
                    page_by_document_id=workspace_state.page_by_document_id,
                )
            except CanonicalCheckpointError as exc:
                raise ChatCheckpointUnavailableError(
                    "Cannot fork this response because its checkpoint history is unavailable."
                ) from exc
            forked_thread: ChatThread = clone.thread
            forked_thread_id = forked_thread.id
            # From this await onward the target checkpoint namespace may exist.
            # The route owns cleanup after its stable-source and SQL mutation
            # boundaries have unwound.
            self.failed_checkpoint_cleanup_target_id = forked_thread_id
            try:
                fork_ref = await checkpoint_forker.fork_thread_at_assistant_turn(
                    source_thread_id=source_thread_id,
                    target_thread_id=forked_thread_id,
                    canonical_ref=source_ref,
                    message_id_map=clone.message_id_map,
                )
            except CanonicalCheckpointError as exc:
                raise ChatCheckpointUnavailableError(
                    "Cannot fork this response because its checkpoint history is unavailable."
                ) from exc
            seed_assistant = await self.session.get(
                ChatMessage, clone.message_id_map[assistant_message_id]
            )
            assert seed_assistant is not None
            seed_assistant.turn_id = fork_ref.turn_id
            seed_assistant.metadata_json = {
                **(seed_assistant.metadata_json or {}),
                "checkpoint_id": fork_ref.checkpoint_id,
                "fork_seed": True,
            }
            read = await self.repository.thread_workspace_read(forked_thread)
            await self.session.commit()
            self.failed_checkpoint_cleanup_target_id = None
            return read
        except BaseException:
            await self.session.rollback()
            raise

    async def _load_assistant_target(
        self,
        *,
        source_thread_id: UUID,
        assistant_message_id: UUID,
    ) -> tuple[ChatThread, ChatMessage]:
        source_thread = await self.session.scalar(
            select(ChatThread)
            .where(ChatThread.id == source_thread_id)
            .execution_options(populate_existing=True)
        )
        if source_thread is None:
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
