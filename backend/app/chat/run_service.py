from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any
from uuid import UUID, uuid4

from fastapi import HTTPException, Request, status
from langchain_core.messages import HumanMessage, SystemMessage
from sqlalchemy.ext.asyncio import AsyncSession

from app.chat.enums import ChatMessageRole
from app.chat.agent.generated_context import (
    GeneratedContextMessageDraft,
    build_turn_agent_messages,
)
from app.chat.agent.prompt import build_pdf_chat_system_prompt
from app.chat.agent.runtime import get_pdf_chat_checkpoint_history
from app.chat.agent.types import (
    PdfChatContext,
    SelectionInput,
)
from app.chat.message_metadata import (
    edited_message_metadata as _edited_message_metadata,
    log_selection_debug_metrics as _log_selection_debug_metrics,
    message_metadata_from_selection as _message_metadata_from_selection,
    message_turn_id as _message_turn_id,
    metadata_selection as _metadata_selection,
    payload_selection_or_message_selection as _payload_selection_or_message_selection,
    selection_without_debug_metrics as _selection_without_debug_metrics,
)
from app.chat.models import ChatMessage, ChatThread
from app.chat.replacement import ChatMessageUpdatePlan, ChatReplacementPlan
from app.chat.repository import ChatRepository
from app.chat.schemas import ChatEditRequest, ChatRerunRequest, ChatRunRequest
from app.chat.turn_context import (
    CachedProjectDocumentLoader,
    ResolvedTurnContext,
    resolve_new_turn_context as _resolve_new_turn_context,
    resolve_replay_turn_context as _resolve_replay_turn_context,
)


@dataclass(slots=True)
class PreparedChatRun:
    thread_id: UUID
    human_message_id: UUID
    turn_id: UUID
    agent_input: dict[str, Any]
    title_text: str
    context: PdfChatContext
    checkpoint_id: str | None = None
    replacement_plan: ChatReplacementPlan | None = None


@dataclass(slots=True)
class _LoadedThread:
    thread: ChatThread
    project_id: UUID


@dataclass(slots=True)
class _ReplayPreparation:
    human_message_id: UUID
    turn_id: UUID
    checkpoint_id: str
    is_initial_turn: bool
    resolved_context: ResolvedTurnContext


class ChatRunService:
    """Prepare chat runs before streaming starts.

    The prepare methods commit and close the injected request session before
    returning. Streaming uses a fresh session, so callers must not touch this
    service session after preparation succeeds.
    """

    def __init__(self, session: AsyncSession, request: Request) -> None:
        self.session = session
        self.request = request
        self.repository = ChatRepository(session)

    async def prepare_new_run(
        self,
        *,
        thread_id: UUID,
        payload: ChatRunRequest,
    ) -> PreparedChatRun:
        loaded = await _load_thread(self.repository, thread_id)
        human_message_id = payload.message_id or uuid4()
        turn_id = uuid4()
        selection = _selection_without_debug_metrics(payload.selection)
        _log_selection_debug_metrics(
            selection=payload.selection,
            thread_id=thread_id,
            human_message_id=human_message_id,
        )
        resolved_context = await _resolve_new_turn_context(
            session=self.session,
            repository=self.repository,
            thread=loaded.thread,
            project_id=loaded.project_id,
            payload=payload,
            human_message_id=human_message_id,
            selection=selection,
            document_loader=CachedProjectDocumentLoader(
                session=self.session,
                project_id=loaded.project_id,
            ),
        )
        is_initial_turn = (
            await self.repository.get_latest_visible_message(thread_id)
        ) is None
        await self.repository.create_message(
            thread_id=thread_id,
            role=ChatMessageRole.human,
            content=payload.message,
            message_id=human_message_id,
            metadata_json=_message_metadata_from_selection(selection),
            turn_id=turn_id,
        )
        await self.repository.replace_context_messages_for_human(
            thread_id=thread_id,
            human_message_id=human_message_id,
            turn_id=turn_id,
            context_messages=resolved_context.context_messages,
        )
        await self._commit_and_close()

        return PreparedChatRun(
            thread_id=thread_id,
            human_message_id=human_message_id,
            turn_id=turn_id,
            agent_input=_build_agent_input(
                human_message_id=human_message_id,
                human_content=payload.message,
                generated_context=resolved_context.context_messages,
                context=resolved_context.chat_context,
                is_initial_turn=is_initial_turn,
            ),
            title_text=payload.message,
            context=resolved_context.chat_context,
        )

    async def prepare_rerun(
        self,
        *,
        thread_id: UUID,
        assistant_message_id: UUID,
        payload: ChatRerunRequest,
    ) -> PreparedChatRun:
        loaded = await _load_thread(self.repository, thread_id)
        latest_message = await self.repository.get_latest_visible_message(thread_id)
        assistant_message = _require_latest_assistant_message(
            latest_message, assistant_message_id
        )
        human_message = await self.repository.get_human_message_before(
            thread_id=thread_id,
            message=assistant_message,
        )
        if human_message is None:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Cannot rerun a response without a preceding user message.",
            )
        assistant_id = UUID(str(assistant_message.id))
        replay = await self._prepare_replay(
            loaded=loaded,
            thread_id=thread_id,
            human_message=human_message,
            payload=payload,
            selection=_payload_selection_or_message_selection(payload, human_message),
            missing_checkpoint_detail="Cannot rerun this response because its checkpoint history is unavailable.",
        )
        return PreparedChatRun(
            thread_id=thread_id,
            human_message_id=replay.human_message_id,
            turn_id=replay.turn_id,
            agent_input=_build_agent_input(
                human_message_id=replay.human_message_id,
                human_content=human_message.content,
                generated_context=replay.resolved_context.context_messages,
                context=replay.resolved_context.chat_context,
                is_initial_turn=replay.is_initial_turn,
            ),
            title_text=human_message.content,
            context=replay.resolved_context.chat_context,
            checkpoint_id=replay.checkpoint_id,
            replacement_plan=ChatReplacementPlan(
                expected_tail_message_ids=(assistant_id,),
                human_message_id=replay.human_message_id,
                turn_id=replay.turn_id,
                delete_message_ids=(assistant_id,),
                context_messages=replay.resolved_context.context_messages,
            ),
        )

    async def prepare_edit(
        self,
        *,
        thread_id: UUID,
        human_message_id: UUID,
        payload: ChatEditRequest,
    ) -> PreparedChatRun:
        loaded = await _load_thread(self.repository, thread_id)
        human_message = await self.repository.get_message_by_role(
            thread_id=thread_id,
            message_id=human_message_id,
            role=ChatMessageRole.human,
        )
        latest_human_message = await self.repository.get_latest_human_message(thread_id)
        human_message = _require_latest_human_message(
            human_message,
            latest_human_message,
            human_message_id,
        )

        next_metadata = _edited_message_metadata(payload, human_message)
        following_messages = await self.repository.list_visible_messages_after(
            thread_id=thread_id,
            message=human_message,
        )
        replay = await self._prepare_replay(
            loaded=loaded,
            thread_id=thread_id,
            human_message=human_message,
            payload=payload,
            selection=_metadata_selection(next_metadata),
            missing_checkpoint_detail="Cannot edit this message because its checkpoint history is unavailable.",
        )
        agent_input = _build_agent_input(
            human_message_id=replay.human_message_id,
            human_content=payload.message,
            generated_context=replay.resolved_context.context_messages,
            context=replay.resolved_context.chat_context,
            is_initial_turn=replay.is_initial_turn,
        )

        following_message_ids = tuple(
            UUID(str(message.id)) for message in following_messages
        )
        return PreparedChatRun(
            thread_id=thread_id,
            human_message_id=replay.human_message_id,
            turn_id=replay.turn_id,
            agent_input=agent_input,
            title_text=payload.message,
            context=replay.resolved_context.chat_context,
            checkpoint_id=replay.checkpoint_id,
            replacement_plan=ChatReplacementPlan(
                expected_tail_message_ids=(
                    replay.human_message_id,
                    *following_message_ids,
                ),
                human_message_id=replay.human_message_id,
                turn_id=replay.turn_id,
                delete_message_ids=following_message_ids,
                update_human_message=ChatMessageUpdatePlan(
                    message_id=replay.human_message_id,
                    content=payload.message,
                    metadata_json=next_metadata,
                    turn_id=replay.turn_id,
                ),
                context_messages=replay.resolved_context.context_messages,
            ),
        )

    async def _prepare_replay(
        self,
        *,
        loaded: _LoadedThread,
        thread_id: UUID,
        human_message: ChatMessage,
        payload: ChatRerunRequest | ChatEditRequest,
        selection: SelectionInput | None,
        missing_checkpoint_detail: str,
    ) -> _ReplayPreparation:
        turn_id = _message_turn_id(human_message)
        if turn_id is None:
            await self.session.close()
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Cannot replay this turn because it was created before turn tracking was available.",
            )

        checkpoint_history = await get_pdf_chat_checkpoint_history(self.request)
        checkpoint_id = await checkpoint_history.checkpoint_before_turn(
            thread_id=thread_id,
            turn_id=turn_id,
        )
        if checkpoint_id is None:
            await self.session.close()
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=missing_checkpoint_detail,
            )

        human_message_id = UUID(str(human_message.id))
        is_initial_turn = (
            await self.repository.get_visible_message_before(
                thread_id=thread_id,
                message=human_message,
            )
        ) is None
        resolved_context = await _resolve_replay_turn_context(
            session=self.session,
            repository=self.repository,
            thread=loaded.thread,
            project_id=loaded.project_id,
            payload=payload,
            human_message_id=human_message_id,
            selection=selection,
            document_loader=CachedProjectDocumentLoader(
                session=self.session,
                project_id=loaded.project_id,
            ),
        )
        await self._commit_and_close()
        return _ReplayPreparation(
            human_message_id=human_message_id,
            turn_id=turn_id,
            checkpoint_id=checkpoint_id,
            is_initial_turn=is_initial_turn,
            resolved_context=resolved_context,
        )

    async def _commit_and_close(self) -> None:
        await self.session.commit()
        await self.session.close()


async def require_thread(repository: ChatRepository, thread_id: UUID) -> ChatThread:
    thread = await repository.get_thread_basic(thread_id)
    if thread is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Thread not found.",
        )
    return thread


async def _load_thread(repository: ChatRepository, thread_id: UUID) -> _LoadedThread:
    thread = await repository.get_thread_basic(thread_id)
    if thread is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Thread not found.",
        )
    return _LoadedThread(thread=thread, project_id=UUID(str(thread.project_id)))


def _build_agent_input(
    *,
    human_message_id: UUID,
    human_content: str,
    generated_context: Sequence[GeneratedContextMessageDraft],
    context: PdfChatContext,
    is_initial_turn: bool,
) -> dict[str, Any]:
    # Not backward compatible with checkpoints created when the base prompt was
    # injected by middleware instead of persisted in initial turn state.
    if not is_initial_turn:
        return {
            "messages": build_turn_agent_messages(
                human_message_id=human_message_id,
                human_content=human_content,
                generated_context=generated_context,
            )
        }

    chunks = [build_pdf_chat_system_prompt(context)]
    chunks.extend(draft.content for draft in generated_context)
    return {
        "messages": [
            SystemMessage(content="\n\n".join(chunks)),
            HumanMessage(content=human_content, id=str(human_message_id)),
        ]
    }


def _require_latest_assistant_message(
    message: ChatMessage | None,
    message_id: UUID,
) -> ChatMessage:
    if message is None or UUID(str(message.id)) != message_id:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Only the latest assistant response can be rerun.",
        )
    if message.role != ChatMessageRole.ai:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="The target message is not an assistant response.",
        )
    return message


def _require_latest_human_message(
    target: ChatMessage | None,
    latest_human: ChatMessage | None,
    message_id: UUID,
) -> ChatMessage:
    if target is None or target.role != ChatMessageRole.human:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="The target message is not a user message.",
        )
    if latest_human is None or UUID(str(latest_human.id)) != message_id:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Only the latest user message can be edited.",
        )
    return target
