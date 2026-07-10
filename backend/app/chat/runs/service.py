"""Prepare new, rerun, and edit chat runs before assistant streaming starts."""

from __future__ import annotations

from dataclasses import dataclass
from uuid import UUID, uuid4

from fastapi import Request
from sqlalchemy.ext.asyncio import AsyncSession

from app.chat.enums import ChatMessageRole
from app.chat.exceptions import (
    ChatCheckpointUnavailableError,
    ChatTurnReplayUnavailableError,
    InvalidChatEditError,
    InvalidChatRerunError,
    ThreadNotFoundError,
)
from app.chat.agent.runtime import get_pdf_chat_checkpoint_history
from app.chat.agent.turn_input import build_pdf_turn_agent_input
from app.chat.agent.input_types import PdfTurnAgentInput
from app.chat.context.types import PdfChatContext
from app.chat.runs.message_metadata import (
    EditSelectionState,
    edit_selection_or_message_selection as _edit_selection_or_message_selection,
    edited_message_metadata as _edited_message_metadata,
    log_selection_debug_metrics as _log_selection_debug_metrics,
    message_metadata_from_selection as _message_metadata_from_selection,
    message_turn_id as _message_turn_id,
    selection_without_debug_metrics as _selection_without_debug_metrics,
    stored_message_selection as _stored_message_selection,
)
from app.chat.models import ChatMessage, ChatThread
from app.chat.runs.replacement import (
    ChatMessageUpdatePlan,
    ChatReplacementPlan,
    EditReplacementPlan,
    RerunReplacementPlan,
)
from app.chat.repository import ChatRepository
from app.chat.schemas import (
    ChatEditRequest,
    ChatRerunRequest,
    ChatRunRequest,
)
from app.chat.context.selection_types import SelectionInput
from app.chat.runs.document_loader import CachedProjectDocumentLoader
from app.chat.runs.turn_context import (
    ResolvedTurnContext,
    resolve_new_turn_context as _resolve_new_turn_context,
    resolve_replay_turn_context as _resolve_replay_turn_context,
)
from app.documents.chat_anchors.service import DocumentChatAnchorService
from app.documents.repositories.chat_anchors import DocumentChatAnchorRepository
from app.documents.repositories.documents import DocumentsRepository
from app.projects.repository import ProjectsRepository


@dataclass(slots=True)
class PreparedChatRun:
    """Prepared run state handed to the streaming layer."""

    thread_id: UUID
    turn_id: UUID
    agent_input: PdfTurnAgentInput
    context: PdfChatContext
    checkpoint_id: str | None = None
    replacement_plan: ChatReplacementPlan | None = None


@dataclass(slots=True)
class _LoadedThread:
    thread: ChatThread
    project_id: UUID


@dataclass(slots=True)
class _ReplayPreparation:
    """Shared replay state before the caller chooses rerun or edit replacement."""

    human_message_id: UUID
    turn_id: UUID
    checkpoint_id: str | None
    is_initial_turn: bool
    resolved_context: ResolvedTurnContext


class ChatRunService:
    """Prepare chat runs before streaming starts.

    The ``*_for_streaming`` methods are explicit pre-stream transaction
    boundaries: they commit the prepared human/context state before returning.
    Streaming persists assistant output through a fresh session.
    """

    def __init__(self, session: AsyncSession, request: Request) -> None:
        self.session = session
        self.request = request
        self.repository = ChatRepository(session)

    async def prepare_new_run_for_streaming(
        self,
        *,
        thread_id: UUID,
        payload: ChatRunRequest,
    ) -> PreparedChatRun:
        """Persist a new human turn and its generated context before streaming."""

        loaded = await _load_thread(self.repository, thread_id)
        human_message_id = payload.message_id or uuid4()
        turn_id = uuid4()
        request_selection = (
            None
            if payload.selection is None
            else payload.selection.to_selection_input()
        )
        selection = _selection_without_debug_metrics(request_selection)
        _log_selection_debug_metrics(
            selection=request_selection,
            thread_id=thread_id,
            human_message_id=human_message_id,
        )
        is_initial_turn = (
            await self.repository.get_latest_visible_message(thread_id)
        ) is None
        # The human message is the durable admission boundary for this local
        # app.  If context preparation or the process fails afterwards, the
        # prompt remains visible and can be retried explicitly by the user.
        await self.repository.create_message(
            thread_id=thread_id,
            role=ChatMessageRole.human,
            content=payload.message,
            message_id=human_message_id,
            metadata_json=_message_metadata_from_selection(selection),
            turn_id=turn_id,
        )
        if selection is not None:
            await DocumentChatAnchorService(
                DocumentsRepository(self.session),
                DocumentChatAnchorRepository(self.session),
                ProjectsRepository(self.session),
            ).create_for_submitted_message_selection(
                project_id=loaded.project_id,
                thread_id=thread_id,
                human_message_id=human_message_id,
                selection=selection,
            )
        await self.session.commit()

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
        await self.repository.replace_context_messages_for_human(
            thread_id=thread_id,
            human_message_id=human_message_id,
            turn_id=turn_id,
            generated_context_drafts=resolved_context.generated_context_drafts,
        )
        await self.session.commit()

        return PreparedChatRun(
            thread_id=thread_id,
            turn_id=turn_id,
            agent_input=build_pdf_turn_agent_input(
                human_message_id=human_message_id,
                human_content=payload.message,
                generated_context_drafts=resolved_context.generated_context_drafts,
                chat_context=resolved_context.chat_context,
                is_initial_turn=is_initial_turn,
            ),
            context=resolved_context.chat_context,
        )

    async def prepare_rerun_for_streaming(
        self,
        *,
        thread_id: UUID,
        assistant_message_id: UUID,
        payload: ChatRerunRequest,
    ) -> PreparedChatRun:
        """Prepare a latest-assistant rerun without mutating the tail yet."""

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
            raise InvalidChatRerunError(
                "Cannot rerun a response without a preceding user message."
            )
        assistant_id = UUID(str(assistant_message.id))
        selection = _selection_without_debug_metrics(
            _stored_message_selection(human_message)
        )
        replay = await self._prepare_replay(
            loaded=loaded,
            thread_id=thread_id,
            human_message=human_message,
            payload=payload,
            selection=selection,
            missing_checkpoint_detail="Cannot rerun this response because its checkpoint history is unavailable.",
        )
        prepared = PreparedChatRun(
            thread_id=thread_id,
            turn_id=replay.turn_id,
            agent_input=build_pdf_turn_agent_input(
                human_message_id=replay.human_message_id,
                human_content=human_message.content,
                generated_context_drafts=replay.resolved_context.generated_context_drafts,
                chat_context=replay.resolved_context.chat_context,
                is_initial_turn=replay.is_initial_turn,
            ),
            context=replay.resolved_context.chat_context,
            checkpoint_id=replay.checkpoint_id,
            replacement_plan=RerunReplacementPlan(
                assistant_message_id=assistant_id,
                human_message_id=replay.human_message_id,
                turn_id=replay.turn_id,
                generated_context_drafts=replay.resolved_context.generated_context_drafts,
            ),
        )
        await self.session.commit()
        return prepared

    async def prepare_edit_for_streaming(
        self,
        *,
        thread_id: UUID,
        human_message_id: UUID,
        payload: ChatEditRequest,
    ) -> PreparedChatRun:
        """Prepare a latest-human edit and defer tail replacement until success."""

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

        selection_state = _edit_selection_state(payload)
        next_metadata = _edited_message_metadata(
            selection_state=selection_state,
            human_message=human_message,
        )
        following_messages = await self.repository.list_visible_messages_after(
            thread_id=thread_id,
            message=human_message,
        )
        replay = await self._prepare_replay(
            loaded=loaded,
            thread_id=thread_id,
            human_message=human_message,
            payload=payload,
            selection=_edit_selection_or_message_selection(
                selection_state=selection_state,
                human_message=human_message,
            ),
            missing_checkpoint_detail="Cannot edit this message because its checkpoint history is unavailable.",
            allow_missing_checkpoint=not following_messages,
        )
        agent_input = build_pdf_turn_agent_input(
            human_message_id=replay.human_message_id,
            human_content=payload.message,
            generated_context_drafts=replay.resolved_context.generated_context_drafts,
            chat_context=replay.resolved_context.chat_context,
            is_initial_turn=replay.is_initial_turn,
        )

        following_message_ids = tuple(
            UUID(str(message.id)) for message in following_messages
        )
        prepared = PreparedChatRun(
            thread_id=thread_id,
            turn_id=replay.turn_id,
            agent_input=agent_input,
            context=replay.resolved_context.chat_context,
            checkpoint_id=replay.checkpoint_id,
            replacement_plan=EditReplacementPlan(
                human_message_id=replay.human_message_id,
                turn_id=replay.turn_id,
                delete_message_ids=following_message_ids,
                selection_kind=selection_state.kind,
                human_message_update=ChatMessageUpdatePlan(
                    content=payload.message,
                    metadata_json=next_metadata,
                ),
                generated_context_drafts=replay.resolved_context.generated_context_drafts,
            ),
        )
        await self.session.commit()
        return prepared

    async def _prepare_replay(
        self,
        *,
        loaded: _LoadedThread,
        thread_id: UUID,
        human_message: ChatMessage,
        payload: ChatRerunRequest | ChatEditRequest,
        selection: SelectionInput | None,
        missing_checkpoint_detail: str,
        allow_missing_checkpoint: bool = False,
    ) -> _ReplayPreparation:
        """Resolve checkpoint and context shared by rerun and edit flows."""

        turn_id = _message_turn_id(human_message)
        if turn_id is None:
            raise ChatTurnReplayUnavailableError()

        checkpoint_history = await get_pdf_chat_checkpoint_history(self.request)
        checkpoint_id = await checkpoint_history.checkpoint_before_turn(
            thread_id=thread_id,
            turn_id=turn_id,
        )
        if checkpoint_id is None and not allow_missing_checkpoint:
            raise ChatCheckpointUnavailableError(missing_checkpoint_detail)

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
            source_turn_id=turn_id,
            human_content=payload.message
            if isinstance(payload, ChatEditRequest)
            else human_message.content,
            selection=selection,
            document_loader=CachedProjectDocumentLoader(
                session=self.session,
                project_id=loaded.project_id,
            ),
        )
        return _ReplayPreparation(
            human_message_id=human_message_id,
            turn_id=turn_id,
            checkpoint_id=checkpoint_id,
            is_initial_turn=is_initial_turn,
            resolved_context=resolved_context,
        )


async def require_thread(repository: ChatRepository, thread_id: UUID) -> ChatThread:
    thread = await repository.get_thread_basic(thread_id)
    if thread is None:
        raise ThreadNotFoundError()
    return thread


async def _load_thread(repository: ChatRepository, thread_id: UUID) -> _LoadedThread:
    thread = await repository.get_thread_basic(thread_id)
    if thread is None:
        raise ThreadNotFoundError()
    return _LoadedThread(thread=thread, project_id=UUID(str(thread.project_id)))


def _require_latest_assistant_message(
    message: ChatMessage | None,
    message_id: UUID,
) -> ChatMessage:
    if message is None or UUID(str(message.id)) != message_id:
        raise InvalidChatRerunError("Only the latest assistant response can be rerun.")
    if message.role != ChatMessageRole.ai:
        raise InvalidChatRerunError("The target message is not an assistant response.")
    return message


def _require_latest_human_message(
    target: ChatMessage | None,
    latest_human: ChatMessage | None,
    message_id: UUID,
) -> ChatMessage:
    if target is None or target.role != ChatMessageRole.human:
        raise InvalidChatEditError("The target message is not a user message.")
    if latest_human is None or UUID(str(latest_human.id)) != message_id:
        raise InvalidChatEditError("Only the latest user message can be edited.")
    return target


def _edit_selection_state(payload: ChatEditRequest) -> EditSelectionState:
    """Preserve omitted/null/explicit selection semantics from the payload."""

    if "selection" not in payload.model_fields_set:
        return EditSelectionState.omitted()
    if payload.selection is None:
        return EditSelectionState.explicit_null()
    return EditSelectionState.explicit_selection(payload.selection.to_selection_input())
