"""HTTP routes for chat threads, messages, and streaming run entry points."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from http import HTTPStatus
from typing import Annotated, Any
from uuid import UUID

from fastapi import APIRouter, Depends, Header, Query, Request, Response, status
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.responses import StreamingResponse

from app.api.dependencies import get_session
from app.chat.exceptions import ChatStreamRequestInvalidError, ThreadNotFoundError
from app.chat.forking import ChatForkService
from app.chat.history_metadata_projection import project_chat_history_metadata
from app.chat.models import ChatThread
from app.chat.public_metadata import PublicChatMessageMetadata
from app.chat.repository import ChatRepository
from app.chat.runs.service import (
    ChatCheckpointHistory,
    ChatRunService,
    PreparedChatRun,
)
from app.chat.runs.commands import (
    ChatEditCommand,
    ChatRegenerateCommand,
    ChatSubmitCommand,
    ExplicitEditSelections,
    OmittedEditSelections,
)
from app.chat.runs.mutation import get_chat_mutation_authority
from app.chat.runs.retained import (
    RetainedChatRunExecution,
    RetainedChatRunManager,
    get_retained_chat_run_manager,
)
from app.chat.agent.runtime import (
    get_pdf_chat_agent,
    get_pdf_chat_checkpoint_history,
)
from app.chat.schemas import (
    ChatForkRequest,
    ChatMessageRead,
    ChatStreamRegenerateRequest,
    ChatStreamRequest,
    ChatStreamSubmitRequest,
    ChatThreadCreate,
    ChatThreadObservation,
    ChatThreadRead,
    ChatThreadSummaryRead,
    ChatThreadUpdate,
    ChatThreadWorkspaceStateRead,
)
from app.chat.streaming.response import (
    ReaderStreamingResponse,
    stream_chat_run,
    ui_message_stream_headers,
    stream_headers,
)
from app.core.config import PipelineDiagnosticDetail
from app.core.request_id import require_request_id
from app.db.session import get_session_factory
from app.observability.diagnostics import require_diagnostic_recorder
from app.chat.thread_workspace_state import (
    ThreadWorkspaceState,
)
from app.projects.exceptions import ProjectNotFoundError
from app.projects.repository import ProjectsRepository

router = APIRouter()
logger = logging.getLogger(__name__)

RESUMABLE_STREAM_ID_HEADER = "x-resumable-stream-id"
CANONICAL_REVISION_HEADER = "x-chat-canonical-revision"

UI_MESSAGE_STREAM_RESPONSE: dict[int | str, dict[str, Any]] = {
    status.HTTP_200_OK: {
        "description": "AI SDK UI Message Stream.",
        "content": {"text/event-stream": {}},
        "headers": {
            RESUMABLE_STREAM_ID_HEADER: {
                "description": "Opaque identifier for resuming this active stream.",
                "schema": {"type": "string", "format": "uuid"},
            }
        },
    },
    **{
        code: {
            "description": HTTPStatus(code).phrase,
            "content": {
                "application/json": {
                    "schema": {"$ref": "#/components/schemas/ErrorResponse"}
                }
            },
        }
        for code in (400, 404, 409, 415, 422, 500, 503)
    },
}

UI_MESSAGE_STREAM_RESUME_RESPONSE: dict[int | str, dict[str, Any]] = {
    status.HTTP_200_OK: {
        "description": "Replayed active AI SDK UI Message Stream.",
        "content": {"text/event-stream": {}},
    },
    status.HTTP_204_NO_CONTENT: {
        "description": "The addressed stream is not active.",
    },
    **{
        code: {
            "description": HTTPStatus(code).phrase,
            "content": {
                "application/json": {
                    "schema": {"$ref": "#/components/schemas/ErrorResponse"}
                }
            },
        }
        for code in (422, 500, 503)
    },
}

CHAT_HISTORY_RESPONSE: dict[int | str, dict[str, Any]] = {
    status.HTTP_200_OK: {
        "description": "Canonical visible chat history.",
        "headers": {
            CANONICAL_REVISION_HEADER: {
                "description": "Monotonic revision of the returned canonical history.",
                "schema": {"type": "integer", "minimum": 0},
            }
        },
    }
}

CHAT_OBSERVATION_RESPONSE: dict[int | str, dict[str, Any]] = {
    status.HTTP_200_OK: {
        "description": "Complete replacement observations for the chat thread.",
        "content": {
            "text/event-stream": {
                "schema": {"$ref": "#/components/schemas/ChatThreadObservation"}
            }
        },
    }
}


@router.get(
    "/projects/{project_id}/chat/threads",
    response_model=list[ChatThreadSummaryRead],
    operation_id="listProjectChatThreads",
)
async def list_project_chat_threads(
    project_id: UUID,
    offset: int | None = Query(default=None, ge=0),
    limit: int | None = Query(default=None, ge=1, le=500),
    session: AsyncSession = Depends(get_session),
) -> list[ChatThreadSummaryRead]:
    await _require_project(session, project_id)
    repository = ChatRepository(session)
    threads = await repository.list_project_thread_previews(
        project_id,
        offset=offset,
        limit=limit,
    )
    return [
        ChatThreadSummaryRead(
            id=thread.id,
            project_id=thread.project_id,
            title=thread.title,
            created_at=thread.created_at,
            updated_at=thread.updated_at,
        )
        for thread in threads
    ]


@router.post(
    "/projects/{project_id}/chat/threads",
    response_model=ChatThreadRead,
    operation_id="createProjectChatThread",
)
async def create_project_chat_thread(
    project_id: UUID,
    payload: ChatThreadCreate,
    request: Request,
    idempotency_key: Annotated[
        str,
        Header(
            alias="Idempotency-Key",
            min_length=16,
            max_length=128,
            pattern=r"^[\x21-\x7e]+$",
        ),
    ],
    session: AsyncSession = Depends(get_session),
) -> ChatThreadRead:
    authority = get_chat_mutation_authority(request)
    async with authority.local_chat_mutation():
        repository = ChatRepository(session)
        workspace_state = payload.workspace_state
        thread_read = await repository.create_thread_idempotently(
            project_id=project_id,
            idempotency_key=idempotency_key,
            title=payload.title,
            open_document_ids=(
                workspace_state.open_document_ids
                if workspace_state is not None
                else None
            ),
            active_document_id=(
                workspace_state.active_document_id
                if workspace_state is not None
                else None
            ),
            page_by_document_id=(
                workspace_state.page_by_document_id
                if workspace_state is not None
                else None
            ),
        )

        serialized_thread = _serialize_thread(
            thread_read.thread,
            preview=thread_read.thread.title,
            workspace_state=thread_read.workspace_state,
        )
        await session.commit()
        return serialized_thread


@router.delete(
    "/projects/{project_id}/chat/threads/{thread_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    operation_id="deleteProjectChatThread",
)
async def delete_project_chat_thread(
    project_id: UUID,
    thread_id: UUID,
    request: Request,
    session: AsyncSession = Depends(get_session),
) -> None:
    authority = get_chat_mutation_authority(request)
    manager = get_retained_chat_run_manager(request)
    checkpoint_history = await get_pdf_chat_checkpoint_history(request)
    await _require_project(session, project_id)
    repository = ChatRepository(session)
    thread = await repository.get_thread_basic(thread_id)
    if thread is None or thread.project_id != project_id:
        raise ThreadNotFoundError()
    await session.rollback()

    async with manager.quiesce_thread(
        thread_id=thread_id,
        project_id=project_id,
    ):
        async with authority.local_chat_mutation():
            try:
                session.expire_all()
                await _require_project(session, project_id)
                repository = ChatRepository(session)
                thread = await repository.get_thread_basic(thread_id)
                if thread is None or thread.project_id != project_id:
                    raise ThreadNotFoundError()
                await repository.delete_thread(thread)
                await session.commit()
            except BaseException:
                await session.rollback()
                raise

        # SQL deletion is authoritative. This post-commit checkpoint attempt cannot
        # roll it back or change the successful response.
        try:
            await checkpoint_history.delete_thread(thread_id)
        except Exception:
            logger.warning(
                "Failed to delete LangGraph checkpoint history for chat thread %s "
                "after its SQL deletion.",
                thread_id,
                exc_info=True,
            )


@router.get(
    "/chat/threads/{thread_id}",
    response_model=ChatThreadRead,
    operation_id="getChatThread",
)
async def get_chat_thread(
    thread_id: UUID,
    session: AsyncSession = Depends(get_session),
) -> ChatThreadRead:
    repository = ChatRepository(session)
    thread_read = await repository.get_thread_workspace_read(thread_id)
    if thread_read is None:
        raise ThreadNotFoundError()
    serialized_thread = _serialize_thread(
        thread_read.thread,
        preview=thread_read.thread.title,
        workspace_state=thread_read.workspace_state,
    )
    return serialized_thread


@router.get(
    "/chat/threads/{thread_id}/messages",
    response_model=list[ChatMessageRead],
    operation_id="listChatThreadMessages",
    responses=CHAT_HISTORY_RESPONSE,
)
async def list_chat_thread_messages(
    thread_id: UUID,
    response: Response,
    from_message_id: UUID | None = Query(default=None),
    session: AsyncSession = Depends(get_session),
) -> list[ChatMessageRead]:
    repository = ChatRepository(session)
    history = await repository.read_canonical_history(
        thread_id,
        from_message_id=from_message_id,
    )
    if history is None:
        raise ThreadNotFoundError()
    response.headers[CANONICAL_REVISION_HEADER] = str(history.canonical_revision)
    public_metadata = await project_chat_history_metadata(
        session=session,
        messages=history.messages,
    )
    return [
        _serialize_public_message(message, metadata_json=metadata)
        for message, metadata in zip(
            history.messages,
            public_metadata,
            strict=True,
        )
    ]


@router.get(
    "/chat/threads/{thread_id}/observation",
    operation_id="observeChatThread",
    response_model=ChatThreadObservation,
    response_class=StreamingResponse,
    responses=CHAT_OBSERVATION_RESPONSE,
)
async def observe_chat_thread(
    thread_id: UUID,
    request: Request,
) -> StreamingResponse:
    """Stream complete current-state observations without a replay cursor."""

    manager = get_retained_chat_run_manager(request)
    subscription = await manager.subscribe_observations(thread_id)
    try:
        initial = await _sample_chat_thread_observation(
            manager=manager,
            thread_id=thread_id,
        )
    except BaseException:
        await subscription.aclose()
        raise

    async def observations() -> AsyncIterator[str]:
        observation = initial
        try:
            while True:
                yield f"data: {observation.model_dump_json()}\n\n"
                if not await subscription.wait_for_change():
                    return
                observation = await _sample_chat_thread_observation(
                    manager=manager,
                    thread_id=thread_id,
                )
        finally:
            await subscription.aclose()

    return StreamingResponse(
        observations(),
        media_type="text/event-stream",
        headers=stream_headers(),
    )


async def _sample_chat_thread_observation(
    *,
    manager: RetainedChatRunManager,
    thread_id: UUID,
) -> ChatThreadObservation:
    """Read manager and SQL authority without emitting a torn idle snapshot."""

    while True:
        generation_before, running_before = await manager.observation_sample(thread_id)
        async with get_session_factory()() as session:
            canonical_revision = await ChatRepository(session).get_canonical_revision(
                thread_id
            )
        if canonical_revision is None:
            raise ThreadNotFoundError()
        generation_after, running_after = await manager.observation_sample(thread_id)
        if generation_before == generation_after and running_before == running_after:
            return ChatThreadObservation(
                thread_id=thread_id,
                canonical_revision=canonical_revision,
                activity="running" if running_after else "idle",
            )


@router.patch(
    "/chat/threads/{thread_id}",
    response_model=ChatThreadRead,
    operation_id="updateChatThread",
)
async def update_chat_thread(
    thread_id: UUID,
    payload: ChatThreadUpdate,
    request: Request,
    session: AsyncSession = Depends(get_session),
) -> ChatThreadRead:
    async with get_chat_mutation_authority(request).local_chat_mutation():
        try:
            repository = ChatRepository(session)
            thread = await repository.update_thread(
                thread_id,
                title=payload.title,
            )
            thread_read = await repository.thread_workspace_read(thread)
            serialized_thread = _serialize_thread(
                thread_read.thread,
                preview=thread_read.thread.title,
                workspace_state=thread_read.workspace_state,
            )
            await session.commit()
            return serialized_thread
        except BaseException:
            await session.rollback()
            raise


@router.post(
    "/chat/threads/{thread_id}/stream",
    operation_id="streamChatResponse",
    status_code=status.HTTP_200_OK,
    response_class=ReaderStreamingResponse,
    responses=UI_MESSAGE_STREAM_RESPONSE,
)
async def stream_chat_response(
    thread_id: UUID,
    payload: ChatStreamRequest,
    request: Request,
    session: AsyncSession = Depends(get_session),
) -> ReaderStreamingResponse:
    """Admit one canonical generation and attach its initial reader."""

    stream_request = payload.root
    if stream_request.id != thread_id:
        raise ChatStreamRequestInvalidError(
            "The request chat id does not match the route thread."
        )

    checkpoint_history = await get_pdf_chat_checkpoint_history(request)
    agent = await get_pdf_chat_agent(request)
    diagnostic_recorder = (
        None
        if request.app.state.settings.pipeline_diagnostic_detail
        is PipelineDiagnosticDetail.OFF
        else require_diagnostic_recorder(request)
    )
    request_id = require_request_id(request)
    manager = get_retained_chat_run_manager(request)
    thread = await ChatRepository(session).get_thread_basic(thread_id)
    if thread is None:
        raise ThreadNotFoundError()
    project_id = thread.project_id
    await session.rollback()

    async def prepare(preparation_session: AsyncSession) -> PreparedChatRun:
        return await _prepare_stream_run(
            session=preparation_session,
            checkpoint_history=checkpoint_history,
            thread_id=thread_id,
            payload=stream_request,
        )

    def produce(
        prepared: PreparedChatRun,
        execution: RetainedChatRunExecution,
    ):
        return stream_chat_run(
            agent=agent,
            diagnostic_recorder=diagnostic_recorder,
            request_id=request_id,
            prepared=prepared,
            checkpoint_history=checkpoint_history,
            execution=execution,
        )

    admitted = await manager.start(
        thread_id=thread_id,
        project_id=project_id,
        request_id=request_id,
        prepare=prepare,
        stream_factory=produce,
    )

    return ReaderStreamingResponse(
        admitted.reader,
        media_type="text/event-stream",
        headers={
            **ui_message_stream_headers(),
            RESUMABLE_STREAM_ID_HEADER: str(admitted.stream_id),
        },
    )


@router.get(
    "/chat/threads/{thread_id}/streams/{stream_id}",
    operation_id="resumeChatResponseStream",
    response_class=ReaderStreamingResponse,
    responses=UI_MESSAGE_STREAM_RESUME_RESPONSE,
)
async def resume_chat_response_stream(
    thread_id: UUID,
    stream_id: UUID,
    request: Request,
) -> Response:
    """Replay and follow the exact active stream, or fall back to history."""

    reader = await get_retained_chat_run_manager(request).resume(
        thread_id=thread_id,
        stream_id=stream_id,
        request_id=require_request_id(request),
    )
    if reader is None:
        return Response(status_code=status.HTTP_204_NO_CONTENT)
    return ReaderStreamingResponse(
        reader,
        media_type="text/event-stream",
        headers=ui_message_stream_headers(),
    )


@router.delete(
    "/chat/threads/{thread_id}/active-stream",
    operation_id="stopActiveChatResponseStream",
    status_code=status.HTTP_204_NO_CONTENT,
)
async def stop_active_chat_response_stream(
    thread_id: UUID,
    request: Request,
) -> Response:
    """Cancel and await the lifecycle active when this request is handled."""

    await get_retained_chat_run_manager(request).cancel_active(
        thread_id=thread_id,
        request_id=require_request_id(request),
    )
    # Stop deliberately exposes no race winner: canonical history answers whether
    # cancellation or the already-started durable assistant commit won.
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post(
    "/chat/threads/{thread_id}/messages/{assistant_message_id}/fork",
    response_model=ChatThreadRead,
    status_code=status.HTTP_201_CREATED,
    operation_id="forkChatThreadAtMessage",
)
async def fork_chat_thread_at_message(
    thread_id: UUID,
    assistant_message_id: UUID,
    payload: ChatForkRequest,
    request: Request,
    session: AsyncSession = Depends(get_session),
) -> ChatThreadRead:
    repository = ChatRepository(session)
    source_thread = await repository.get_thread_basic(thread_id)
    if source_thread is None:
        raise ThreadNotFoundError()
    source_project_id = source_thread.project_id
    await session.rollback()

    fork_service = ChatForkService(session, request)
    authority = get_chat_mutation_authority(request)
    manager = get_retained_chat_run_manager(request)
    async with manager.fence_fork_source(
        thread_id=thread_id,
        project_id=source_project_id,
    ):
        async with authority.local_chat_mutation():
            forked = await fork_service.fork_at_assistant_message(
                source_thread_id=thread_id,
                assistant_message_id=assistant_message_id,
                workspace_state=payload.workspace_state,
            )
            return _serialize_thread(
                forked.thread,
                preview=forked.thread.title,
                workspace_state=forked.workspace_state,
            )


async def _prepare_stream_run(
    *,
    session: AsyncSession,
    checkpoint_history: ChatCheckpointHistory,
    thread_id: UUID,
    payload: ChatStreamSubmitRequest | ChatStreamRegenerateRequest,
) -> PreparedChatRun:
    service = ChatRunService(session, checkpoint_history)
    if payload.trigger == "regenerate-message":
        return await service.prepare_regeneration_for_streaming_target(
            thread_id=thread_id,
            target_message_id=payload.message_id,
            payload=ChatRegenerateCommand(
                agent_runtime_override=payload.agent_runtime_override,
            ),
        )

    if payload.action is None:
        return await service.prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=_project_submit_stream_command(payload),
        )

    edit_request = _project_edit_stream_command(payload)
    return await service.prepare_edit_for_streaming(
        thread_id=thread_id,
        human_message_id=payload.action.target_message_id,
        payload=edit_request,
    )


def _project_submit_stream_command(
    payload: ChatStreamSubmitRequest,
) -> ChatSubmitCommand:
    return ChatSubmitCommand(
        message=payload.message.text,
        message_id=payload.message.id,
        selections=tuple(payload.selections),
        workspace_open_document_ids=tuple(payload.workspace_state.open_document_ids),
        workspace_active_document_id=payload.workspace_state.active_document_id,
        workspace_page_by_document_id=payload.workspace_state.page_by_document_id,
        agent_runtime_override=payload.agent_runtime_override,
    )


def _project_edit_stream_command(payload: ChatStreamSubmitRequest) -> ChatEditCommand:
    return ChatEditCommand(
        message=payload.message.text,
        workspace_open_document_ids=tuple(payload.workspace_state.open_document_ids),
        workspace_active_document_id=payload.workspace_state.active_document_id,
        workspace_page_by_document_id=payload.workspace_state.page_by_document_id,
        selection_intent=(
            ExplicitEditSelections(payload.selections)
            if "selections" in payload.model_fields_set
            else OmittedEditSelections()
        ),
        agent_runtime_override=payload.agent_runtime_override,
    )


async def _require_project(session: AsyncSession, project_id: UUID):
    project = await ProjectsRepository(session).get(project_id)
    if project is None:
        raise ProjectNotFoundError()
    return project


def _serialize_thread(
    thread: ChatThread,
    *,
    preview: str,
    workspace_state: ThreadWorkspaceState,
) -> ChatThreadRead:
    return ChatThreadRead(
        id=thread.id,
        project_id=thread.project_id,
        title=thread.title,
        preview=preview,
        workspaceState=_serialize_workspace_state(workspace_state),
        created_at=thread.created_at,
        updated_at=thread.updated_at,
    )


def _serialize_workspace_state(
    workspace_state: ThreadWorkspaceState,
) -> ChatThreadWorkspaceStateRead:
    return ChatThreadWorkspaceStateRead(
        schemaVersion=1,
        openDocumentIds=list(workspace_state.open_document_ids),
        activeDocumentId=workspace_state.active_document_id,
        pageByDocumentId=dict(workspace_state.page_by_document_id),
    )


def _serialize_public_message(
    message: Any,
    *,
    metadata_json: PublicChatMessageMetadata | None,
) -> ChatMessageRead:
    return ChatMessageRead(
        id=message.id,
        thread_id=message.thread_id,
        role=message.role,
        content=message.content,
        metadata_json=metadata_json,
        created_at=message.created_at,
        updated_at=message.updated_at,
    )
