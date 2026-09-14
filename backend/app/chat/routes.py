"""HTTP routes for chat threads, messages, and streaming run entry points."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Mapping, Sequence
from http import HTTPStatus
from typing import Annotated, Any, Literal, cast
from uuid import UUID

from fastapi import APIRouter, Depends, Header, Query, Request, Response, status
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from langchain_core.messages import AnyMessage
from starlette.responses import StreamingResponse

from app.api.dependencies import get_session
from app.chat.exceptions import ChatStreamCursorInvalidError, ThreadNotFoundError
from app.chat.forking import ChatForkService
from app.chat.models import ChatThread
from app.chat.message_parts import (
    message_parts_from_storage,
    validate_human_message_parts,
)
from app.chat.public_metadata import (
    project_public_chat_message_metadata,
    project_public_message_parts,
)
from app.chat.context.snapshot import (
    ChatContextUnavailable,
    estimated_snapshot_from_messages,
)
from app.chat.context.assistant_metadata import assistant_metadata_from_storage
from app.chat.agent.model_history_lowering import lower_model_history
from app.chat.repository import ChatRepository
from app.chat.runs.service import (
    CanonicalRunBaseKind,
    ChatCheckpointHistory,
    ChatRunService,
    PreparedChatRun,
)
from app.chat.runs.commands import (
    ChatEditCommand,
    ChatRegenerateCommand,
    ChatSubmitCommand,
)
from app.chat.runs.mutation import get_chat_mutation_authority
from app.chat.runs.execution import RetainedChatRunExecution
from app.chat.runs.retained import (
    RetainedChatRunCursorError,
    RetainedChatRunManager,
    get_retained_chat_run_manager,
)
from app.chat.agent.runtime import (
    get_pdf_chat_agent,
    get_pdf_chat_checkpoint_history,
)
from app.chat.agent.pdf_chat import PdfChatAgent
from app.chat.agent.runtime_config import (
    PDF_CHAT_CLEAN_ROOT_CHECKPOINT_ID,
    pdf_chat_turn_input_config,
)
from app.chat.runs.replacement import UnansweredRegenerationReplacementPlan
from app.chat.schemas import (
    ChatAssistantHistoryMessageRead,
    ChatForkRequest,
    ChatHistoryMessageRead,
    ChatHistoryPageRead,
    ChatHumanHistoryMessageRead,
    ChatStreamEditRequest,
    ChatStreamRegenerateRequest,
    ChatStreamRequest,
    ChatStreamSubmitRequest,
    ChatThreadCreate,
    ChatThreadObservation,
    ChatThreadDetailRead,
    ChatThreadSummaryRead,
    ChatThreadSearchResultRead,
    ChatThreadRenameRead,
    ChatThreadUpdate,
    ChatThreadWorkspaceStateRead,
    ChatContextReadRoot,
)
from app.chat.search import (
    CHAT_THREAD_SEARCH_DEFAULT_LIMIT,
    CHAT_THREAD_SEARCH_MAX_LIMIT,
    CHAT_THREAD_SEARCH_QUERY_MAX_CHARS,
    ChatThreadSearchService,
)
from app.chat.streaming.response import (
    ReaderStreamingResponse,
    stream_chat_run,
    ui_message_stream_headers,
    stream_headers,
)
from app.core.request_id import require_request_id
from app.observability.diagnostics import require_diagnostic_recorder
from app.chat.thread_workspace_state import (
    ThreadWorkspaceState,
)
from app.projects.exceptions import ProjectNotFoundError
from app.projects.repository import ProjectsRepository
from app.llm_registry.contracts import ProviderModelRef
from app.llm_registry.provenance import model_execution_ref_from_route
from app.llm_registry.route_authority import LlmTaskRouter
from app.llm_registry.task_routing import LlmTaskKind

router = APIRouter()
logger = logging.getLogger(__name__)

RESUMABLE_STREAM_ID_HEADER = "x-resumable-stream-id"
CHAT_HISTORY_DEFAULT_PAGE_SIZE = 50
CHAT_HISTORY_MAX_PAGE_SIZE = 100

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
        "description": "Unconsumed suffix of an active AI SDK UI Message Stream.",
        "content": {"text/event-stream": {}},
    },
    status.HTTP_204_NO_CONTENT: {
        "description": (
            "The addressed stream is expired, belongs to another thread, or was "
            "replaced by a newer run."
        ),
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
    "/chat/search/threads",
    response_model=list[ChatThreadSearchResultRead],
    operation_id="searchChatThreads",
)
async def search_chat_threads(
    q: str = Query(default="", max_length=CHAT_THREAD_SEARCH_QUERY_MAX_CHARS),
    project_id: UUID | None = Query(default=None),
    limit: int = Query(
        default=CHAT_THREAD_SEARCH_DEFAULT_LIMIT,
        ge=1,
        le=CHAT_THREAD_SEARCH_MAX_LIMIT,
    ),
    session: AsyncSession = Depends(get_session),
) -> list[ChatThreadSearchResultRead]:
    results = await ChatThreadSearchService(session).search(
        query=q,
        project_id=project_id,
        limit=limit,
    )
    return [
        ChatThreadSearchResultRead(
            thread_id=result.thread_id,
            project_id=result.project_id,
            project_name=result.project_name,
            title=result.title,
            updated_at=result.updated_at,
            winning_message_id=result.winning_message_id,
            winning_message_role=result.winning_message_role,
            winning_message_index=result.winning_message_index,
            excerpt=result.excerpt,
        )
        for result in results
    ]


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
            updated_at=thread.updated_at,
        )
        for thread in threads
    ]


@router.post(
    "/projects/{project_id}/chat/threads",
    response_model=ChatThreadDetailRead,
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
) -> ChatThreadDetailRead:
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

    # SQL deletion is authoritative. Cleanup occurs after the admission gate is
    # released and cannot roll back or change the successful response.
    try:
        await checkpoint_history.delete_thread(thread_id)
    except Exception:
        logger.warning(
            "Failed to delete LangGraph checkpoint history for chat thread %s "
            "after its SQL deletion.",
            thread_id,
        )


@router.get(
    "/chat/threads/{thread_id}",
    response_model=ChatThreadDetailRead,
    operation_id="getChatThread",
)
async def get_chat_thread(
    thread_id: UUID,
    session: AsyncSession = Depends(get_session),
) -> ChatThreadDetailRead:
    repository = ChatRepository(session)
    thread_read = await repository.get_thread_workspace_read(thread_id)
    if thread_read is None:
        raise ThreadNotFoundError()
    serialized_thread = _serialize_thread(
        thread_read.thread,
        workspace_state=thread_read.workspace_state,
    )
    return serialized_thread


@router.get(
    "/chat/threads/{thread_id}/messages",
    response_model=ChatHistoryPageRead,
    operation_id="listChatThreadMessages",
)
async def list_chat_thread_messages(
    thread_id: UUID,
    before: str | None = Query(default=None, min_length=1, max_length=512),
    limit: int = Query(
        default=CHAT_HISTORY_DEFAULT_PAGE_SIZE,
        ge=1,
        le=CHAT_HISTORY_MAX_PAGE_SIZE,
    ),
    session: AsyncSession = Depends(get_session),
) -> ChatHistoryPageRead:
    repository = ChatRepository(session)
    page = await repository.read_canonical_history_page(
        thread_id,
        before=before,
        limit=limit,
    )
    if page is None:
        raise ThreadNotFoundError()
    return ChatHistoryPageRead(
        canonical_revision=page.canonical_revision,
        messages=[_serialize_public_message(message) for message in page.messages],
        has_more=page.has_more,
        next_cursor=page.next_cursor,
    )


@router.get(
    "/chat/threads/{thread_id}/context",
    response_model=ChatContextReadRoot,
    operation_id="getChatThreadContext",
)
async def get_chat_thread_context(
    thread_id: UUID,
    request: Request,
    canonical_revision: int = Query(alias="canonicalRevision", ge=0),
    provider_slug: str = Query(alias="providerSlug", min_length=1, max_length=64),
    remote_model_id: str = Query(alias="remoteModelId", min_length=1, max_length=512),
    session: AsyncSession = Depends(get_session),
) -> ChatContextReadRoot:
    history = await ChatRepository(session).read_canonical_history(thread_id)
    if history is None:
        raise ThreadNotFoundError()
    if canonical_revision != history.canonical_revision:
        return ChatContextReadRoot(
            root=_context_unavailable(
                thread_id=thread_id,
                canonical_revision=canonical_revision,
                provider_slug=provider_slug,
                remote_model_id=remote_model_id,
                reason="stale_revision",
            )
        )
    if not history.messages:
        return ChatContextReadRoot(
            root=_context_unavailable(
                thread_id=thread_id,
                canonical_revision=canonical_revision,
                provider_slug=provider_slug,
                remote_model_id=remote_model_id,
                reason="empty_thread",
            )
        )
    canonical_tail = history.messages[-1]
    if canonical_tail.role.value != "ai":
        return ChatContextReadRoot(
            root=_context_unavailable(
                thread_id=thread_id,
                canonical_revision=canonical_revision,
                provider_slug=provider_slug,
                remote_model_id=remote_model_id,
                reason="accounting_unavailable",
            )
        )
    route = await LlmTaskRouter(session).resolve_context_model_ref(
        ProviderModelRef(provider_slug, remote_model_id),
        task_kind=LlmTaskKind.AGENT_CHAT,
        settings=request.app.state.settings,
    )
    if route.model_context is None:
        return ChatContextReadRoot(
            root=_context_unavailable(
                thread_id=thread_id,
                canonical_revision=canonical_revision,
                provider_slug=provider_slug,
                remote_model_id=remote_model_id,
                reason="context_limit_unavailable",
            )
        )
    agent = await get_pdf_chat_agent(request)
    context_tools = await agent.context_tools()
    checkpoint_history = await get_pdf_chat_checkpoint_history(request)
    checkpoint_ref = await checkpoint_history.resolve_canonical_head(
        thread_id=thread_id,
        assistant_message=canonical_tail,
    )
    messages = await checkpoint_history.model_messages_for_checkpoint(
        thread_id=thread_id,
        ref=checkpoint_ref,
    )
    stored_snapshot = assistant_metadata_from_storage(
        canonical_tail.metadata_json,
        message_id=canonical_tail.id,
    ).context_snapshot
    last_compaction = None
    if (
        stored_snapshot is not None
        and stored_snapshot.thread_id == thread_id
        and stored_snapshot.canonical_revision == canonical_revision
        and stored_snapshot.provider_slug == provider_slug
        and stored_snapshot.remote_model_id == remote_model_id
    ):
        last_compaction = stored_snapshot.last_compaction
    lowered = lower_model_history(
        cast(Sequence[AnyMessage], messages),
        target=model_execution_ref_from_route(
            route,
            thinking_enabled=request.app.state.settings.llm_thinking_enabled,
        ),
    )
    snapshot = estimated_snapshot_from_messages(
        thread_id=thread_id,
        canonical_revision=canonical_revision,
        route=route,
        messages=lowered,
        tools=context_tools,
        last_compaction=last_compaction,
    )
    if snapshot is None:
        return ChatContextReadRoot(
            root=_context_unavailable(
                thread_id=thread_id,
                canonical_revision=canonical_revision,
                provider_slug=provider_slug,
                remote_model_id=remote_model_id,
                reason="accounting_unavailable",
            )
        )
    return ChatContextReadRoot(root=snapshot)


def _context_unavailable(
    *,
    thread_id: UUID,
    canonical_revision: int,
    provider_slug: str,
    remote_model_id: str,
    reason: Literal[
        "empty_thread",
        "context_limit_unavailable",
        "accounting_unavailable",
        "stale_revision",
    ],
) -> ChatContextUnavailable:
    return ChatContextUnavailable(
        thread_id=thread_id,
        canonical_revision=canonical_revision,
        provider_slug=provider_slug,
        remote_model_id=remote_model_id,
        reason=reason,
    )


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
    session_factory = request.app.state.session_factory
    initial = await _sample_chat_thread_observation(
        manager=manager,
        session_factory=session_factory,
        thread_id=thread_id,
    )

    async def observations() -> AsyncIterator[str]:
        generation, observation = initial
        while True:
            yield f"data: {observation.model_dump_json()}\n\n"
            await manager.wait_for_observation_change(thread_id, generation)
            generation, observation = await _sample_chat_thread_observation(
                manager=manager,
                session_factory=session_factory,
                thread_id=thread_id,
            )

    return StreamingResponse(
        observations(),
        media_type="text/event-stream",
        headers=stream_headers(),
    )


async def _sample_chat_thread_observation(
    *,
    manager: RetainedChatRunManager,
    session_factory: async_sessionmaker[AsyncSession],
    thread_id: UUID,
) -> tuple[int, ChatThreadObservation]:
    """Read manager and SQL authority without emitting a torn idle snapshot."""

    while True:
        generation_before, running_before = await manager.observation_sample(thread_id)
        async with session_factory() as session:
            canonical_revision = await ChatRepository(session).get_canonical_revision(
                thread_id
            )
        if canonical_revision is None:
            raise ThreadNotFoundError()
        generation_after, running_after = await manager.observation_sample(thread_id)
        if generation_before == generation_after and running_before == running_after:
            return (
                generation_after,
                ChatThreadObservation(
                    canonical_revision=canonical_revision,
                    activity="running" if running_after else "idle",
                ),
            )


@router.patch(
    "/chat/threads/{thread_id}",
    response_model=ChatThreadRenameRead,
    operation_id="updateChatThread",
)
async def update_chat_thread(
    thread_id: UUID,
    payload: ChatThreadUpdate,
    request: Request,
    session: AsyncSession = Depends(get_session),
) -> ChatThreadRenameRead:
    async with get_chat_mutation_authority(request).local_chat_mutation():
        try:
            repository = ChatRepository(session)
            thread = await repository.update_thread(
                thread_id,
                title=payload.title,
            )
            receipt = ChatThreadRenameRead(
                id=thread.id,
                title=thread.title,
                updated_at=thread.updated_at,
            )
            await session.commit()
            return receipt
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
    checkpoint_history = await get_pdf_chat_checkpoint_history(request)
    agent = await get_pdf_chat_agent(request)
    diagnostic_recorder = require_diagnostic_recorder(request)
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
            agent=agent,
            thread_id=thread_id,
            payload=stream_request,
            settings=request.app.state.settings,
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
    cursor: int = Query(
        ge=0,
        description="Confirmed byte offset at a complete retained SSE event boundary.",
    ),
) -> Response:
    """Follow the exact active stream after one confirmed event boundary."""

    try:
        reader = await get_retained_chat_run_manager(request).resume(
            thread_id=thread_id,
            stream_id=stream_id,
            cursor=cursor,
            request_id=require_request_id(request),
        )
    except RetainedChatRunCursorError as exc:
        raise ChatStreamCursorInvalidError() from exc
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
    response_model=ChatThreadDetailRead,
    status_code=status.HTTP_201_CREATED,
    operation_id="forkChatThreadAtMessage",
)
async def fork_chat_thread_at_message(
    thread_id: UUID,
    assistant_message_id: UUID,
    payload: ChatForkRequest,
    request: Request,
    session: AsyncSession = Depends(get_session),
) -> ChatThreadDetailRead:
    repository = ChatRepository(session)
    source_thread = await repository.get_thread_basic(thread_id)
    if source_thread is None:
        raise ThreadNotFoundError()
    await session.rollback()

    fork_service = ChatForkService(session, request)
    authority = get_chat_mutation_authority(request)
    manager = get_retained_chat_run_manager(request)
    try:
        async with manager.stable_fork_source(
            thread_id=thread_id,
        ):
            async with authority.local_chat_mutation():
                forked = await fork_service.fork_at_assistant_message(
                    source_thread_id=thread_id,
                    assistant_message_id=assistant_message_id,
                    workspace_state=payload.workspace_state,
                )
                return _serialize_thread(
                    forked.thread,
                    workspace_state=forked.workspace_state,
                )
    except BaseException:
        target_thread_id = fork_service.failed_checkpoint_cleanup_target_id
        if target_thread_id is not None:
            try:
                checkpoint_history = await get_pdf_chat_checkpoint_history(request)
                await asyncio.shield(checkpoint_history.delete_thread(target_thread_id))
            except Exception:
                logger.warning(
                    "Failed to delete LangGraph checkpoint history for failed "
                    "chat Fork target %s after its SQL rollback.",
                    target_thread_id,
                )
        raise


async def _prepare_stream_run(
    *,
    session: AsyncSession,
    checkpoint_history: ChatCheckpointHistory,
    agent: PdfChatAgent,
    thread_id: UUID,
    payload: ChatStreamSubmitRequest
    | ChatStreamEditRequest
    | ChatStreamRegenerateRequest,
    settings,
) -> PreparedChatRun:
    service = ChatRunService(session, checkpoint_history, settings=settings)
    if payload.command == "regenerate":
        prepared = await service.prepare_regeneration_for_streaming_target(
            thread_id=thread_id,
            target_message_id=payload.target_message_id,
            payload=ChatRegenerateCommand(
                agent_runtime_override=payload.agent_runtime_override,
            ),
        )
    elif payload.command == "submit":
        prepared = await service.prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=_project_submit_stream_command(payload),
        )
    else:
        edit_request = _project_edit_stream_command(payload)
        prepared = await service.prepare_edit_for_streaming(
            thread_id=thread_id,
            human_message_id=payload.target_message_id,
            payload=edit_request,
        )

    if prepared.input_checkpoint_id is not None:
        return prepared

    base_checkpoint_id: str
    if prepared.canonical_base.kind is CanonicalRunBaseKind.EMPTY_THREAD:
        base_checkpoint_id = PDF_CHAT_CLEAN_ROOT_CHECKPOINT_ID
    elif prepared.canonical_base.kind is CanonicalRunBaseKind.CLEAN_ROOT:
        base_checkpoint_id = PDF_CHAT_CLEAN_ROOT_CHECKPOINT_ID
    else:
        checkpoint_ref = prepared.canonical_base.checkpoint_ref
        if checkpoint_ref is None:
            raise RuntimeError("Prepared canonical checkpoint reference is missing.")
        base_checkpoint_id = checkpoint_ref.checkpoint_id

    stored_config = await agent.aseed_turn_input(
        prepared.agent_input,
        pdf_chat_turn_input_config(
            str(thread_id),
            checkpoint_id=base_checkpoint_id,
            turn_id=str(prepared.turn_id),
            human_message_id=str(prepared.human_message_id),
        ),
    )
    configurable = stored_config.get("configurable")
    if not isinstance(configurable, Mapping):
        raise RuntimeError("Turn input checkpoint config is invalid.")
    checkpoint_id = configurable.get("checkpoint_id")
    if not isinstance(checkpoint_id, str) or not checkpoint_id.strip():
        raise RuntimeError("Turn input checkpoint id is invalid.")

    if payload.command == "submit" or isinstance(
        prepared.replacement_plan,
        UnansweredRegenerationReplacementPlan,
    ):
        await service.repository.set_human_input_checkpoint(
            thread_id=thread_id,
            human_message_id=prepared.human_message_id,
            turn_id=prepared.turn_id,
            checkpoint_id=checkpoint_id,
        )
    return prepared.with_input_checkpoint(checkpoint_id)


def _project_submit_stream_command(
    payload: ChatStreamSubmitRequest,
) -> ChatSubmitCommand:
    return ChatSubmitCommand(
        message=payload.text,
        selections=tuple(payload.selections),
        chat_annotations=tuple(payload.chat_annotations),
        workspace_open_document_ids=tuple(payload.workspace_state.open_document_ids),
        workspace_active_document_id=payload.workspace_state.active_document_id,
        workspace_page_by_document_id=payload.workspace_state.page_by_document_id,
        agent_runtime_override=payload.agent_runtime_override,
    )


def _project_edit_stream_command(payload: ChatStreamEditRequest) -> ChatEditCommand:
    return ChatEditCommand(
        message=payload.text,
        workspace_open_document_ids=tuple(payload.workspace_state.open_document_ids),
        workspace_active_document_id=payload.workspace_state.active_document_id,
        workspace_page_by_document_id=payload.workspace_state.page_by_document_id,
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
    workspace_state: ThreadWorkspaceState,
) -> ChatThreadDetailRead:
    return ChatThreadDetailRead(
        id=thread.id,
        project_id=thread.project_id,
        title=thread.title,
        workspaceState=_serialize_workspace_state(workspace_state),
        updated_at=thread.updated_at,
    )


def _serialize_workspace_state(
    workspace_state: ThreadWorkspaceState,
) -> ChatThreadWorkspaceStateRead:
    return ChatThreadWorkspaceStateRead(
        openDocumentIds=list(workspace_state.open_document_ids),
        activeDocumentId=workspace_state.active_document_id,
        pageByDocumentId=dict(workspace_state.page_by_document_id),
    )


def _serialize_public_message(
    message: Any,
) -> ChatHistoryMessageRead:
    part_document = message_parts_from_storage(
        message.parts_json,
        message_id=message.id,
    )
    parts = project_public_message_parts(part_document)
    metadata = project_public_chat_message_metadata(
        message_id=message.id,
        role=message.role,
        metadata=message.metadata_json,
    )
    if message.role.value == "human":
        validate_human_message_parts(part_document)
        values: dict[str, Any] = {
            "id": message.id,
            "role": "human",
            "parts": parts,
        }
        if message.turn_id is None:
            values["checkpoint_actions"] = "none"
        if metadata is not None and "selections" in metadata.model_fields_set:
            values["selections"] = metadata.selections
        if metadata is not None and "chat_annotations" in metadata.model_fields_set:
            values["chat_annotations"] = metadata.chat_annotations
        return ChatHumanHistoryMessageRead.model_construct(**values)

    values = {"id": message.id, "role": "ai", "parts": parts}
    if message.turn_id is None or message.metadata_json is None:
        values["checkpoint_actions"] = "none"
    elif metadata is not None and "checkpoint_actions" in metadata.model_fields_set:
        values["checkpoint_actions"] = metadata.checkpoint_actions
    if metadata is not None and "citation_context" in metadata.model_fields_set:
        values["citation_context"] = metadata.citation_context
    if (
        metadata is not None
        and "activity_segment_durations_ms" in metadata.model_fields_set
    ):
        values["activity_segment_durations_ms"] = metadata.activity_segment_durations_ms
    if metadata is not None and "context_snapshot" in metadata.model_fields_set:
        values["context_snapshot"] = metadata.context_snapshot
    return ChatAssistantHistoryMessageRead.model_construct(**values)
