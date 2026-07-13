"""HTTP routes for chat threads, messages, and streaming run entry points."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from http import HTTPStatus
from typing import Any
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, Query, Request, status
from fastapi.responses import StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.types import Receive, Scope, Send

from app.api.dependencies import get_session
from app.chat.enums import ChatMessageRole
from app.chat.exceptions import ThreadNotFoundError
from app.chat.forking import ChatForkService
from app.chat.models import ChatThread
from app.chat.repository import ChatRepository
from app.chat.runs.service import (
    ChatRunService,
    require_thread,
)
from app.chat.runs.coordinator import (
    EditRunCommand,
    RegenerateRunCommand,
    RunAdmission,
    SubmitRunCommand,
    ThreadRunSubscription,
    get_thread_run_coordinator,
)
from app.chat.agent.runtime import (
    get_pdf_chat_agent,
    get_pdf_chat_checkpoint_history,
)
from app.chat.schemas import (
    ChatEditRequest,
    ChatMessageRead,
    ChatRegenerateRequest,
    ChatRunRequest,
    ChatRunAdmissionRead,
    ChatThreadRunEventRead,
    ChatThreadCreate,
    ChatThreadRead,
    ChatThreadUpdate,
    ChatThreadWorkspaceStateRead,
    ChatThreadWorkspaceStateUpdate,
)
from app.chat.streaming.response import execute_chat_run, stream_headers
from app.core.request_id import require_request_id
from app.db.session import get_session_factory
from app.observability.app_state import require_observability_service
from app.chat.thread_workspace_state import (
    ThreadWorkspaceState,
)
from app.projects.exceptions import ProjectNotFoundError
from app.projects.repository import ProjectsRepository

router = APIRouter()


class _ChatEventStreamingResponse(StreamingResponse):
    media_type = "text/event-stream"

    def __init__(
        self,
        content: AsyncIterator[str],
        *,
        subscription: ThreadRunSubscription,
        headers: dict[str, str],
    ) -> None:
        self._subscription = subscription
        super().__init__(content, media_type=self.media_type, headers=headers)

    async def __call__(
        self,
        scope: Scope,
        receive: Receive,
        send: Send,
    ) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            await self._subscription.close()


# Thread events use SSE; commands return stable admission identities separately.
STREAM_RESPONSE: dict[int | str, dict[str, Any]] = {
    status.HTTP_200_OK: {
        "description": "Server-sent chat events.",
        "model": ChatThreadRunEventRead,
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


@router.get(
    "/projects/{project_id}/chat/threads",
    response_model=list[ChatThreadRead],
    operation_id="listProjectChatThreads",
)
async def list_project_chat_threads(
    project_id: UUID,
    offset: int | None = Query(default=None, ge=0),
    limit: int | None = Query(default=None, ge=1, le=500),
    session: AsyncSession = Depends(get_session),
) -> list[ChatThreadRead]:
    await _require_project(session, project_id)
    repository = ChatRepository(session)
    thread_reads = await repository.list_project_thread_workspace_reads(
        project_id,
        offset=offset,
        limit=limit,
    )
    serialized_threads = [
        _serialize_thread(
            thread_read.thread,
            preview=thread_read.thread.title,
            workspace_state=thread_read.workspace_state,
        )
        for thread_read in thread_reads
    ]
    return serialized_threads


@router.put(
    "/projects/{project_id}/chat/threads/{thread_id}",
    response_model=ChatThreadRead,
    operation_id="ensureProjectChatThread",
)
async def ensure_project_chat_thread(
    project_id: UUID,
    thread_id: UUID,
    payload: ChatThreadCreate,
    request: Request,
    session: AsyncSession = Depends(get_session),
) -> ChatThreadRead:
    membership = await get_thread_run_coordinator(
        request
    ).acquire_project_membership_lease(project_id)
    try:
        repository = ChatRepository(session)
        workspace_state = payload.workspace_state
        thread_read = await repository.create_or_get_thread(
            thread_id=thread_id,
            project_id=project_id,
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
    finally:
        await asyncio.shield(membership.release())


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
    coordinator = get_thread_run_coordinator(request)
    membership = await coordinator.acquire_project_membership_lease(project_id)
    turn_lock = None
    try:
        turn_lock = await coordinator.acquire_mutation_lease(thread_id)
        await _require_project(session, project_id)
        repository = ChatRepository(session)
        thread = await repository.get_thread_basic(thread_id)
        if thread is None or UUID(str(thread.project_id)) != project_id:
            raise ThreadNotFoundError()
        await repository.delete_thread(thread)
        await coordinator.commit_then_evict(
            commit=session.commit,
            leases=(turn_lock,),
        )
    except BaseException:
        await asyncio.shield(session.rollback())
        raise
    finally:
        if turn_lock is not None:
            await asyncio.shield(turn_lock.release())
        await asyncio.shield(membership.release())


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
)
async def list_chat_thread_messages(
    thread_id: UUID,
    session: AsyncSession = Depends(get_session),
) -> list[ChatMessageRead]:
    repository = ChatRepository(session)
    await require_thread(repository, thread_id)
    messages = await repository.list_messages(thread_id)
    # Generated context is persisted beside visible messages for replay, but it
    # is an internal prompt input rather than public chat history.
    return [
        ChatMessageRead.model_validate(message)
        for message in messages
        if message.role != ChatMessageRole.context
    ]


@router.patch(
    "/chat/threads/{thread_id}",
    response_model=ChatThreadRead,
    operation_id="updateChatThread",
)
async def update_chat_thread(
    thread_id: UUID,
    payload: ChatThreadUpdate,
    session: AsyncSession = Depends(get_session),
) -> ChatThreadRead:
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


@router.patch(
    "/chat/threads/{thread_id}/workspace-state",
    response_model=ChatThreadWorkspaceStateRead,
    operation_id="updateChatThreadWorkspaceState",
)
async def update_chat_thread_workspace_state(
    thread_id: UUID,
    payload: ChatThreadWorkspaceStateUpdate,
    session: AsyncSession = Depends(get_session),
) -> ChatThreadWorkspaceStateRead:
    repository = ChatRepository(session)
    workspace_state = await repository.update_thread_workspace_state(
        thread_id,
        open_document_ids=payload.open_document_ids,
        active_document_id=payload.active_document_id,
        page_by_document_id=payload.page_by_document_id,
    )
    await session.commit()
    return _serialize_workspace_state(workspace_state)


@router.post(
    "/chat/threads/{thread_id}/runs",
    operation_id="startChatRun",
    response_model=ChatRunAdmissionRead,
    status_code=status.HTTP_202_ACCEPTED,
)
async def start_chat_run(
    thread_id: UUID,
    payload: ChatRunRequest,
    request: Request,
) -> ChatRunAdmissionRead:
    human_message_id = payload.message_id or uuid4()
    payload = payload.model_copy(update={"message_id": human_message_id})
    admission = await _admit_run(
        request=request,
        thread_id=thread_id,
        command=SubmitRunCommand(human_message_id=human_message_id),
        prepare=lambda preparation_session, checkpoint_history: ChatRunService(
            preparation_session, checkpoint_history
        ).prepare_new_run_for_streaming(thread_id=thread_id, payload=payload),
    )
    return _admission(admission)


@router.post(
    "/chat/threads/{thread_id}/messages/{human_message_id}/regenerate",
    operation_id="regenerateChatResponse",
    response_model=ChatRunAdmissionRead,
    status_code=status.HTTP_202_ACCEPTED,
)
async def regenerate_chat_response(
    thread_id: UUID,
    human_message_id: UUID,
    payload: ChatRegenerateRequest,
    request: Request,
) -> ChatRunAdmissionRead:
    admission = await _admit_run(
        request=request,
        thread_id=thread_id,
        command=RegenerateRunCommand(
            human_message_id=human_message_id,
            expected_assistant_message_id=payload.expected_assistant_message_id,
        ),
        prepare=lambda preparation_session, checkpoint_history: ChatRunService(
            preparation_session, checkpoint_history
        ).prepare_regeneration(
            thread_id=thread_id,
            human_message_id=human_message_id,
            payload=payload,
        ),
    )
    return _admission(admission)


@router.post(
    "/chat/threads/{thread_id}/messages/{assistant_message_id}/fork",
    response_model=ChatThreadRead,
    status_code=status.HTTP_201_CREATED,
    operation_id="forkChatThreadAtMessage",
)
async def fork_chat_thread_at_message(
    thread_id: UUID,
    assistant_message_id: UUID,
    request: Request,
    session: AsyncSession = Depends(get_session),
) -> ChatThreadRead:
    fork_service = ChatForkService(session, request)
    project_id = await fork_service.require_persisted_assistant_target(
        source_thread_id=thread_id,
        assistant_message_id=assistant_message_id,
    )
    # Release the preflight read transaction before waiting behind an unrelated
    # source-thread run. The target is loaded and fully revalidated under lease.
    await session.rollback()
    coordinator = get_thread_run_coordinator(request)
    membership = await coordinator.acquire_project_membership_lease(project_id)
    try:
        turn_lock = await coordinator.acquire_mutation_lease(thread_id)
        try:
            forked = await fork_service.fork_at_assistant_message(
                source_thread_id=thread_id,
                assistant_message_id=assistant_message_id,
                project_id=project_id,
            )
            return _serialize_thread(
                forked.thread,
                preview=forked.thread.title,
                workspace_state=forked.workspace_state,
            )
        finally:
            await asyncio.shield(turn_lock.release())
    finally:
        await asyncio.shield(membership.release())


@router.post(
    "/chat/threads/{thread_id}/messages/{human_message_id}/edit",
    operation_id="editChatMessage",
    response_model=ChatRunAdmissionRead,
    status_code=status.HTTP_202_ACCEPTED,
)
async def edit_chat_message(
    thread_id: UUID,
    human_message_id: UUID,
    payload: ChatEditRequest,
    request: Request,
) -> ChatRunAdmissionRead:
    admission = await _admit_run(
        request=request,
        thread_id=thread_id,
        command=EditRunCommand(human_message_id=human_message_id),
        prepare=lambda preparation_session, checkpoint_history: ChatRunService(
            preparation_session, checkpoint_history
        ).prepare_edit_for_streaming(
            thread_id=thread_id,
            human_message_id=human_message_id,
            payload=payload,
        ),
    )
    return _admission(admission)


@router.delete(
    "/chat/threads/{thread_id}/runs/current",
    operation_id="stopCurrentChatRun",
    status_code=status.HTTP_204_NO_CONTENT,
)
async def stop_current_chat_run(thread_id: UUID, request: Request) -> None:
    await get_thread_run_coordinator(request).stop(thread_id)


@router.get(
    "/chat/threads/{thread_id}/events",
    operation_id="observeChatThreadEvents",
    status_code=status.HTTP_200_OK,
    response_class=_ChatEventStreamingResponse,
    responses=STREAM_RESPONSE,
)
async def observe_chat_thread_events(
    thread_id: UUID,
    request: Request,
) -> StreamingResponse:
    async with get_session_factory()() as session:
        await require_thread(ChatRepository(session), thread_id)
    checkpoint_history = await get_pdf_chat_checkpoint_history(request)
    eligibility_loader = _eligibility_loader(thread_id, checkpoint_history)
    subscription = await get_thread_run_coordinator(request).subscribe(
        thread_id,
        eligibility_loader,
    )

    async def event_body() -> AsyncIterator[str]:
        async with subscription:
            async for event in subscription.events():
                payload = event.model_dump_json(by_alias=True, exclude_none=True)
                yield f"event: {event.type}\ndata: {payload}\n\n"

    return _ChatEventStreamingResponse(
        event_body(),
        subscription=subscription,
        headers=stream_headers(),
    )


async def _admit_run(
    *,
    request: Request,
    thread_id: UUID,
    command,
    prepare,
):
    agent = await get_pdf_chat_agent(request)
    observability_service = require_observability_service(request)
    request_id = require_request_id(request)
    checkpoint_history = await get_pdf_chat_checkpoint_history(request)
    coordinator = get_thread_run_coordinator(request)

    async def prepare_with_dependencies(preparation_session):
        return await prepare(preparation_session, checkpoint_history)

    async def execute(prepared, publish, reserve_commit, committed) -> None:
        await execute_chat_run(
            agent=agent,
            observability_service=observability_service,
            request_id=request_id,
            prepared=prepared,
            publish=publish,
            reserve_commit=reserve_commit,
            committed=committed,
            checkpoint_history=checkpoint_history,
        )

    return await coordinator.admit(
        thread_id=thread_id,
        command=command,
        prepare=prepare_with_dependencies,
        execute=execute,
        eligibility_loader=_eligibility_loader(thread_id, checkpoint_history),
    )


def _eligibility_loader(thread_id: UUID, checkpoint_history):
    async def load():
        async with get_session_factory()() as eligibility_session:
            return await ChatRunService(
                eligibility_session,
                checkpoint_history,
            ).regeneration_availability(thread_id=thread_id)

    return load


def _admission(admission: RunAdmission) -> ChatRunAdmissionRead:
    return ChatRunAdmissionRead(
        threadId=admission.thread_id,
        humanMessageId=admission.human_message_id,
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
        id=UUID(str(thread.id)),
        project_id=UUID(str(thread.project_id)),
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
