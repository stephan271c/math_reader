"""HTTP routes for chat threads, messages, and streaming run entry points."""

from __future__ import annotations

import asyncio
from typing import Any
from uuid import UUID

from fastapi import APIRouter, Depends, Query, Request, status
from fastapi.responses import StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession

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
from app.chat.schemas import (
    ChatEditRequest,
    ChatMessageRead,
    ChatRerunRequest,
    ChatRunRequest,
    ChatThreadCreate,
    ChatThreadRead,
    ChatThreadUpdate,
    ChatThreadWorkspaceStateRead,
    ChatThreadWorkspaceStateUpdate,
)
from app.chat.streaming.controller import prepare_locked_stream_response
from app.chat.runs.turn_locks import get_thread_turn_lock_manager
from app.chat.thread_workspace_state import (
    ThreadWorkspaceState,
    empty_thread_workspace_state,
)
from app.projects.exceptions import ProjectNotFoundError
from app.projects.repository import ProjectsRepository

router = APIRouter()


# Streaming endpoints use SSE and acquire per-thread turn locks before the
# response body starts, so concurrent edits/reruns do not interleave turns.
STREAM_RESPONSE: dict[int | str, dict[str, Any]] = {
    status.HTTP_200_OK: {
        "description": "Server-sent chat events.",
        "content": {
            "text/event-stream": {
                "schema": {"type": "string"},
            },
        },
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
    await session.commit()
    return serialized_threads


@router.post(
    "/projects/{project_id}/chat/threads",
    response_model=ChatThreadRead,
    status_code=status.HTTP_201_CREATED,
    operation_id="createProjectChatThread",
)
async def create_project_chat_thread(
    project_id: UUID,
    payload: ChatThreadCreate,
    session: AsyncSession = Depends(get_session),
) -> ChatThreadRead:
    await _require_project(session, project_id)
    repository = ChatRepository(session)
    thread = await repository.create_thread(
        project_id=project_id,
        title=payload.title,
    )
    workspace_state = empty_thread_workspace_state()
    if payload.workspace_state is not None:
        workspace_state = await repository.update_thread_workspace_state(
            thread,
            open_document_ids=payload.workspace_state.open_document_ids,
            active_document_id=payload.workspace_state.active_document_id,
            page_by_document_id=payload.workspace_state.page_by_document_id,
        )

    serialized_thread = _serialize_thread(
        thread,
        preview=thread.title,
        workspace_state=workspace_state,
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
    turn_lock = await get_thread_turn_lock_manager(request).acquire_when_available(
        thread_id
    )
    try:
        await _require_project(session, project_id)
        repository = ChatRepository(session)
        thread = await repository.get_thread_basic(thread_id)
        if thread is None or UUID(str(thread.project_id)) != project_id:
            raise ThreadNotFoundError()
        await repository.delete_thread(thread)
        await session.commit()
    finally:
        await asyncio.shield(turn_lock.release())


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
    await session.commit()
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
    thread = await require_thread(repository, thread_id)
    thread = await repository.update_thread(
        thread,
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
    thread = await require_thread(repository, thread_id)
    workspace_state = await repository.update_thread_workspace_state(
        thread,
        open_document_ids=payload.open_document_ids,
        active_document_id=payload.active_document_id,
        page_by_document_id=payload.page_by_document_id,
    )
    await session.commit()
    return _serialize_workspace_state(workspace_state)


@router.post(
    "/chat/threads/{thread_id}/runs/stream",
    operation_id="streamChatRun",
    response_class=StreamingResponse,
    responses=STREAM_RESPONSE,
)
async def stream_chat_run(
    thread_id: UUID,
    payload: ChatRunRequest,
    request: Request,
    session: AsyncSession = Depends(get_session),
) -> StreamingResponse:
    service = ChatRunService(session, request)
    return await prepare_locked_stream_response(
        request=request,
        thread_id=thread_id,
        prepare=lambda: service.prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=payload,
        ),
    )


@router.post(
    "/chat/threads/{thread_id}/messages/{assistant_message_id}/rerun/stream",
    operation_id="rerunChatMessageStream",
    response_class=StreamingResponse,
    responses=STREAM_RESPONSE,
)
async def rerun_chat_message(
    thread_id: UUID,
    assistant_message_id: UUID,
    payload: ChatRerunRequest,
    request: Request,
    session: AsyncSession = Depends(get_session),
) -> StreamingResponse:
    service = ChatRunService(session, request)
    return await prepare_locked_stream_response(
        request=request,
        thread_id=thread_id,
        prepare=lambda: service.prepare_rerun_for_streaming(
            thread_id=thread_id,
            assistant_message_id=assistant_message_id,
            payload=payload,
        ),
    )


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
    turn_lock = await get_thread_turn_lock_manager(request).acquire_when_available(
        thread_id
    )
    try:
        forked = await ChatForkService(session, request).fork_at_assistant_message(
            source_thread_id=thread_id,
            assistant_message_id=assistant_message_id,
        )
        return _serialize_thread(
            forked.thread,
            preview=forked.thread.title,
            workspace_state=forked.workspace_state,
        )
    finally:
        await asyncio.shield(turn_lock.release())


@router.post(
    "/chat/threads/{thread_id}/messages/{human_message_id}/edit/stream",
    operation_id="editChatMessageStream",
    response_class=StreamingResponse,
    responses=STREAM_RESPONSE,
)
async def edit_chat_message(
    thread_id: UUID,
    human_message_id: UUID,
    payload: ChatEditRequest,
    request: Request,
    session: AsyncSession = Depends(get_session),
) -> StreamingResponse:
    service = ChatRunService(session, request)
    return await prepare_locked_stream_response(
        request=request,
        thread_id=thread_id,
        prepare=lambda: service.prepare_edit_for_streaming(
            thread_id=thread_id,
            human_message_id=human_message_id,
            payload=payload,
        ),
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
