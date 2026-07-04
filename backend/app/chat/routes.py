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
)
from app.chat.streaming.controller import prepare_locked_stream_response
from app.chat.runs.turn_locks import get_thread_turn_lock_manager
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
    thread_previews = await ChatRepository(session).list_project_thread_previews(
        project_id,
        offset=offset,
        limit=limit,
    )
    return [
        _serialize_thread(thread, preview=thread.title) for thread in thread_previews
    ]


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
    thread = await ChatRepository(session).create_thread(
        project_id=project_id,
        title=payload.title,
    )
    await session.commit()
    return _serialize_thread(thread, preview=thread.title)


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
    await _require_project(session, project_id)
    repository = ChatRepository(session)
    thread = await repository.get_thread_basic(thread_id)
    if thread is None or UUID(str(thread.project_id)) != project_id:
        raise ThreadNotFoundError()
    turn_lock = await get_thread_turn_lock_manager(request).acquire(thread_id)
    try:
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
    thread = await require_thread(repository, thread_id)
    return _serialize_thread(thread, preview=thread.title)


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
    await session.commit()
    return _serialize_thread(thread, preview=thread.title)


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
) -> ChatThreadRead:
    return ChatThreadRead(
        id=UUID(str(thread.id)),
        project_id=UUID(str(thread.project_id)),
        title=thread.title,
        preview=preview,
        created_at=thread.created_at,
        updated_at=thread.updated_at,
    )
