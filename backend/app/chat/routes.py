from __future__ import annotations

import asyncio
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.dependencies import get_session
from app.chat.enums import ChatMessageRole
from app.chat.models import ChatThread
from app.chat.repository import ChatRepository
from app.chat.run_service import (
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
from app.chat.streaming import stream_chat_response, stream_headers
from app.chat.turn_locks import get_thread_turn_lock_manager
from app.projects.repository import ProjectsRepository

router = APIRouter()


STREAM_RESPONSE = {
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
    session: AsyncSession = Depends(get_session),
) -> list[ChatThreadRead]:
    await _require_project(session, project_id)
    thread_previews = await ChatRepository(session).list_project_thread_previews(
        project_id
    )
    return [
        _serialize_thread(item.thread, preview=item.preview) for item in thread_previews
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
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Thread not found.",
        )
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
    return _serialize_thread(
        thread,
        preview=await repository.resolve_thread_preview(thread),
    )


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
    return _serialize_thread(
        thread,
        preview=await repository.resolve_thread_preview(thread),
    )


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
    turn_lock = await get_thread_turn_lock_manager(request).acquire(thread_id)
    try:
        prepared = await ChatRunService(session, request).prepare_new_run(
            thread_id=thread_id,
            payload=payload,
        )
    except Exception:
        await asyncio.shield(turn_lock.release())
        raise
    return StreamingResponse(
        stream_chat_response(request=request, prepared=prepared, turn_lock=turn_lock),
        media_type="text/event-stream",
        headers=stream_headers(),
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
    turn_lock = await get_thread_turn_lock_manager(request).acquire(thread_id)
    try:
        prepared = await ChatRunService(session, request).prepare_rerun(
            thread_id=thread_id,
            assistant_message_id=assistant_message_id,
            payload=payload,
        )
    except Exception:
        await asyncio.shield(turn_lock.release())
        raise
    return StreamingResponse(
        stream_chat_response(request=request, prepared=prepared, turn_lock=turn_lock),
        media_type="text/event-stream",
        headers=stream_headers(),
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
    turn_lock = await get_thread_turn_lock_manager(request).acquire(thread_id)
    try:
        prepared = await ChatRunService(session, request).prepare_edit(
            thread_id=thread_id,
            human_message_id=human_message_id,
            payload=payload,
        )
    except Exception:
        await asyncio.shield(turn_lock.release())
        raise
    return StreamingResponse(
        stream_chat_response(request=request, prepared=prepared, turn_lock=turn_lock),
        media_type="text/event-stream",
        headers=stream_headers(),
    )


async def _require_project(session: AsyncSession, project_id: UUID):
    project = await ProjectsRepository(session).get(project_id)
    if project is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Project not found.",
        )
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
