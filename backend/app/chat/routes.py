"""HTTP routes for chat threads, messages, and streaming run entry points."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncGenerator
from contextlib import aclosing
from http import HTTPStatus
from typing import Any
from uuid import UUID

from fastapi import APIRouter, Depends, Query, Request, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.dependencies import get_session
from app.chat.enums import ChatMessageRole
from app.chat.exceptions import ChatStreamRequestInvalidError, ThreadNotFoundError
from app.chat.forking import ChatForkService
from app.chat.models import ChatThread
from app.chat.repository import ChatRepository
from app.chat.runs.service import (
    ChatCheckpointHistory,
    ChatRunService,
    PreparedChatRun,
    require_thread,
)
from app.chat.runs.mutation import get_chat_mutation_authority
from app.chat.agent.runtime import (
    get_pdf_chat_agent,
    get_pdf_chat_checkpoint_history,
)
from app.chat.schemas import (
    ChatEditRequest,
    ChatForkRequest,
    ChatMessageRead,
    PublicChatMessageMetadata,
    ChatRegenerateRequest,
    ChatRunRequest,
    ChatStreamRequest,
    ChatThreadCreate,
    ChatThreadRead,
    ChatThreadUpdate,
    ChatThreadWorkspaceStateRead,
)
from app.chat.streaming.protocol import ErrorChunk, encode_ui_done, encode_ui_sse_chunk
from app.chat.streaming.response import (
    OwnedStreamingResponse,
    stream_chat_run,
    ui_message_stream_headers,
)
from app.core.request_id import require_request_id
from app.observability.app_state import require_observability_service
from app.chat.thread_workspace_state import (
    ThreadWorkspaceState,
)
from app.projects.exceptions import ProjectNotFoundError
from app.projects.repository import ProjectsRepository

router = APIRouter()
logger = logging.getLogger(__name__)


UI_MESSAGE_STREAM_RESPONSE: dict[int | str, dict[str, Any]] = {
    status.HTTP_200_OK: {
        "description": "AI SDK UI Message Stream.",
        "content": {"text/event-stream": {}},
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
    authority = get_chat_mutation_authority(request)
    async with authority.local_chat_mutation():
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
    async with authority.local_chat_mutation():
        try:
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
    response_model_exclude_none=True,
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
        _serialize_public_message(message)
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
    response_class=OwnedStreamingResponse,
    responses=UI_MESSAGE_STREAM_RESPONSE,
)
async def stream_chat_response(
    thread_id: UUID,
    payload: ChatStreamRequest,
    request: Request,
) -> OwnedStreamingResponse:
    """Execute one canonical chat generation for this response's lifetime."""

    if payload.id != thread_id:
        raise ChatStreamRequestInvalidError(
            "The request chat id does not match the route thread."
        )

    checkpoint_history = await get_pdf_chat_checkpoint_history(request)
    agent = await get_pdf_chat_agent(request)
    observability_service = require_observability_service(request)
    request_id = require_request_id(request)
    authority = get_chat_mutation_authority(request)

    async def prepare(preparation_session: AsyncSession) -> PreparedChatRun:
        return await _prepare_stream_run(
            session=preparation_session,
            checkpoint_history=checkpoint_history,
            thread_id=thread_id,
            payload=payload,
        )

    prepared = await authority.prepare_stream(
        thread_id=thread_id,
        prepare=prepare,
    )

    async def response_body() -> AsyncGenerator[str, None]:
        stream = stream_chat_run(
            agent=agent,
            observability_service=observability_service,
            request_id=request_id,
            prepared=prepared,
            checkpoint_history=checkpoint_history,
        )
        try:
            async with aclosing(stream):
                async for chunk in stream:
                    yield encode_ui_sse_chunk(chunk)
        except (asyncio.CancelledError, GeneratorExit):
            raise
        except Exception:
            logger.exception("Request-bound chat stream failed.")
            yield encode_ui_sse_chunk(
                ErrorChunk(errorText="The assistant response failed.")
            )
        yield encode_ui_done()

    return OwnedStreamingResponse(
        response_body(),
        media_type="text/event-stream",
        headers=ui_message_stream_headers(),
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
    payload: ChatForkRequest,
    request: Request,
    session: AsyncSession = Depends(get_session),
) -> ChatThreadRead:
    fork_service = ChatForkService(session, request)
    authority = get_chat_mutation_authority(request)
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
    payload: ChatStreamRequest,
) -> PreparedChatRun:
    service = ChatRunService(session, checkpoint_history)
    runtime_kwargs = {
        "agentModel": payload.agentModel,
        "agentApiKey": payload.agentApiKey,
        "agentProvider": payload.agentProvider,
        "agentBaseUrl": payload.agentBaseUrl,
        "agentReasoningEffort": payload.agentReasoningEffort,
    }
    if payload.trigger == "regenerate-message":
        if payload.message_id is None:
            raise RuntimeError("Validated regeneration target is missing.")
        return await service.prepare_regeneration_for_streaming_target(
            thread_id=thread_id,
            target_message_id=payload.message_id,
            payload=ChatRegenerateRequest.model_validate(runtime_kwargs),
        )

    submitted_message = payload.message
    workspace_state = payload.workspace_state
    if submitted_message is None or workspace_state is None:
        raise RuntimeError("Validated chat submission context is missing.")
    action = payload.action
    if action is None:
        return await service.prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=ChatRunRequest.model_validate(
                {
                    "message": submitted_message.text,
                    "message_id": submitted_message.id,
                    "selections": payload.selections,
                    "workspaceState": workspace_state,
                    **runtime_kwargs,
                }
            ),
        )

    edit_kwargs: dict[str, Any] = {
        "message": submitted_message.text,
        "workspaceState": workspace_state,
        **runtime_kwargs,
    }
    if "selections" in payload.model_fields_set:
        edit_kwargs["selections"] = payload.selections
    return await service.prepare_edit_for_streaming(
        thread_id=thread_id,
        human_message_id=action.target_message_id,
        payload=ChatEditRequest.model_validate(edit_kwargs),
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


def _serialize_public_message(message: Any) -> ChatMessageRead:
    raw_metadata = message.metadata_json
    public_metadata: PublicChatMessageMetadata | None = None
    if isinstance(raw_metadata, dict):
        allowed_keys = (
            ("selections",)
            if message.role == ChatMessageRole.human
            else ("ui_parts", "citation_context")
        )
        projected = {
            key: raw_metadata[key] for key in allowed_keys if key in raw_metadata
        }
        if projected:
            public_metadata = PublicChatMessageMetadata.model_validate(projected)

    return ChatMessageRead(
        id=message.id,
        thread_id=message.thread_id,
        role=message.role,
        content=message.content,
        metadata_json=public_metadata,
        created_at=message.created_at,
        updated_at=message.updated_at,
    )
