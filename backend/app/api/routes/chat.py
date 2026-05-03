from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import StreamingResponse
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.dependencies import get_session
from app.db.session import get_session_factory
from app.langgraph.checkpointer import generate_checkpointer
from app.langgraph.pdf_chat import create_pdf_chat_agent
from app.langgraph.types import PdfChatContext
from app.models.chat import ChatThread
from app.models.enums import ChatMessageRole
from app.repositories.chat import ChatRepository
from app.repositories.projects import ProjectsRepository
from app.schemas.chat import (
    ChatMessageRead,
    ChatRunRequest,
    ChatThreadCreate,
    ChatThreadRead,
    ChatThreadUpdate,
)

router = APIRouter()
logger = logging.getLogger(__name__)


@router.get("/projects/{project_id}/chat/threads", response_model=list[ChatThreadRead])
async def list_project_chat_threads(
    project_id: UUID,
    session: AsyncSession = Depends(get_session),
) -> list[ChatThreadRead]:
    await _require_project(session, project_id)
    threads = await ChatRepository(session).list_project_threads(project_id)
    return [_serialize_thread(thread) for thread in threads]


@router.post(
    "/projects/{project_id}/chat/threads",
    response_model=ChatThreadRead,
    status_code=status.HTTP_201_CREATED,
)
async def create_project_chat_thread(
    project_id: UUID,
    payload: ChatThreadCreate,
    session: AsyncSession = Depends(get_session),
) -> ChatThreadRead:
    await _require_project(session, project_id)
    await _validate_document_scope(session, project_id, payload.document_ids)
    thread = await ChatRepository(session).create_thread(
        project_id=project_id,
        title=payload.title,
        document_ids=payload.document_ids,
    )
    await session.commit()
    return _serialize_thread(thread)


@router.get("/chat/threads/{thread_id}", response_model=ChatThreadRead)
async def get_chat_thread(
    thread_id: UUID,
    session: AsyncSession = Depends(get_session),
) -> ChatThreadRead:
    thread = await _require_thread(session, thread_id)
    return _serialize_thread(thread)


@router.get("/chat/threads/{thread_id}/messages", response_model=list[ChatMessageRead])
async def list_chat_thread_messages(
    thread_id: UUID,
    session: AsyncSession = Depends(get_session),
) -> list[ChatMessageRead]:
    await _require_thread(session, thread_id)
    messages = await ChatRepository(session).list_messages(thread_id)
    return [ChatMessageRead.model_validate(message) for message in messages]


@router.patch("/chat/threads/{thread_id}", response_model=ChatThreadRead)
async def update_chat_thread(
    thread_id: UUID,
    payload: ChatThreadUpdate,
    session: AsyncSession = Depends(get_session),
) -> ChatThreadRead:
    repository = ChatRepository(session)
    thread = await _require_thread(session, thread_id)
    if payload.document_ids is not None:
        await _validate_document_scope(
            session,
            UUID(str(thread.project_id)),
            payload.document_ids,
        )
    thread = await repository.update_thread(
        thread,
        title=payload.title,
        document_ids=payload.document_ids,
    )
    await session.commit()
    return _serialize_thread(thread)


@router.post("/chat/threads/{thread_id}/runs/stream")
async def stream_chat_run(
    thread_id: UUID,
    payload: ChatRunRequest,
    request: Request,
    session: AsyncSession = Depends(get_session),
) -> StreamingResponse:
    thread = await _require_thread(session, thread_id)
    project_id = UUID(str(thread.project_id))
    document_ids = payload.document_ids
    if document_ids is None:
        document_ids = _thread_document_ids(thread)
    await _validate_document_scope(session, project_id, document_ids)

    if payload.document_ids is not None:
        thread.document_ids_json = [str(document_id) for document_id in document_ids]
    if thread.title is None:
        thread.title = _default_thread_title(payload.message)

    human_message_id = uuid4()
    await ChatRepository(session).create_message(
        thread_id=thread_id,
        role=ChatMessageRole.human,
        content=payload.message,
        message_id=human_message_id,
        metadata_json={"selection": payload.selection} if payload.selection else None,
    )
    await session.commit()
    await session.close()

    context: PdfChatContext = {
        "project_id": str(project_id),
        "document_ids": [str(document_id) for document_id in document_ids],
        "selection": payload.selection,
        "agentModel": payload.agentModel,
        "agentApiKey": payload.agentApiKey,
        "agentProvider": payload.agentProvider,
        "agentBaseUrl": payload.agentBaseUrl,
        "agentReasoningEffort": payload.agentReasoningEffort,
    }

    return StreamingResponse(
        _stream_graph_response(
            request=request,
            thread_id=thread_id,
            human_message_id=human_message_id,
            user_text=payload.message,
            context=context,
        ),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


async def _stream_graph_response(
    *,
    request: Request,
    thread_id: UUID,
    human_message_id: UUID,
    user_text: str,
    context: PdfChatContext,
) -> AsyncIterator[str]:
    graph = await _get_pdf_chat_graph(request)
    assistant_message_id = uuid4()
    emitted_text = ""
    active_steps: dict[str, str] = {}
    completed_steps: set[str] = set()

    yield _sse("message_start", {"id": str(assistant_message_id)})

    try:
        async for chunk in graph.astream(
            {"messages": [HumanMessage(content=user_text, id=str(human_message_id))]},
            config={"configurable": {"thread_id": str(thread_id)}},
            context=context,
            stream_mode="values",
        ):
            messages = chunk.get("messages", []) if isinstance(chunk, dict) else []
            current_run_messages = _messages_after_human(messages, human_message_id)
            for message in current_run_messages:
                if isinstance(message, AIMessage):
                    for tool_call in message.tool_calls:
                        tool_call_id = str(tool_call.get("id") or tool_call.get("name") or uuid4())
                        if tool_call_id not in active_steps:
                            title = _tool_step_title(str(tool_call.get("name", "")))
                            active_steps[tool_call_id] = title
                            yield _sse("step_start", {"id": tool_call_id, "title": title})
                elif isinstance(message, ToolMessage):
                    tool_call_id = str(message.tool_call_id)
                    if tool_call_id not in completed_steps:
                        completed_steps.add(tool_call_id)
                        title = active_steps.get(tool_call_id, _tool_step_title(message.name or "tool"))
                        yield _sse("step_end", {"id": tool_call_id, "title": title})

            text = _latest_ai_text(current_run_messages)
            if text and len(text) > len(emitted_text):
                delta = text[len(emitted_text) :]
                emitted_text = text
                yield _sse("text_delta", {"delta": delta})

        session_factory = get_session_factory()
        async with session_factory() as session:
            await ChatRepository(session).create_message(
                thread_id=thread_id,
                role=ChatMessageRole.ai,
                content=emitted_text,
                message_id=assistant_message_id,
            )
            thread = await session.get(ChatThread, thread_id)
            if thread is not None:
                thread.title = thread.title or _default_thread_title(user_text)
            await session.commit()

        yield _sse(
            "message_end",
            {"id": str(assistant_message_id), "content": emitted_text},
        )
        yield _sse("done", {})
    except Exception as exc:
        logger.exception("PDF chat stream failed for thread %s", thread_id)
        yield _sse("error", {"message": str(exc)})
        yield _sse("done", {})


async def _get_pdf_chat_graph(request: Request):
    graph = getattr(request.app.state, "pdf_chat_graph", None)
    if graph is not None:
        return graph

    checkpointer_cm = generate_checkpointer()
    checkpointer = await checkpointer_cm.__aenter__()
    request.app.state.pdf_chat_checkpointer_cm = checkpointer_cm
    request.app.state.pdf_chat_graph = create_pdf_chat_agent(checkpointer=checkpointer)
    return request.app.state.pdf_chat_graph


async def _require_project(session: AsyncSession, project_id: UUID):
    project = await ProjectsRepository(session).get(project_id)
    if project is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Project not found.")
    return project


async def _require_thread(session: AsyncSession, thread_id: UUID) -> ChatThread:
    thread = await ChatRepository(session).get_thread(thread_id)
    if thread is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Thread not found.")
    return thread


async def _validate_document_scope(
    session: AsyncSession,
    project_id: UUID,
    document_ids: list[UUID],
) -> None:
    if not document_ids:
        return
    documents = await ProjectsRepository(session).list_documents(project_id)
    linked_document_ids = {document.id for document in documents}
    missing = [
        str(document_id)
        for document_id in document_ids
        if document_id not in linked_document_ids
    ]
    if missing:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Documents are not linked to the project: {', '.join(missing)}",
        )


def _serialize_thread(thread: ChatThread) -> ChatThreadRead:
    return ChatThreadRead(
        id=UUID(str(thread.id)),
        project_id=UUID(str(thread.project_id)),
        title=thread.title,
        document_ids=_thread_document_ids(thread),
        preview=_thread_preview(thread),
        created_at=thread.created_at,
        updated_at=thread.updated_at,
    )


def _thread_document_ids(thread: ChatThread) -> list[UUID]:
    return [UUID(str(document_id)) for document_id in (thread.document_ids_json or [])]


def _thread_preview(thread: ChatThread) -> str | None:
    if thread.title:
        return thread.title
    for message in thread.__dict__.get("messages", []):
        if message.role == ChatMessageRole.human and message.content:
            return _default_thread_title(message.content)
    return None


def _default_thread_title(text: str) -> str:
    title = " ".join(text.strip().split())
    return title[:80] if title else "New chat"


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def _messages_after_human(messages: list[BaseMessage], human_message_id: UUID) -> list[BaseMessage]:
    target_id = str(human_message_id)
    for index, message in enumerate(messages):
        if getattr(message, "id", None) == target_id:
            return messages[index + 1 :]
    return []


def _latest_ai_text(messages: list[BaseMessage]) -> str:
    for message in reversed(messages):
        if isinstance(message, AIMessage) and not message.tool_calls:
            return _content_to_text(message.content)
    return ""


def _content_to_text(content: object) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                text = item.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "".join(parts)
    return str(content) if content is not None else ""


def _tool_step_title(tool_name: str) -> str:
    titles = {
        "retrieve_scoped_context": "Retrieving context",
        "inspect_active_selection": "Inspecting selection",
        "get_document_context": "Reading document",
        "list_scoped_documents": "Listing documents",
    }
    return titles.get(tool_name, f"Using {tool_name.replace('_', ' ')}")
