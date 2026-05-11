from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator
from typing import Any
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import StreamingResponse
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, RemoveMessage, ToolMessage
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.dependencies import get_session
from app.db.session import get_session_factory
from app.chat.graph.checkpointer import generate_checkpointer
from app.chat.graph.pdf_chat import create_pdf_chat_agent
from app.chat.graph.types import PdfChatContext
from app.chat.models import ChatMessage, ChatThread
from app.chat.enums import ChatMessageRole
from app.chat.repository import ChatRepository
from app.projects.repository import ProjectsRepository
from app.chat.schemas import (
    ChatEditRequest,
    ChatMessageRead,
    ChatRerunRequest,
    ChatRunRequest,
    ChatThreadCreate,
    ChatThreadRead,
    ChatThreadUpdate,
)

router = APIRouter()
logger = logging.getLogger(__name__)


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
    threads = await ChatRepository(session).list_project_threads(project_id)
    return [_serialize_thread(thread) for thread in threads]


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
    await _validate_document_scope(session, project_id, payload.document_ids)
    thread = await ChatRepository(session).create_thread(
        project_id=project_id,
        title=payload.title,
        document_ids=payload.document_ids,
    )
    await session.commit()
    return _serialize_thread(thread)


@router.get(
    "/chat/threads/{thread_id}",
    response_model=ChatThreadRead,
    operation_id="getChatThread",
)
async def get_chat_thread(
    thread_id: UUID,
    session: AsyncSession = Depends(get_session),
) -> ChatThreadRead:
    thread = await _require_thread(session, thread_id)
    return _serialize_thread(thread)


@router.get(
    "/chat/threads/{thread_id}/messages",
    response_model=list[ChatMessageRead],
    operation_id="listChatThreadMessages",
)
async def list_chat_thread_messages(
    thread_id: UUID,
    session: AsyncSession = Depends(get_session),
) -> list[ChatMessageRead]:
    await _require_thread(session, thread_id)
    messages = await ChatRepository(session).list_messages(thread_id)
    return [ChatMessageRead.model_validate(message) for message in messages]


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

    human_message_id = payload.message_id or uuid4()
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
        "currentPdfName": payload.currentPdfName,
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
            graph_input={"messages": [HumanMessage(content=payload.message, id=str(human_message_id))]},
            title_text=payload.message,
            context=context,
        ),
        media_type="text/event-stream",
        headers=_stream_headers(),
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
    repository = ChatRepository(session)
    thread = await _require_thread(session, thread_id)
    messages = await repository.list_messages(thread_id)
    assistant_message = _require_latest_assistant_message(messages, assistant_message_id)
    human_message = _human_before_message(messages, assistant_message)
    if human_message is None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Cannot rerun a response without a preceding user message.",
        )

    project_id = UUID(str(thread.project_id))
    document_ids = payload.document_ids if payload.document_ids is not None else _thread_document_ids(thread)
    await _validate_document_scope(session, project_id, document_ids)
    if payload.document_ids is not None:
        thread.document_ids_json = [str(document_id) for document_id in document_ids]

    await repository.delete_messages([assistant_message])
    await session.commit()

    context = _context_from_payload(
        project_id=project_id,
        document_ids=document_ids,
        selection=_payload_selection_or_message_selection(payload, human_message),
        payload=payload,
    )
    await _prune_graph_after_human(
        request=request,
        thread_id=thread_id,
        human_message=human_message,
    )
    await session.close()

    return StreamingResponse(
        _stream_graph_response(
            request=request,
            thread_id=thread_id,
            human_message_id=UUID(str(human_message.id)),
            graph_input={"messages": []},
            title_text=human_message.content,
            context=context,
        ),
        media_type="text/event-stream",
        headers=_stream_headers(),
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
    repository = ChatRepository(session)
    thread = await _require_thread(session, thread_id)
    messages = await repository.list_messages(thread_id)
    human_message = _require_latest_human_message(messages, human_message_id)

    project_id = UUID(str(thread.project_id))
    document_ids = payload.document_ids if payload.document_ids is not None else _thread_document_ids(thread)
    await _validate_document_scope(session, project_id, document_ids)
    if payload.document_ids is not None:
        thread.document_ids_json = [str(document_id) for document_id in document_ids]
    if thread.title is None:
        thread.title = _default_thread_title(payload.message)

    next_metadata = _edited_message_metadata(payload, human_message)
    following_messages = _messages_after_message(messages, human_message)
    await repository.delete_messages(following_messages)
    human_message = await repository.update_message(
        human_message,
        content=payload.message,
        metadata_json=next_metadata,
    )
    await session.commit()

    context = _context_from_payload(
        project_id=project_id,
        document_ids=document_ids,
        selection=_message_selection(human_message),
        payload=payload,
    )
    await _prune_graph_after_human(
        request=request,
        thread_id=thread_id,
        human_message=human_message,
        replacement_text=payload.message,
    )
    await session.close()

    return StreamingResponse(
        _stream_graph_response(
            request=request,
            thread_id=thread_id,
            human_message_id=human_message_id,
            graph_input={"messages": []},
            title_text=payload.message,
            context=context,
        ),
        media_type="text/event-stream",
        headers=_stream_headers(),
    )


async def _stream_graph_response(
    *,
    request: Request,
    thread_id: UUID,
    human_message_id: UUID,
    graph_input: dict[str, Any],
    title_text: str,
    context: PdfChatContext,
) -> AsyncIterator[str]:
    graph = await _get_pdf_chat_graph(request)
    assistant_message_id = uuid4()
    emitted_text = ""
    text_part_id = f"text-{assistant_message_id}"
    text_started = False
    reasoning_part_id: str | None = None
    active_steps: dict[str, str] = {}
    active_tool_part_indexes: dict[str, int] = {}
    completed_steps: set[str] = set()
    persisted_ui_parts: list[dict[str, Any]] = []

    yield _ui_sse(
        {
            "type": "start",
            "messageId": str(assistant_message_id),
            "messageMetadata": {"backend_message_id": str(assistant_message_id)},
        }
    )

    try:
        async for chunk in graph.astream(
            graph_input,
            config={"configurable": {"thread_id": str(thread_id)}},
            context=context,
            stream_mode=["updates", "messages"],
            version="v2",
        ):
            stream_type, stream_data = _stream_part(chunk)
            if stream_type == "updates":
                async for event in _step_events_from_updates(
                    stream_data,
                    active_steps=active_steps,
                    active_tool_part_indexes=active_tool_part_indexes,
                    completed_steps=completed_steps,
                    persisted_ui_parts=persisted_ui_parts,
                ):
                    yield event
            elif stream_type == "messages":
                for content_part in _content_parts_from_message_stream_part(stream_data):
                    if content_part["type"] == "reasoning":
                        if reasoning_part_id is None:
                            reasoning_part_id = f"reasoning-{assistant_message_id}"
                            yield _ui_sse(
                                {"type": "reasoning-start", "id": reasoning_part_id}
                            )
                        yield _ui_sse(
                            {
                                "type": "reasoning-delta",
                                "id": reasoning_part_id,
                                "delta": content_part["text"],
                            }
                        )
                    elif content_part["type"] == "text":
                        if not text_started:
                            text_started = True
                            yield _ui_sse({"type": "text-start", "id": text_part_id})
                        emitted_text += content_part["text"]
                        yield _ui_sse(
                            {
                                "type": "text-delta",
                                "id": text_part_id,
                                "delta": content_part["text"],
                            }
                        )

        # Reasoning is live-only: do not persist private thinking text in message
        # content or metadata_json.ui_parts for historical rehydration.
        if reasoning_part_id is not None:
            yield _ui_sse({"type": "reasoning-end", "id": reasoning_part_id})
        if text_started:
            yield _ui_sse({"type": "text-end", "id": text_part_id})

        if text_started or persisted_ui_parts:
            session_factory = get_session_factory()
            async with session_factory() as session:
                await ChatRepository(session).create_message(
                    thread_id=thread_id,
                    role=ChatMessageRole.ai,
                    content=emitted_text,
                    message_id=assistant_message_id,
                    metadata_json={"ui_parts": persisted_ui_parts}
                    if persisted_ui_parts
                    else None,
                )
                thread = await session.get(ChatThread, thread_id)
                if thread is not None:
                    thread.title = thread.title or _default_thread_title(title_text)
                await session.commit()

            yield _ui_sse(
                {
                    "type": "message-metadata",
                    "messageMetadata": {"backend_message_id": str(assistant_message_id)},
                }
            )
        yield _ui_sse({"type": "finish", "finishReason": "stop"})
        yield _ui_done()
    except Exception as exc:
        logger.exception("PDF chat stream failed for thread %s", thread_id)
        for tool_call_id in active_steps:
            if tool_call_id not in completed_steps:
                completed_steps.add(tool_call_id)
                yield _ui_sse({"type": "finish-step"})
        yield _ui_sse({"type": "error", "errorText": str(exc)})
        yield _ui_sse({"type": "finish", "finishReason": "error"})
        yield _ui_done()


async def _get_pdf_chat_graph(request: Request):
    graph = getattr(request.app.state, "pdf_chat_graph", None)
    if graph is not None:
        return graph

    checkpointer_cm = generate_checkpointer()
    checkpointer = await checkpointer_cm.__aenter__()
    request.app.state.pdf_chat_checkpointer_cm = checkpointer_cm
    request.app.state.pdf_chat_graph = create_pdf_chat_agent(checkpointer=checkpointer)
    return request.app.state.pdf_chat_graph


def _stream_headers() -> dict[str, str]:
    return {
        "Cache-Control": "no-cache",
        "Connection": "keep-alive",
        "X-Accel-Buffering": "no",
        # AI SDK clients use this to select the UI Message Stream Protocol v1.
        "x-vercel-ai-ui-message-stream": "v1",
    }


def _context_from_payload(
    *,
    project_id: UUID,
    document_ids: list[UUID],
    selection: Any,
    payload: ChatRunRequest | ChatRerunRequest,
) -> PdfChatContext:
    return {
        "project_id": str(project_id),
        "document_ids": [str(document_id) for document_id in document_ids],
        "selection": selection,
        "currentPdfName": payload.currentPdfName,
        "agentModel": payload.agentModel,
        "agentApiKey": payload.agentApiKey,
        "agentProvider": payload.agentProvider,
        "agentBaseUrl": payload.agentBaseUrl,
        "agentReasoningEffort": payload.agentReasoningEffort,
    }


async def _prune_graph_after_human(
    *,
    request: Request,
    thread_id: UUID,
    human_message: ChatMessage,
    replacement_text: str | None = None,
) -> None:
    graph = await _get_pdf_chat_graph(request)
    config = {"configurable": {"thread_id": str(thread_id)}}
    state = await graph.aget_state(config)
    graph_messages = state.values.get("messages", []) if state.values else []
    target_id = str(human_message.id)
    updates: list[BaseMessage] = []
    found_target = False

    for message in graph_messages:
        message_id = getattr(message, "id", None)
        if message_id == target_id:
            found_target = True
            if replacement_text is not None:
                updates.append(HumanMessage(content=replacement_text, id=target_id))
            continue
        if found_target and message_id:
            updates.append(RemoveMessage(id=str(message_id)))

    if not found_target:
        logger.warning(
            "Chat graph state for thread %s did not contain human message %s; "
            "adding the message before rewritten run.",
            thread_id,
            human_message.id,
        )
        updates.append(
            HumanMessage(
                content=replacement_text if replacement_text is not None else human_message.content,
                id=target_id,
            )
        )

    if updates:
        await graph.aupdate_state(config, {"messages": updates})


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


def _require_latest_assistant_message(
    messages: list[ChatMessage],
    message_id: UUID,
) -> ChatMessage:
    if not messages or UUID(str(messages[-1].id)) != message_id:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Only the latest assistant response can be rerun.",
        )
    message = messages[-1]
    if message.role != ChatMessageRole.ai:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="The target message is not an assistant response.",
        )
    return message


def _require_latest_human_message(
    messages: list[ChatMessage],
    message_id: UUID,
) -> ChatMessage:
    target = next(
        (message for message in messages if UUID(str(message.id)) == message_id),
        None,
    )
    if target is None or target.role != ChatMessageRole.human:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="The target message is not a user message.",
        )
    latest_human = next(
        (message for message in reversed(messages) if message.role == ChatMessageRole.human),
        None,
    )
    if latest_human is None or UUID(str(latest_human.id)) != message_id:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Only the latest user message can be edited.",
        )
    return target


def _human_before_message(
    messages: list[ChatMessage],
    target: ChatMessage,
) -> ChatMessage | None:
    for message in reversed(messages[: messages.index(target)]):
        if message.role == ChatMessageRole.human:
            return message
    return None


def _messages_after_message(
    messages: list[ChatMessage],
    target: ChatMessage,
) -> list[ChatMessage]:
    try:
        index = messages.index(target)
    except ValueError:
        return []
    return messages[index + 1 :]


def _edited_message_metadata(
    payload: ChatEditRequest,
    human_message: ChatMessage,
) -> dict | None:
    if "selection" not in payload.model_fields_set:
        return human_message.metadata_json
    return {"selection": payload.selection} if payload.selection else None


def _payload_selection_or_message_selection(
    payload: ChatRerunRequest,
    human_message: ChatMessage,
) -> Any:
    if "selection" in payload.model_fields_set:
        return payload.selection
    return _message_selection(human_message)


def _message_selection(message: ChatMessage) -> Any:
    if not isinstance(message.metadata_json, dict):
        return None
    return message.metadata_json.get("selection")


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


# Manual implementation of the Vercel AI SDK UI Message Stream Protocol v1.
# Wire chunks and persisted UI parts do not always use the same names: for
# example, "start-step" streams as a chunk but persists as a "step-start" part,
# while tool chunks update a persisted "tool-{name}" UIMessage part.
def _ui_sse(data: dict[str, Any]) -> str:
    return f"data: {json.dumps(data)}\n\n"


def _ui_done() -> str:
    return "data: [DONE]\n\n"


def _stream_part(chunk: Any) -> tuple[str, Any]:
    if isinstance(chunk, dict) and "type" in chunk:
        return str(chunk["type"]), chunk.get("data")
    if isinstance(chunk, tuple) and len(chunk) == 2:
        return str(chunk[0]), chunk[1]
    return "", chunk


async def _step_events_from_updates(
    stream_data: Any,
    *,
    active_steps: dict[str, str],
    active_tool_part_indexes: dict[str, int],
    completed_steps: set[str],
    persisted_ui_parts: list[dict[str, Any]],
) -> AsyncIterator[str]:
    if not isinstance(stream_data, dict):
        return

    for node_update in stream_data.values():
        for message in _messages_from_update(node_update):
            if isinstance(message, AIMessage):
                for tool_call in message.tool_calls:
                    tool_call_id = str(tool_call.get("id") or tool_call.get("name") or uuid4())
                    if tool_call_id not in active_steps:
                        tool_name = str(tool_call.get("name", ""))
                        title = _tool_step_title(tool_name)
                        active_steps[tool_call_id] = title
                        persisted_ui_parts.append({"type": "step-start"})
                        yield _ui_sse({"type": "start-step"})
                        input_part = _tool_input_part(
                            tool_call_id,
                            tool_name,
                            tool_call.get("args"),
                            title,
                        )
                        tool_part = input_part["part"]
                        tool_part_index = len(persisted_ui_parts)
                        persisted_ui_parts.append(tool_part)
                        active_tool_part_indexes[tool_call_id] = tool_part_index
                        yield _ui_sse(input_part["chunk"])
            elif isinstance(message, ToolMessage):
                tool_call_id = str(message.tool_call_id)
                if tool_call_id not in completed_steps:
                    completed_steps.add(tool_call_id)
                    tool_part_index = active_tool_part_indexes.get(tool_call_id)
                    matching_part = (
                        persisted_ui_parts[tool_part_index]
                        if tool_part_index is not None
                        and 0 <= tool_part_index < len(persisted_ui_parts)
                        else None
                    )
                    output_chunk, updated_part = _tool_output_part(
                        tool_call_id,
                        message,
                        matching_part,
                    )
                    if tool_part_index is not None and updated_part is not None:
                        persisted_ui_parts[tool_part_index] = updated_part
                    yield _ui_sse(output_chunk)
                    yield _ui_sse({"type": "finish-step"})


def _messages_from_update(node_update: Any) -> list[BaseMessage]:
    if isinstance(node_update, BaseMessage):
        return [node_update]
    if not isinstance(node_update, dict):
        return []
    messages = node_update.get("messages", [])
    if isinstance(messages, BaseMessage):
        return [messages]
    if isinstance(messages, list):
        return [message for message in messages if isinstance(message, BaseMessage)]
    return []


def _content_parts_from_message_stream_part(stream_data: Any) -> list[dict[str, str]]:
    if not isinstance(stream_data, tuple | list) or not stream_data:
        return []
    message = stream_data[0]
    metadata = stream_data[1] if len(stream_data) > 1 else {}
    if isinstance(metadata, dict) and metadata.get("langgraph_node") != "agent":
        return []
    if not isinstance(message, BaseMessage):
        return []
    if _message_has_tool_calls(message):
        return []
    content_blocks = getattr(message, "content_blocks", None)
    if isinstance(content_blocks, list):
        parts = _content_blocks_to_ui_parts(content_blocks)
        if parts:
            return parts
    text = _content_to_text(message.content)
    return [{"type": "text", "text": text}] if text else []


def _content_blocks_to_ui_parts(content_blocks: list[Any]) -> list[dict[str, str]]:
    parts: list[dict[str, str]] = []
    for item in content_blocks:
        if isinstance(item, str):
            parts.append({"type": "text", "text": item})
            continue
        if not isinstance(item, dict):
            continue
        block_type = item.get("type")
        block = item
        if block_type == "non_standard" and isinstance(item.get("value"), dict):
            block = item["value"]
            block_type = block.get("type", block_type)
        text = block.get("text")
        if not isinstance(text, str):
            text = block.get("reasoning") if isinstance(block.get("reasoning"), str) else ""
        if not text:
            continue
        if block_type in {"reasoning", "thinking"}:
            parts.append({"type": "reasoning", "text": text})
        elif block_type == "text":
            parts.append({"type": "text", "text": text})
        else:
            logger.warning(
                "Unknown chat content block type %r; streaming it as text",
                block_type,
            )
            parts.append({"type": "text", "text": text})
    return parts


def _message_has_tool_calls(message: BaseMessage) -> bool:
    tool_calls = getattr(message, "tool_calls", None)
    if tool_calls:
        return True
    tool_call_chunks = getattr(message, "tool_call_chunks", None)
    if tool_call_chunks:
        return True
    return False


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


def _tool_input_part(
    tool_call_id: str,
    tool_name: str,
    args: Any,
    title: str,
) -> dict[str, Any]:
    """Return the AI SDK wire chunk and the persisted UIMessage tool part.

    The stream uses "tool-input-available" with toolName, while persisted
    UIMessage parts use "tool-{name}" with state for client rehydration.
    """
    tool_input = args if isinstance(args, dict) else {}
    chunk = {
        "type": "tool-input-available",
        "toolCallId": tool_call_id,
        "toolName": tool_name,
        "input": tool_input,
        "title": title,
    }
    part = {
        "type": f"tool-{tool_name}",
        "toolCallId": tool_call_id,
        "state": "input-available",
        "input": tool_input,
        "title": title,
    }
    return {"chunk": chunk, "part": part}


def _tool_output_part(
    tool_call_id: str,
    message: ToolMessage,
    matching_part: dict[str, Any] | None,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    output = _parse_tool_output(message.content)
    tool_status = getattr(message, "status", "success")
    if tool_status == "error":
        error_text = output if isinstance(output, str) else _content_to_text(message.content)
        updated_part = None
        if matching_part is not None:
            updated_part = {
                key: value for key, value in matching_part.items() if key != "output"
            }
            updated_part["state"] = "output-error"
            updated_part["errorText"] = error_text
        return (
            {
                "type": "tool-output-error",
                "toolCallId": tool_call_id,
                "errorText": error_text,
            },
            updated_part,
        )
    updated_part = None
    if matching_part is not None:
        updated_part = {
            key: value for key, value in matching_part.items() if key != "errorText"
        }
        updated_part["state"] = "output-available"
        updated_part["output"] = output
    return (
        {
            "type": "tool-output-available",
            "toolCallId": tool_call_id,
            "output": output,
        },
        updated_part,
    )


def _parse_tool_output(content: object) -> Any:
    if isinstance(content, str):
        try:
            return json.loads(content)
        except json.JSONDecodeError:
            return content
    return content


def _tool_step_title(tool_name: str) -> str:
    titles = {
        "retrieve_scoped_context": "Retrieving context",
        "get_document_context": "Reading document",
        "list_scoped_documents": "Listing documents",
    }
    return titles.get(tool_name, f"Using {tool_name.replace('_', ' ')}")
