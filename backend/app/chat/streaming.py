from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any
from uuid import UUID, uuid4

from fastapi import Request
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage

from app.chat.enums import ChatMessageRole
from app.chat.graph.runtime import get_pdf_chat_graph
from app.chat.models import ChatThread
from app.chat.repository import ChatRepository
from app.chat.run_service import PreparedChatRun, default_thread_title
from app.db.session import get_session_factory

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class _PersistedUiParts:
    parts: list[dict[str, Any]] = field(default_factory=list)
    tool_part_indexes: dict[str, int] = field(default_factory=dict)

    def add_tool_input(
        self,
        *,
        tool_call_id: str,
        tool_name: str,
        tool_input: dict[str, Any],
        title: str,
    ) -> None:
        self.parts.append({"type": "step-start"})
        tool_part_index = len(self.parts)
        self.parts.append(
            _persisted_tool_input_part(
                tool_call_id=tool_call_id,
                tool_name=tool_name,
                tool_input=tool_input,
                title=title,
            )
        )
        self.tool_part_indexes[tool_call_id] = tool_part_index

    def apply_tool_output(self, tool_call_id: str, message: ToolMessage) -> None:
        tool_part_index = self.tool_part_indexes.get(tool_call_id)
        matching_part = (
            self.parts[tool_part_index]
            if tool_part_index is not None and 0 <= tool_part_index < len(self.parts)
            else None
        )
        updated_part = _persisted_tool_output_part(message, matching_part)
        if tool_part_index is not None and updated_part is not None:
            self.parts[tool_part_index] = updated_part


@dataclass(slots=True)
class _AssistantStreamState:
    assistant_message_id: UUID = field(default_factory=uuid4)
    emitted_text: str = ""
    text_started: bool = False
    reasoning_part_id: str | None = None
    active_steps: dict[str, str] = field(default_factory=dict)
    completed_steps: set[str] = field(default_factory=set)
    persisted_ui_parts: _PersistedUiParts = field(default_factory=_PersistedUiParts)

    @property
    def text_part_id(self) -> str:
        return f"text-{self.assistant_message_id}"

    def append_text(self, text: str) -> None:
        self.text_started = True
        self.emitted_text += text


def stream_headers() -> dict[str, str]:
    return {
        "Cache-Control": "no-cache",
        "Connection": "keep-alive",
        "X-Accel-Buffering": "no",
        # AI SDK clients use this to select the UI Message Stream Protocol v1.
        "x-vercel-ai-ui-message-stream": "v1",
    }


async def stream_chat_response(
    *,
    request: Request,
    prepared: PreparedChatRun,
) -> AsyncIterator[str]:
    """Route-facing chat stream boundary for SSE generation."""
    async for event in _stream_graph_response(
        request=request,
        prepared=prepared,
    ):
        yield event


async def _stream_graph_response(
    *,
    request: Request,
    prepared: PreparedChatRun,
) -> AsyncIterator[str]:
    graph = await get_pdf_chat_graph(request)
    thread_id = prepared.thread_id
    state = _AssistantStreamState()

    yield _ui_sse(
        {
            "type": "start",
            "messageId": str(state.assistant_message_id),
            "messageMetadata": {"backend_message_id": str(state.assistant_message_id)},
        }
    )

    try:
        async for chunk in graph.astream(
            prepared.graph_input,
            config={"configurable": {"thread_id": str(thread_id)}},
            context=prepared.context,
            stream_mode=["updates", "messages"],
            version="v2",
        ):
            stream_type, stream_data = _stream_part(chunk)
            if stream_type == "updates":
                for event in _handle_update_chunk(stream_data, state):
                    yield event
            elif stream_type == "messages":
                for event in _handle_message_chunk(stream_data, state):
                    yield event

        # Reasoning is live-only: do not persist private thinking text in message
        # content or metadata_json.ui_parts for historical rehydration.
        if state.reasoning_part_id is not None:
            yield _ui_sse({"type": "reasoning-end", "id": state.reasoning_part_id})
        if state.text_started:
            yield _ui_sse({"type": "text-end", "id": state.text_part_id})

        if state.text_started or state.persisted_ui_parts.parts:
            await _persist_assistant_message(
                thread_id=thread_id,
                assistant_message_id=state.assistant_message_id,
                emitted_text=state.emitted_text,
                persisted_ui_parts=state.persisted_ui_parts.parts,
                title_text=prepared.title_text,
            )

            yield _ui_sse(
                {
                    "type": "message-metadata",
                    "messageMetadata": {
                        "backend_message_id": str(state.assistant_message_id)
                    },
                }
            )
        yield _ui_sse({"type": "finish", "finishReason": "stop"})
        yield _ui_done()
    except Exception as exc:
        logger.exception("PDF chat stream failed for thread %s", thread_id)
        for tool_call_id in state.active_steps:
            if tool_call_id not in state.completed_steps:
                state.completed_steps.add(tool_call_id)
                yield _ui_sse({"type": "finish-step"})
        yield _ui_sse({"type": "error", "errorText": str(exc)})
        yield _ui_sse({"type": "finish", "finishReason": "error"})
        yield _ui_done()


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


def _handle_update_chunk(
    stream_data: Any,
    state: _AssistantStreamState,
) -> list[str]:
    if not isinstance(stream_data, dict):
        return []

    events: list[str] = []
    for node_update in stream_data.values():
        for message in _messages_from_update(node_update):
            if isinstance(message, AIMessage):
                events.extend(_handle_ai_update_message(message, state))
            elif isinstance(message, ToolMessage):
                events.extend(_handle_tool_update_message(message, state))
    return events


def _handle_ai_update_message(
    message: AIMessage,
    state: _AssistantStreamState,
) -> list[str]:
    events: list[str] = []
    for tool_call in message.tool_calls:
        tool_call_id = str(tool_call.get("id") or tool_call.get("name") or uuid4())
        if tool_call_id in state.active_steps:
            continue
        tool_name = str(tool_call.get("name", ""))
        title = _tool_step_title(tool_name)
        tool_input = _tool_input_from_args(tool_call.get("args"))

        state.active_steps[tool_call_id] = title
        state.persisted_ui_parts.add_tool_input(
            tool_call_id=tool_call_id,
            tool_name=tool_name,
            tool_input=tool_input,
            title=title,
        )
        events.append(_ui_sse({"type": "start-step"}))
        events.append(
            _ui_sse(
                _stream_tool_input_chunk(
                    tool_call_id=tool_call_id,
                    tool_name=tool_name,
                    tool_input=tool_input,
                    title=title,
                )
            )
        )
    return events


def _handle_tool_update_message(
    message: ToolMessage,
    state: _AssistantStreamState,
) -> list[str]:
    tool_call_id = str(message.tool_call_id)
    if tool_call_id in state.completed_steps:
        return []

    state.completed_steps.add(tool_call_id)
    state.persisted_ui_parts.apply_tool_output(tool_call_id, message)
    return [
        _ui_sse(_stream_tool_output_chunk(tool_call_id, message)),
        _ui_sse({"type": "finish-step"}),
    ]


def _handle_message_chunk(
    stream_data: Any,
    state: _AssistantStreamState,
) -> list[str]:
    events: list[str] = []
    for content_part in _content_parts_from_message_stream_part(stream_data):
        if content_part["type"] == "reasoning":
            if state.reasoning_part_id is None:
                state.reasoning_part_id = f"reasoning-{state.assistant_message_id}"
                events.append(
                    _ui_sse({"type": "reasoning-start", "id": state.reasoning_part_id})
                )
            events.append(
                _ui_sse(
                    {
                        "type": "reasoning-delta",
                        "id": state.reasoning_part_id,
                        "delta": content_part["text"],
                    }
                )
            )
        elif content_part["type"] == "text":
            if not state.text_started:
                events.append(_ui_sse({"type": "text-start", "id": state.text_part_id}))
            state.append_text(content_part["text"])
            events.append(
                _ui_sse(
                    {
                        "type": "text-delta",
                        "id": state.text_part_id,
                        "delta": content_part["text"],
                    }
                )
            )
    return events


async def _step_events_from_updates(
    stream_data: Any,
    *,
    active_steps: dict[str, str],
    active_tool_part_indexes: dict[str, int],
    completed_steps: set[str],
    persisted_ui_parts: list[dict[str, Any]],
) -> AsyncIterator[str]:
    state = _AssistantStreamState(
        active_steps=active_steps,
        completed_steps=completed_steps,
        persisted_ui_parts=_PersistedUiParts(
            parts=persisted_ui_parts,
            tool_part_indexes=active_tool_part_indexes,
        ),
    )
    for event in _handle_update_chunk(stream_data, state):
        yield event


async def _persist_assistant_message(
    *,
    thread_id: UUID,
    assistant_message_id: UUID,
    emitted_text: str,
    persisted_ui_parts: list[dict[str, Any]],
    title_text: str,
) -> None:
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
            thread.title = thread.title or default_thread_title(title_text)
        await session.commit()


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
            text = (
                block.get("reasoning")
                if isinstance(block.get("reasoning"), str)
                else ""
            )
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


def _tool_input_from_args(args: Any) -> dict[str, Any]:
    return args if isinstance(args, dict) else {}


def _stream_tool_input_chunk(
    *,
    tool_call_id: str,
    tool_name: str,
    tool_input: dict[str, Any],
    title: str,
) -> dict[str, Any]:
    return {
        "type": "tool-input-available",
        "toolCallId": tool_call_id,
        "toolName": tool_name,
        "input": tool_input,
        "title": title,
    }


def _persisted_tool_input_part(
    *,
    tool_call_id: str,
    tool_name: str,
    tool_input: dict[str, Any],
    title: str,
) -> dict[str, Any]:
    return {
        "type": f"tool-{tool_name}",
        "toolCallId": tool_call_id,
        "state": "input-available",
        "input": tool_input,
        "title": title,
    }


def _stream_tool_output_chunk(
    tool_call_id: str,
    message: ToolMessage,
) -> dict[str, Any]:
    output = _parse_tool_output(message.content)
    tool_status = getattr(message, "status", "success")
    if tool_status == "error":
        error_text = (
            output if isinstance(output, str) else _content_to_text(message.content)
        )
        return {
            "type": "tool-output-error",
            "toolCallId": tool_call_id,
            "errorText": error_text,
        }
    return {
        "type": "tool-output-available",
        "toolCallId": tool_call_id,
        "output": output,
    }


def _persisted_tool_output_part(
    message: ToolMessage,
    matching_part: dict[str, Any] | None,
) -> dict[str, Any] | None:
    if matching_part is not None:
        return _updated_persisted_tool_part(message, matching_part)
    return None


def _updated_persisted_tool_part(
    message: ToolMessage,
    matching_part: dict[str, Any],
) -> dict[str, Any]:
    output = _parse_tool_output(message.content)
    tool_status = getattr(message, "status", "success")
    if tool_status == "error":
        error_text = (
            output if isinstance(output, str) else _content_to_text(message.content)
        )
        updated_part = {
            key: value for key, value in matching_part.items() if key != "output"
        }
        updated_part["state"] = "output-error"
        updated_part["errorText"] = error_text
    else:
        updated_part = {
            key: value for key, value in matching_part.items() if key != "errorText"
        }
        updated_part["state"] = "output-available"
        updated_part["output"] = output
    return updated_part


def _parse_tool_output(content: object) -> Any:
    if isinstance(content, str):
        try:
            return json.loads(content)
        except json.JSONDecodeError:
            return content
    return content


def _tool_step_title(tool_name: str) -> str:
    titles = {
        "retrieve_project_context": "Retrieving context",
        "read_file": "Reading PDF markdown",
        "list_project_documents": "Listing documents",
    }
    return titles.get(tool_name, f"Using {tool_name.replace('_', ' ')}")
