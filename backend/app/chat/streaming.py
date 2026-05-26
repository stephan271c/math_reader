from __future__ import annotations

import json
import logging
import asyncio
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any, cast
from uuid import UUID, uuid4

from fastapi import Request
from langchain_core.messages import AIMessage, BaseMessage, SystemMessage, ToolMessage

from app.chat.enums import ChatMessageRole
from app.chat.agent.runtime import get_pdf_chat_agent, pdf_chat_agent_config
from app.chat.agent.types import (
    ChatMessageMetadata,
    PersistedToolPart,
    PersistedUiPart,
)
from app.chat.repository import ChatRepository
from app.chat.run_service import (
    ChatReplacementPlan,
    PreparedChatRun,
)
from app.chat.stream_protocol import (
    DataStatementSearchSourceChunk,
    ErrorChunk,
    FinishChunk,
    FinishStepChunk,
    MessageMetadataChunk,
    ReasoningDeltaChunk,
    ReasoningEndChunk,
    ReasoningStartChunk,
    StartChunk,
    StartStepChunk,
    StreamChunk,
    TextDeltaChunk,
    TextEndChunk,
    TextStartChunk,
    ToolInputAvailableChunk,
    ToolOutputAvailableChunk,
    ToolOutputErrorChunk,
    encode_ui_done,
    encode_ui_sse_chunk,
)
from app.chat.turn_locks import ThreadTurnLock
from app.db.session import get_session_factory

logger = logging.getLogger(__name__)

AGENT_RUNTIME_STEP_METADATA_KEY = "langgraph_node"
AGENT_RUNTIME_TOOLS_STEP = "tools"


@dataclass(frozen=True, slots=True)
class _ToolOutputResult:
    status: str
    output: Any
    error_text: str | None = None
    artifact: Any = None


@dataclass(slots=True)
class _PersistedUiParts:
    parts: list[PersistedUiPart] = field(default_factory=list)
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

    def apply_tool_output(
        self,
        tool_call_id: str,
        output_result: _ToolOutputResult,
    ) -> None:
        tool_part_index = self.tool_part_indexes.get(tool_call_id)
        matching_part = (
            self.parts[tool_part_index]
            if tool_part_index is not None and 0 <= tool_part_index < len(self.parts)
            else None
        )
        updated_part = _persisted_tool_output_part(output_result, matching_part)
        if tool_part_index is not None and updated_part is not None:
            self.parts[tool_part_index] = updated_part


@dataclass(slots=True)
class _AssistantStreamState:
    assistant_message_id: UUID = field(default_factory=uuid4)
    emitted_text: str = ""
    text_part_id: str | None = None
    text_part_count: int = 0
    reasoning_part_id: str | None = None
    reasoning_part_count: int = 0
    active_steps: dict[str, str] = field(default_factory=dict)
    completed_steps: set[str] = field(default_factory=set)
    persisted_ui_parts: _PersistedUiParts = field(default_factory=_PersistedUiParts)

    def start_text_part(self) -> str:
        self.text_part_count += 1
        suffix = "" if self.text_part_count == 1 else f"-{self.text_part_count}"
        self.text_part_id = f"text-{self.assistant_message_id}{suffix}"
        return self.text_part_id

    def start_reasoning_part(self) -> str:
        self.reasoning_part_count += 1
        suffix = (
            "" if self.reasoning_part_count == 1 else f"-{self.reasoning_part_count}"
        )
        self.reasoning_part_id = f"reasoning-{self.assistant_message_id}{suffix}"
        return self.reasoning_part_id

    def append_text(self, text: str) -> None:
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
    turn_lock: ThreadTurnLock | None = None,
) -> AsyncIterator[str]:
    """Route-facing chat stream boundary for SSE generation."""
    try:
        async for chunk in _stream_agent_chunks(
            request=request,
            prepared=prepared,
        ):
            yield encode_ui_sse_chunk(chunk)
        yield encode_ui_done()
    finally:
        if turn_lock is not None:
            await asyncio.shield(turn_lock.release())


async def _stream_agent_chunks(
    *,
    request: Request,
    prepared: PreparedChatRun,
) -> AsyncIterator[StreamChunk]:
    agent = await get_pdf_chat_agent(request)
    thread_id = prepared.thread_id
    state = _AssistantStreamState()
    message_metadata = _stream_message_metadata(
        assistant_message_id=state.assistant_message_id,
        context=prepared.context,
    )

    yield StartChunk(
        message_id=str(state.assistant_message_id),
        message_metadata=message_metadata,
    )

    try:
        async for chunk in agent.astream(
            prepared.agent_input,
            config=pdf_chat_agent_config(
                str(thread_id),
                checkpoint_id=prepared.checkpoint_id,
                turn_id=str(prepared.turn_id),
            ),
            context=prepared.context,
            stream_mode=["updates", "messages"],
            version="v2",
        ):
            stream_type, stream_data = _stream_part(chunk)
            if stream_type == "updates":
                for event_chunk in _handle_update_chunk(stream_data, state):
                    yield event_chunk
            elif stream_type == "messages":
                for event_chunk in _handle_message_chunk(stream_data, state):
                    yield event_chunk

        # Reasoning is live-only: do not persist private thinking text in message
        # content or metadata_json.ui_parts for historical rehydration.
        for event_chunk in _finish_active_content_parts(state):
            yield event_chunk

        await _persist_assistant_message(
            thread_id=thread_id,
            assistant_message_id=state.assistant_message_id,
            turn_id=prepared.turn_id,
            emitted_text=state.emitted_text,
            persisted_ui_parts=state.persisted_ui_parts.parts,
            title_text=prepared.title_text,
            citation_context=_citation_context_from_chat_context(prepared.context),
            replacement_plan=prepared.replacement_plan,
        )

        yield MessageMetadataChunk(message_metadata=message_metadata)
        yield FinishChunk(finish_reason="stop")
    except Exception as exc:
        logger.exception("PDF chat stream failed for thread %s", thread_id)
        for tool_call_id in state.active_steps:
            if tool_call_id not in state.completed_steps:
                state.completed_steps.add(tool_call_id)
                for event_chunk in _finish_active_content_parts(state):
                    yield event_chunk
                yield FinishStepChunk()
        yield ErrorChunk(error_text=str(exc))
        yield FinishChunk(finish_reason="error")


def _stream_part(chunk: Any) -> tuple[str, Any]:
    if isinstance(chunk, dict) and "type" in chunk:
        return str(chunk["type"]), chunk.get("data")
    if isinstance(chunk, tuple) and len(chunk) == 2:
        return str(chunk[0]), chunk[1]
    return "", chunk


def _handle_update_chunk(
    stream_data: Any,
    state: _AssistantStreamState,
) -> list[StreamChunk]:
    if not isinstance(stream_data, dict):
        return []

    events: list[StreamChunk] = []
    for step_update in stream_data.values():
        for message in _messages_from_update(step_update):
            if isinstance(message, AIMessage):
                events.extend(_handle_ai_update_message(message, state))
            elif isinstance(message, ToolMessage):
                events.extend(_handle_tool_update_message(message, state))
    return events


def _handle_ai_update_message(
    message: AIMessage,
    state: _AssistantStreamState,
) -> list[StreamChunk]:
    events: list[StreamChunk] = []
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
        events.append(StartStepChunk())
        events.append(
            _stream_tool_input_chunk(
                tool_call_id=tool_call_id,
                tool_name=tool_name,
                tool_input=tool_input,
                title=title,
            )
        )
    return events


def _handle_tool_update_message(
    message: ToolMessage,
    state: _AssistantStreamState,
) -> list[StreamChunk]:
    tool_call_id = str(message.tool_call_id)
    if tool_call_id in state.completed_steps:
        return []

    state.completed_steps.add(tool_call_id)
    output_result = _tool_output_result(message)
    state.persisted_ui_parts.apply_tool_output(tool_call_id, output_result)
    events: list[StreamChunk] = [_stream_tool_output_chunk(tool_call_id, output_result)]
    source_chunk = _statement_search_source_chunk(tool_call_id, output_result)
    if source_chunk is not None:
        events.append(source_chunk)
        state.persisted_ui_parts.parts.append(_persisted_data_part(source_chunk))
    events.extend(_finish_active_content_parts(state))
    events.append(FinishStepChunk())
    return events


def _handle_message_chunk(
    stream_data: Any,
    state: _AssistantStreamState,
) -> list[StreamChunk]:
    events: list[StreamChunk] = []
    for content_part in _content_parts_from_message_stream_part(stream_data):
        if content_part["type"] == "reasoning":
            reasoning_part_id = state.reasoning_part_id
            if reasoning_part_id is None:
                reasoning_part_id = state.start_reasoning_part()
                events.append(ReasoningStartChunk(id=reasoning_part_id))
            events.append(
                ReasoningDeltaChunk(
                    id=reasoning_part_id,
                    delta=content_part["text"],
                )
            )
        elif content_part["type"] == "text":
            text_part_id = state.text_part_id
            if text_part_id is None:
                text_part_id = state.start_text_part()
                events.append(TextStartChunk(id=text_part_id))
            state.append_text(content_part["text"])
            events.append(
                TextDeltaChunk(
                    id=text_part_id,
                    delta=content_part["text"],
                )
            )
    return events


def _finish_active_content_parts(
    state: _AssistantStreamState,
) -> list[StreamChunk]:
    events: list[StreamChunk] = []
    if state.reasoning_part_id is not None:
        events.append(ReasoningEndChunk(id=state.reasoning_part_id))
        state.reasoning_part_id = None
    if state.text_part_id is not None:
        events.append(TextEndChunk(id=state.text_part_id))
        state.text_part_id = None
    return events


async def _step_events_from_updates(
    stream_data: Any,
    *,
    active_steps: dict[str, str],
    active_tool_part_indexes: dict[str, int],
    completed_steps: set[str],
    persisted_ui_parts: list[PersistedUiPart],
) -> AsyncIterator[str]:
    state = _AssistantStreamState(
        active_steps=active_steps,
        completed_steps=completed_steps,
        persisted_ui_parts=_PersistedUiParts(
            parts=persisted_ui_parts,
            tool_part_indexes=active_tool_part_indexes,
        ),
    )
    for chunk in _handle_update_chunk(stream_data, state):
        yield encode_ui_sse_chunk(chunk)


async def _persist_assistant_message(
    *,
    thread_id: UUID,
    assistant_message_id: UUID,
    turn_id: UUID,
    emitted_text: str,
    persisted_ui_parts: list[PersistedUiPart],
    title_text: str,
    citation_context: dict[str, str | None] | None = None,
    replacement_plan: ChatReplacementPlan | None = None,
) -> None:
    session_factory = get_session_factory()
    async with session_factory() as session:
        repository = ChatRepository(session)
        await _apply_replacement_plan(
            repository=repository,
            thread_id=thread_id,
            replacement_plan=replacement_plan,
        )
        await repository.create_message(
            thread_id=thread_id,
            role=ChatMessageRole.ai,
            content=emitted_text,
            message_id=assistant_message_id,
            metadata_json=_assistant_metadata(
                emitted_text=emitted_text,
                persisted_ui_parts=persisted_ui_parts,
                citation_context=citation_context,
            ),
            turn_id=turn_id,
        )
        await session.commit()


async def _apply_replacement_plan(
    *,
    repository: ChatRepository,
    thread_id: UUID,
    replacement_plan: ChatReplacementPlan | None,
) -> None:
    if replacement_plan is None:
        return

    actual_tail = await repository.list_visible_tail_message_ids(
        thread_id=thread_id,
        limit=len(replacement_plan.expected_tail_message_ids),
    )
    _ensure_replacement_tail(
        actual_tail=actual_tail,
        replacement_plan=replacement_plan,
    )
    await repository.replace_context_messages_for_human(
        thread_id=thread_id,
        human_message_id=replacement_plan.human_message_id,
        turn_id=replacement_plan.turn_id,
        context_messages=replacement_plan.context_messages,
    )

    if replacement_plan.update_human_message is not None:
        update_plan = replacement_plan.update_human_message
        message = await repository.get_message(
            thread_id=thread_id,
            message_id=update_plan.message_id,
        )
        if message is None:
            raise RuntimeError(
                f"Cannot apply chat edit; message {update_plan.message_id} not found."
            )
        await repository.update_message(
            message,
            content=update_plan.content,
            metadata_json=update_plan.metadata_json,
            turn_id=update_plan.turn_id,
        )
    else:
        human_message = await repository.get_message_by_role(
            thread_id=thread_id,
            message_id=replacement_plan.human_message_id,
            role=ChatMessageRole.human,
        )
        if human_message is None:
            raise RuntimeError(
                "Cannot apply chat replacement; human message "
                f"{replacement_plan.human_message_id} not found."
            )
        if getattr(human_message, "turn_id", None) is None:
            await repository.assign_message_turn_id(
                human_message,
                turn_id=replacement_plan.turn_id,
            )

    delete_messages = await repository.list_messages_by_ids(
        thread_id=thread_id,
        message_ids=replacement_plan.delete_message_ids,
    )
    if delete_messages:
        await repository.delete_messages(delete_messages)


def _ensure_replacement_tail(
    *,
    actual_tail: tuple[UUID, ...],
    replacement_plan: ChatReplacementPlan,
) -> None:
    expected = replacement_plan.expected_tail_message_ids
    if actual_tail != expected:
        raise RuntimeError(
            "Cannot apply chat replacement; thread messages changed while the "
            "replacement response was streaming."
        )


def _assistant_metadata(
    *,
    emitted_text: str,
    persisted_ui_parts: list[PersistedUiPart],
    citation_context: dict[str, str | None] | None = None,
) -> ChatMessageMetadata | None:
    metadata: ChatMessageMetadata = {}
    if persisted_ui_parts:
        metadata["ui_parts"] = persisted_ui_parts
    if citation_context is not None:
        metadata["citation_context"] = citation_context
    if not emitted_text:
        metadata["empty_response"] = True
    return metadata or None


def _citation_context_from_chat_context(
    context: dict[str, Any],
) -> dict[str, str | None] | None:
    document_id = context.get("currentPdfDocumentId")
    if not isinstance(document_id, str) or not document_id.strip():
        return None
    return {"current_pdf_document_id": document_id.strip()}


def _stream_message_metadata(
    *,
    assistant_message_id: UUID,
    context: dict[str, Any],
) -> dict[str, Any]:
    metadata: dict[str, Any] = {"backend_message_id": str(assistant_message_id)}
    citation_context = _citation_context_from_chat_context(context)
    if citation_context is not None:
        metadata["citation_context"] = citation_context
    return metadata


def _messages_from_update(step_update: Any) -> list[BaseMessage]:
    if isinstance(step_update, BaseMessage):
        return [step_update]
    if not isinstance(step_update, dict):
        return []
    messages = step_update.get("messages", [])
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
    if isinstance(metadata, dict) and _is_tool_step_message(metadata):
        return []
    if not isinstance(message, BaseMessage):
        return []
    if isinstance(message, SystemMessage):
        raise RuntimeError("Internal system messages cannot be streamed to the UI.")
    if not isinstance(message, AIMessage):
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


def _is_tool_step_message(metadata: dict[str, Any]) -> bool:
    # LangChain create_agent streams v2 message chunks with internal runtime
    # metadata; tool-step chunks are observations, not user-visible text.
    return metadata.get(AGENT_RUNTIME_STEP_METADATA_KEY) == AGENT_RUNTIME_TOOLS_STEP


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
) -> ToolInputAvailableChunk:
    return ToolInputAvailableChunk(
        tool_call_id=tool_call_id,
        tool_name=tool_name,
        input=tool_input,
        title=title,
    )


def _persisted_tool_input_part(
    *,
    tool_call_id: str,
    tool_name: str,
    tool_input: dict[str, Any],
    title: str,
) -> PersistedToolPart:
    return {
        "type": f"tool-{tool_name}",
        "toolCallId": tool_call_id,
        "state": "input-available",
        "input": tool_input,
        "title": title,
    }


def _stream_tool_output_chunk(
    tool_call_id: str,
    output_result: _ToolOutputResult,
) -> ToolOutputAvailableChunk | ToolOutputErrorChunk:
    if output_result.status == "error":
        return ToolOutputErrorChunk(
            tool_call_id=tool_call_id,
            error_text=output_result.error_text or "",
        )
    return ToolOutputAvailableChunk(
        tool_call_id=tool_call_id,
        output=output_result.output,
    )


def _statement_search_source_chunk(
    tool_call_id: str,
    output_result: _ToolOutputResult,
) -> DataStatementSearchSourceChunk | None:
    if output_result.status == "error" or not isinstance(output_result.artifact, dict):
        return None
    if "targets" not in output_result.artifact:
        return None
    data = dict(output_result.artifact)
    data["toolCallId"] = tool_call_id
    return DataStatementSearchSourceChunk(
        id=tool_call_id,
        data=data,
    )


def _persisted_data_part(chunk: DataStatementSearchSourceChunk) -> PersistedUiPart:
    return {
        "type": chunk.type,
        **({"id": chunk.id} if chunk.id is not None else {}),
        "data": chunk.data,
    }


def _persisted_tool_output_part(
    output_result: _ToolOutputResult,
    matching_part: PersistedUiPart | None,
) -> PersistedUiPart | None:
    if matching_part is None or "toolCallId" not in matching_part:
        return None
    return _updated_persisted_tool_part(output_result, matching_part)


def _updated_persisted_tool_part(
    output_result: _ToolOutputResult,
    matching_part: PersistedToolPart,
) -> PersistedToolPart:
    if output_result.status == "error":
        updated_part = {
            key: value for key, value in matching_part.items() if key != "output"
        }
        updated_part["state"] = "output-error"
        updated_part["errorText"] = output_result.error_text or ""
    else:
        updated_part = {
            key: value for key, value in matching_part.items() if key != "errorText"
        }
        updated_part["state"] = "output-available"
        updated_part["output"] = output_result.output
    return cast(PersistedToolPart, updated_part)


def _tool_output_result(message: ToolMessage) -> _ToolOutputResult:
    output = _parse_tool_output(message.content)
    tool_status = getattr(message, "status", "success")
    if tool_status == "error":
        error_text = (
            output if isinstance(output, str) else _content_to_text(message.content)
        )
        return _ToolOutputResult(
            status="error",
            output=output,
            error_text=error_text,
            artifact=getattr(message, "artifact", None),
        )
    return _ToolOutputResult(
        status="success",
        output=output,
        artifact=getattr(message, "artifact", None),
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
        "retrieve_project_context": "Retrieving context",
        "statement_search": "Using statement search",
        "read_file": "Reading PDF markdown",
        "list_project_documents": "Listing documents",
        "invalid_tool": "Tool error",
    }
    return titles.get(tool_name, f"Using {tool_name.replace('_', ' ')}")
