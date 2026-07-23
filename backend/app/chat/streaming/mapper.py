"""Stateful mapping from agent stream chunks to UI stream protocol events."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, cast
from uuid import UUID, uuid4

from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.messages.tool import ToolCall
from pydantic import ValidationError

from app.chat.agent.tool.registration import canonicalize_pdf_chat_tool_input
from app.chat.context.message_metadata_types import (
    PersistedDataPart,
    PersistedStepStartPart,
    PersistedToolPart,
    PersistedUiPart,
)
from app.chat.streaming.langchain_adapter import (
    content_parts_from_message_stream_part,
    messages_from_update,
    stream_part,
)
from app.chat.streaming.protocol import (
    DataRagSourcesChunk,
    DataStatementSearchSourceChunk,
    FinishStepChunk,
    ReasoningDeltaChunk,
    ReasoningEndChunk,
    ReasoningStartChunk,
    StartStepChunk,
    StreamChunk,
    TextDeltaChunk,
    TextEndChunk,
    TextStartChunk,
)
from app.chat.streaming.tool_parts import (
    ChatStreamArtifactContractError,
    ToolOutputResult,
    ToolStepLedger,
    required_tool_name,
    stream_tool_input_chunk,
    stream_tool_output_chunk,
    tool_data_chunks,
    tool_output_result,
    tool_step_title,
)

__all__ = [
    "AssistantStreamState",
    "CompletedAssistant",
    "StreamEventMapper",
]


@dataclass(frozen=True, slots=True)
class CompletedAssistant:
    """Canonical owner of the value assembled from a completed stream."""

    assistant_message_id: UUID
    emitted_text: str
    persisted_ui_parts: tuple[PersistedUiPart, ...]


@dataclass(slots=True)
class AssistantStreamState:
    """Sole per-response owner of live fragments and canonical UI parts."""

    assistant_message_id: UUID = field(default_factory=uuid4)
    text_part_id: str | None = None
    text_part_count: int = 0
    reasoning_part_id: str | None = None
    reasoning_part_count: int = 0
    tool_steps: ToolStepLedger = field(default_factory=ToolStepLedger)
    _text_fragments: list[str] = field(default_factory=list, repr=False)
    _reasoning_fragments: list[str] = field(default_factory=list, repr=False)
    _persisted_ui_parts: list[PersistedUiPart] = field(
        default_factory=list,
        repr=False,
    )
    _tool_part_indexes: dict[str, int] = field(default_factory=dict, repr=False)
    _completed: CompletedAssistant | None = field(default=None, repr=False)

    def append_text_delta(self, text: str) -> list[StreamChunk]:
        """Append user-visible assistant text and emit matching text-part events."""

        self._require_in_progress()
        events: list[StreamChunk] = []
        text_part_id = self.text_part_id
        if text_part_id is None:
            text_part_id = self._start_text_part()
            events.append(TextStartChunk(id=text_part_id))
        if text:
            self._text_fragments.append(text)
        events.append(TextDeltaChunk(id=text_part_id, delta=text))
        return events

    def append_reasoning_delta(self, text: str) -> list[StreamChunk]:
        """Emit live reasoning deltas without adding them to persisted text."""

        self._require_in_progress()
        events: list[StreamChunk] = []
        reasoning_part_id = self.reasoning_part_id
        if reasoning_part_id is None:
            reasoning_part_id = self._start_reasoning_part()
            events.append(ReasoningStartChunk(id=reasoning_part_id))
        if text:
            self._reasoning_fragments.append(text)
        events.append(ReasoningDeltaChunk(id=reasoning_part_id, delta=text))
        return events

    def start_tool_call(
        self,
        *,
        tool_call_id: str,
        tool_name: str,
        tool_input: dict[str, Any],
        title: str,
    ) -> bool:
        """Register one tool step for transport and final semantic persistence."""

        self._require_in_progress()
        started = self.tool_steps.start_tool_call(
            tool_call_id=tool_call_id,
            tool_name=tool_name,
        )
        if not started:
            return False
        self._persisted_ui_parts.append(PersistedStepStartPart(type="step-start"))
        self._tool_part_indexes[tool_call_id] = len(self._persisted_ui_parts)
        self._persisted_ui_parts.append(
            PersistedToolPart(
                type=f"tool-{tool_name}",
                toolCallId=tool_call_id,
                state="input-available",
                input=deepcopy(tool_input),
                title=title,
            )
        )
        return True

    def owns_tool_call(self, tool_call_id: str) -> bool:
        """Check lifecycle ownership while preserving the in-progress guard."""

        self._require_in_progress()
        return self.tool_steps.owns_tool_call(tool_call_id)

    def complete_tool_call(
        self,
        *,
        tool_call_id: str,
        output_result: ToolOutputResult,
        data_chunks: tuple[
            DataStatementSearchSourceChunk | DataRagSourcesChunk,
            ...,
        ],
    ) -> bool:
        """Finalize one tool part and append durable structured data parts."""

        self._require_in_progress()
        completed = self.tool_steps.complete_tool_call(tool_call_id, output_result)
        if not completed:
            return False
        index = self._tool_part_indexes.get(tool_call_id)
        if index is None:
            raise RuntimeError("Completed tool call is missing its persisted input.")
        current = self._persisted_ui_parts[index]
        if not isinstance(current, dict) or current.get("toolCallId") != tool_call_id:
            raise RuntimeError("Persisted tool lifecycle state is inconsistent.")
        current_tool = cast(PersistedToolPart, current)
        updated = PersistedToolPart(
            type=current_tool["type"],
            toolCallId=tool_call_id,
            state=(
                "output-error"
                if output_result.status == "error"
                else "output-available"
            ),
            input=current_tool["input"],
            title=current_tool["title"],
        )
        if output_result.status == "error":
            updated["errorText"] = output_result.error_text or ""
        else:
            updated["output"] = output_result.output
        self._persisted_ui_parts[index] = updated

        for chunk in data_chunks:
            if chunk.transient:
                continue
            persisted = PersistedDataPart(
                type=chunk.type,
                data=chunk.data.model_dump(by_alias=True),
            )
            if chunk.id is not None:
                persisted["id"] = chunk.id
            self._persisted_ui_parts.append(persisted)
        return True

    def completed(self) -> CompletedAssistant:
        """Transfer the assembled value into its durable completion owner."""

        if self._completed is None:
            self._completed = CompletedAssistant(
                assistant_message_id=self.assistant_message_id,
                emitted_text="".join(self._text_fragments),
                persisted_ui_parts=tuple(self._persisted_ui_parts),
            )
            self._persisted_ui_parts.clear()
            self._tool_part_indexes.clear()
        return self._completed

    def finish_active_content_parts(self) -> list[StreamChunk]:
        """Close open content parts before step boundaries or final persistence."""

        self._require_in_progress()
        events: list[StreamChunk] = []
        if self.reasoning_part_id is not None:
            events.append(ReasoningEndChunk(id=self.reasoning_part_id))
            self.reasoning_part_id = None
        if self.text_part_id is not None:
            events.append(TextEndChunk(id=self.text_part_id))
            self.text_part_id = None
        return events

    def _start_text_part(self) -> str:
        self.text_part_count += 1
        suffix = "" if self.text_part_count == 1 else f"-{self.text_part_count}"
        self.text_part_id = f"text-{self.assistant_message_id}{suffix}"
        return self.text_part_id

    def _start_reasoning_part(self) -> str:
        self.reasoning_part_count += 1
        suffix = (
            "" if self.reasoning_part_count == 1 else f"-{self.reasoning_part_count}"
        )
        self.reasoning_part_id = f"reasoning-{self.assistant_message_id}{suffix}"
        return self.reasoning_part_id

    def _require_in_progress(self) -> None:
        if self._completed is not None:
            raise RuntimeError("Completed assistant stream state is immutable.")


@dataclass(slots=True)
class StreamEventMapper:
    """Convert LangGraph `updates` and `messages` chunks into UI stream events."""

    state: AssistantStreamState

    def events_from_agent_chunk(self, chunk: Any) -> list[StreamChunk]:
        """Map one raw agent stream chunk and ignore unsupported stream modes."""

        stream_type, stream_data = stream_part(chunk)
        if stream_type == "updates":
            return self._events_from_update_chunk(stream_data)
        if stream_type == "messages":
            return self._events_from_message_chunk(stream_data)
        return []

    def finish_uncompleted_tool_steps(self) -> list[StreamChunk]:
        """Close started tool steps that never produced a final tool message."""

        events: list[StreamChunk] = []
        for _ in range(self.state.tool_steps.finish_uncompleted()):
            events.extend(self.state.finish_active_content_parts())
            events.append(FinishStepChunk())
        return events

    def _events_from_update_chunk(self, stream_data: Any) -> list[StreamChunk]:
        if not isinstance(stream_data, dict):
            return []

        events: list[StreamChunk] = []
        for step_update in stream_data.values():
            for message in messages_from_update(step_update):
                if isinstance(message, AIMessage):
                    events.extend(self._events_from_ai_update_message(message))
                elif isinstance(message, ToolMessage):
                    events.extend(self._events_from_tool_update_message(message))
        return events

    def _events_from_ai_update_message(self, message: AIMessage) -> list[StreamChunk]:
        events: list[StreamChunk] = []
        for tool_call in message.tool_calls:
            tool_call_id = _required_tool_call_id(tool_call)
            if self.state.owns_tool_call(tool_call_id):
                continue
            tool_name, tool_input = _required_tool_call_input(
                tool_call,
                tool_call_id=tool_call_id,
            )
            title = tool_step_title(tool_name)

            started = self.state.start_tool_call(
                tool_call_id=tool_call_id,
                tool_name=tool_name,
                tool_input=tool_input,
                title=title,
            )
            if not started:
                continue
            events.append(StartStepChunk())
            events.append(
                stream_tool_input_chunk(
                    tool_call_id=tool_call_id,
                    tool_name=tool_name,
                    tool_input=tool_input,
                    title=title,
                )
            )
        return events

    def _events_from_tool_update_message(
        self,
        message: ToolMessage,
    ) -> list[StreamChunk]:
        tool_call_id = str(message.tool_call_id)
        if self.state.tool_steps.is_completed(tool_call_id):
            return []

        output_result = tool_output_result(message)
        data_chunks = tool_data_chunks(tool_call_id, output_result)
        completed = self.state.complete_tool_call(
            tool_call_id=tool_call_id,
            output_result=output_result,
            data_chunks=data_chunks,
        )
        if not completed:
            return []
        events: list[StreamChunk] = [
            stream_tool_output_chunk(tool_call_id, output_result),
            *data_chunks,
        ]
        events.extend(self.state.finish_active_content_parts())
        events.append(FinishStepChunk())
        return events

    def _events_from_message_chunk(self, stream_data: Any) -> list[StreamChunk]:
        events: list[StreamChunk] = []
        for content_part in content_parts_from_message_stream_part(stream_data):
            if content_part["type"] == "reasoning":
                events.extend(self.state.append_reasoning_delta(content_part["text"]))
            elif content_part["type"] == "text":
                events.extend(self.state.append_text_delta(content_part["text"]))
        return events


def _required_tool_call_id(tool_call: ToolCall) -> str:
    tool_call_id = tool_call.get("id")
    if not isinstance(tool_call_id, str) or not tool_call_id.strip():
        raise ChatStreamArtifactContractError(
            "Tool input id must be a non-empty string."
        )
    return tool_call_id


def _required_tool_call_input(
    tool_call: ToolCall,
    *,
    tool_call_id: str,
) -> tuple[str, dict[str, Any]]:
    tool_name = required_tool_name(
        tool_call.get("name"),
        context=f"Tool input for {tool_call_id!r}",
    )
    tool_input = tool_call.get("args")
    if not isinstance(tool_input, dict):
        raise ChatStreamArtifactContractError(
            f"Tool input for {tool_call_id!r} args must be a mapping."
        )
    try:
        canonical_input = canonicalize_pdf_chat_tool_input(
            tool_name=tool_name,
            tool_input=tool_input,
        )
    except (ValidationError, ValueError) as exc:
        raise ChatStreamArtifactContractError(
            f"Tool input for {tool_call_id!r} is malformed: {exc}"
        ) from exc
    return tool_name, canonical_input
