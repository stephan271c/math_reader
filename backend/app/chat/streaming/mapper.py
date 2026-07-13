"""Stateful mapping from agent stream chunks to UI stream protocol events."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any
from uuid import UUID, uuid4

from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.messages.tool import ToolCall

from app.chat.streaming.langchain_adapter import (
    content_parts_from_message_stream_part,
    messages_from_update,
    stream_part,
)
from app.chat.streaming.tool_parts import (
    ChatStreamArtifactContractError,
    ToolStepLedger,
    required_tool_name,
    stream_tool_input_chunk,
    stream_tool_output_chunk,
    tool_data_chunks,
    tool_output_result,
    tool_step_title,
)
from app.chat.streaming.protocol import (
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
from app.chat.schemas import ChatLiveAssistantRead

__all__ = [
    "AssistantStreamState",
    "CapturedLiveAssistant",
    "LiveAssistantProjection",
    "StreamEventMapper",
]


@dataclass(frozen=True, slots=True)
class _AssistantChunkNode:
    payload_json: str
    previous: _AssistantChunkNode | None


@dataclass(frozen=True, slots=True)
class CapturedLiveAssistant:
    """Immutable, cheaply captured input for materializing a live snapshot."""

    head: _AssistantChunkNode | None

    def read(self) -> ChatLiveAssistantRead | None:
        payloads: list[str] = []
        node = self.head
        while node is not None:
            payloads.append(node.payload_json)
            node = node.previous

        assistant = _ProjectedAssistant()
        for payload_json in reversed(payloads):
            assistant.apply(json.loads(payload_json))
        return assistant.read()


@dataclass(slots=True)
class LiveAssistantProjection:
    """Reduce the mapper's UI protocol chunks into a reconnect snapshot."""

    _head: _AssistantChunkNode | None = None

    def apply(self, chunk: StreamChunk) -> None:
        self._head = _AssistantChunkNode(
            payload_json=chunk.model_dump_json(by_alias=True, exclude_none=True),
            previous=self._head,
        )

    def capture(self) -> CapturedLiveAssistant:
        return CapturedLiveAssistant(head=self._head)


@dataclass(slots=True)
class _ProjectedAssistant:
    id: UUID | None = None
    metadata: dict[str, Any] | None = None
    parts: list[dict[str, Any]] = field(default_factory=list)

    def apply(self, payload: dict[str, Any]) -> None:
        chunk_type = payload["type"]
        if chunk_type == "start":
            message_id = payload.get("messageId")
            if message_id is not None:
                self.id = UUID(str(message_id))
            self.metadata = payload.get("messageMetadata")
            return
        if chunk_type in {"text-start", "reasoning-start"}:
            self.parts.append(
                {
                    "type": "text" if chunk_type == "text-start" else "reasoning",
                    "id": payload["id"],
                    "text_fragments": [],
                    "state": "streaming",
                }
            )
            return
        if chunk_type in {"text-delta", "reasoning-delta"}:
            part = self._part_by_id(str(payload["id"]))
            if part is not None:
                part["text_fragments"].append(payload["delta"])
            return
        if chunk_type in {"text-end", "reasoning-end"}:
            part = self._part_by_id(str(payload["id"]))
            if part is not None:
                part["state"] = "done"
            return
        if chunk_type == "start-step":
            self.parts.append({"type": "step-start"})
            return
        if chunk_type == "tool-input-available":
            self.parts.append(
                {
                    "type": f"tool-{payload['toolName']}",
                    "toolCallId": payload["toolCallId"],
                    "state": "input-available",
                    "input": payload["input"],
                    **({"title": payload["title"]} if "title" in payload else {}),
                }
            )
            return
        if chunk_type in {"tool-output-available", "tool-output-error"}:
            part = self._tool_part(str(payload["toolCallId"]))
            if part is not None:
                if chunk_type == "tool-output-available":
                    part.update(state="output-available", output=payload["output"])
                else:
                    part.update(state="output-error", errorText=payload["errorText"])
            return
        if chunk_type.startswith("data-"):
            self.parts.append(payload)

    def read(self) -> ChatLiveAssistantRead | None:
        if self.id is None:
            return None
        for part in self.parts:
            fragments = part.pop("text_fragments", None)
            if fragments is not None:
                part["text"] = "".join(fragments)
        return ChatLiveAssistantRead.model_validate(
            {
                "id": self.id,
                "metadata": None if self.metadata is None else dict(self.metadata),
                "parts": self.parts,
            }
        )

    def _part_by_id(self, part_id: str) -> dict[str, Any] | None:
        return next(
            (part for part in reversed(self.parts) if part.get("id") == part_id),
            None,
        )

    def _tool_part(self, tool_call_id: str) -> dict[str, Any] | None:
        return next(
            (
                part
                for part in reversed(self.parts)
                if part.get("toolCallId") == tool_call_id
            ),
            None,
        )


@dataclass(slots=True)
class AssistantStreamState:
    """Per-response assembly state for text, reasoning, and tool UI parts."""

    assistant_message_id: UUID = field(default_factory=uuid4)
    emitted_text: str = ""
    text_part_id: str | None = None
    text_part_count: int = 0
    reasoning_part_id: str | None = None
    reasoning_part_count: int = 0
    tool_steps: ToolStepLedger = field(default_factory=ToolStepLedger)

    def append_text_delta(self, text: str) -> list[StreamChunk]:
        """Append user-visible assistant text and emit matching text-part events."""

        events: list[StreamChunk] = []
        text_part_id = self.text_part_id
        if text_part_id is None:
            text_part_id = self._start_text_part()
            events.append(TextStartChunk(id=text_part_id))
        self.emitted_text += text
        events.append(TextDeltaChunk(id=text_part_id, delta=text))
        return events

    def append_reasoning_delta(self, text: str) -> list[StreamChunk]:
        """Emit live reasoning deltas without adding them to persisted text."""

        events: list[StreamChunk] = []
        reasoning_part_id = self.reasoning_part_id
        if reasoning_part_id is None:
            reasoning_part_id = self._start_reasoning_part()
            events.append(ReasoningStartChunk(id=reasoning_part_id))
        events.append(ReasoningDeltaChunk(id=reasoning_part_id, delta=text))
        return events

    def finish_active_content_parts(self) -> list[StreamChunk]:
        """Close open content parts before step boundaries or final persistence."""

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
            tool_call_id, tool_name, tool_input = _required_tool_call_input(tool_call)
            title = tool_step_title(tool_name)

            started = self.state.tool_steps.start_tool_call(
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
        completed = self.state.tool_steps.complete_tool_call(
            tool_call_id,
            output_result,
        )
        if not completed:
            return []
        for data_chunk in data_chunks:
            self.state.tool_steps.add_data_chunk(data_chunk)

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


def _required_tool_call_input(
    tool_call: ToolCall,
) -> tuple[str, str, dict[str, Any]]:
    tool_call_id = tool_call.get("id")
    if not isinstance(tool_call_id, str) or not tool_call_id.strip():
        raise ChatStreamArtifactContractError(
            "Tool input id must be a non-empty string."
        )
    tool_name = required_tool_name(
        tool_call.get("name"),
        context=f"Tool input for {tool_call_id!r}",
    )
    tool_input = tool_call.get("args")
    if not isinstance(tool_input, dict):
        raise ChatStreamArtifactContractError(
            f"Tool input for {tool_call_id!r} args must be a mapping."
        )
    return tool_call_id, tool_name, tool_input
