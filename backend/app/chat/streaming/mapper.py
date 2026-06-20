from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
from uuid import UUID, uuid4

from langchain_core.messages import AIMessage, ToolMessage

from app.chat.streaming.langchain_adapter import (
    content_parts_from_message_stream_part,
    messages_from_update,
    stream_part,
)
from app.chat.streaming.tool_parts import (
    PersistedUiParts,
    required_tool_name,
    stream_tool_input_chunk,
    stream_tool_output_chunk,
    tool_data_chunks,
    tool_input_from_args,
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

__all__ = ["AssistantStreamState", "StreamEventMapper"]


@dataclass(slots=True)
class AssistantStreamState:
    assistant_message_id: UUID = field(default_factory=uuid4)
    emitted_text: str = ""
    text_part_id: str | None = None
    text_part_count: int = 0
    reasoning_part_id: str | None = None
    reasoning_part_count: int = 0
    active_steps: dict[str, str] = field(default_factory=dict)
    completed_steps: set[str] = field(default_factory=set)
    persisted_ui_parts: PersistedUiParts = field(default_factory=PersistedUiParts)

    def append_text_delta(self, text: str) -> list[StreamChunk]:
        events: list[StreamChunk] = []
        text_part_id = self.text_part_id
        if text_part_id is None:
            text_part_id = self._start_text_part()
            events.append(TextStartChunk(id=text_part_id))
        self.emitted_text += text
        events.append(TextDeltaChunk(id=text_part_id, delta=text))
        return events

    def append_reasoning_delta(self, text: str) -> list[StreamChunk]:
        events: list[StreamChunk] = []
        reasoning_part_id = self.reasoning_part_id
        if reasoning_part_id is None:
            reasoning_part_id = self._start_reasoning_part()
            events.append(ReasoningStartChunk(id=reasoning_part_id))
        events.append(ReasoningDeltaChunk(id=reasoning_part_id, delta=text))
        return events

    def finish_active_content_parts(self) -> list[StreamChunk]:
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
    state: AssistantStreamState

    def events_from_agent_chunk(self, chunk: Any) -> list[StreamChunk]:
        stream_type, stream_data = stream_part(chunk)
        if stream_type == "updates":
            return self._events_from_update_chunk(stream_data)
        if stream_type == "messages":
            return self._events_from_message_chunk(stream_data)
        return []

    def finish_active_content_parts(self) -> list[StreamChunk]:
        return self.state.finish_active_content_parts()

    def finish_uncompleted_tool_steps(self) -> list[StreamChunk]:
        events: list[StreamChunk] = []
        for tool_call_id in self.state.active_steps:
            if tool_call_id in self.state.completed_steps:
                continue
            self.state.completed_steps.add(tool_call_id)
            events.extend(self.finish_active_content_parts())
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
            tool_call_id = str(tool_call.get("id") or tool_call.get("name") or uuid4())
            if tool_call_id in self.state.active_steps:
                continue
            tool_name = required_tool_name(
                tool_call.get("name"),
                context=f"Tool input for {tool_call_id!r}",
            )
            title = tool_step_title(tool_name)
            tool_input = tool_input_from_args(tool_call.get("args"))

            self.state.active_steps[tool_call_id] = title
            self.state.persisted_ui_parts.add_tool_input(
                tool_call_id=tool_call_id,
                tool_name=tool_name,
                tool_input=tool_input,
                title=title,
            )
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
        if tool_call_id in self.state.completed_steps:
            return []

        output_result = tool_output_result(message)
        self.state.persisted_ui_parts.apply_tool_output(tool_call_id, output_result)
        data_chunks = tool_data_chunks(tool_call_id, output_result)
        for data_chunk in data_chunks:
            self.state.persisted_ui_parts.add_data_chunk(data_chunk)

        self.state.completed_steps.add(tool_call_id)
        events: list[StreamChunk] = [
            stream_tool_output_chunk(tool_call_id, output_result),
            *data_chunks,
        ]
        events.extend(self.finish_active_content_parts())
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
