"""Stateful mapping from agent stream chunks to UI stream protocol events."""

from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter
from typing import Any, Literal, cast
from uuid import UUID, uuid4

from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.messages.tool import ToolCall
from pydantic import ValidationError

from app.chat.assistant_payloads import (
    AssistantToolInput,
    AssistantToolInputSummary,
    PDF_CHAT_TOOL_INPUT_TYPES,
    safe_tool_error_text,
)
from app.chat.agent.tool.registration import canonicalize_pdf_chat_tool_input
from app.chat.context.assistant_metadata import (
    MAX_ASSISTANT_ACTIVITY_DURATION_MS,
    AssistantReasoningPart,
    AssistantTextPart,
    AssistantToolInputPart,
    AssistantUiPart,
    assistant_data_part,
    assistant_tool_input_part,
    assistant_tool_output_part,
)
from doc_processing.timing import duration_ms
from app.chat.streaming.langchain_adapter import (
    content_parts_from_message_stream_part,
    messages_from_update,
    stream_part,
)
from app.chat.streaming.protocol import (
    DataCitationExclusionsChunk,
    DataRagSourcesChunk,
    DataReadFileResultChunk,
    DataProjectDocumentsResultChunk,
    DataExternalSourceToolResultChunk,
    DataSavedArtifactResultChunk,
    DataStatementSearchSourceChunk,
    ReasoningDeltaChunk,
    ReasoningEndChunk,
    ReasoningProviderMetadata,
    ReasoningStartChunk,
    ReasoningTimingMetadata,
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
    persisted_ui_parts: tuple[AssistantUiPart, ...]
    activity_segment_durations_ms: tuple[int, ...]


@dataclass(slots=True)
class _PersistedContentPartBuilder:
    """Ordered delta accumulator finalized only at a content-part boundary."""

    part_type: Literal["text", "reasoning"]
    part_id: str
    fragments: list[str] = field(default_factory=list)
    closed: bool = False
    started_at: float | None = None
    duration_ms: int | None = None

    def append(self, text: str) -> None:
        if self.closed:
            raise RuntimeError("Closed assistant content part cannot accept deltas.")
        if text:
            self.fragments.append(text)

    def close(self, *, finished_at: float) -> None:
        if self.closed:
            raise RuntimeError("Assistant content part was finalized more than once.")
        if self.part_type == "reasoning":
            if self.started_at is None:
                raise RuntimeError("Reasoning timing is missing its monotonic start.")
            self.duration_ms = _bounded_duration_ms(self.started_at, finished_at)
        self.closed = True

    def persisted_part(self) -> AssistantTextPart | AssistantReasoningPart | None:
        if not self.closed:
            raise RuntimeError(
                "Assistant content parts must be finalized before completion."
            )
        text = "".join(self.fragments)
        if not text:
            return None
        if self.part_type == "text":
            return AssistantTextPart(
                id=self.part_id, type="text", text=text, state="done"
            )
        if self.duration_ms is None:
            raise RuntimeError("Completed reasoning is missing its duration.")
        return AssistantReasoningPart(
            id=self.part_id,
            type="reasoning",
            text=text,
            state="done",
            duration_ms=self.duration_ms,
        )


@dataclass(slots=True)
class AssistantStreamState:
    """Sole per-response owner of live fragments and canonical UI parts."""

    assistant_message_id: UUID = field(default_factory=uuid4)
    execution_started_at: float = field(default_factory=perf_counter)
    current_pdf_document_id: str | None = None
    text_part_id: str | None = None
    text_part_count: int = 0
    reasoning_part_id: str | None = None
    reasoning_part_count: int = 0
    tool_steps: ToolStepLedger = field(default_factory=ToolStepLedger)
    _text_fragments: list[str] = field(default_factory=list, repr=False)
    _ordered_ui_parts: list[AssistantUiPart | _PersistedContentPartBuilder] = field(
        default_factory=list,
        repr=False,
    )
    _active_text_part: _PersistedContentPartBuilder | None = field(
        default=None,
        repr=False,
    )
    _active_reasoning_part: _PersistedContentPartBuilder | None = field(
        default=None,
        repr=False,
    )
    _tool_part_indexes: dict[str, int] = field(default_factory=dict, repr=False)
    _completed: CompletedAssistant | None = field(default=None, repr=False)
    _activity_segment_started_at: float | None = field(default=None, repr=False)
    _activity_segment_durations_ms: list[int] = field(
        default_factory=list,
        repr=False,
    )

    def append_text_delta(self, text: str) -> list[StreamChunk]:
        """Append user-visible assistant text and emit matching text-part events."""

        self._require_in_progress()
        events: list[StreamChunk] = []
        if text:
            events.extend(self.finish_active_reasoning_part())
            self.settle_activity()
        text_part_id = self.text_part_id
        if text_part_id is None:
            text_part_id = self._start_text_part()
            events.append(
                TextStartChunk(
                    id=text_part_id,
                    providerMetadata=ReasoningProviderMetadata(
                        mathReader=ReasoningTimingMetadata(partId=text_part_id)
                    ),
                )
            )
        if text:
            self._text_fragments.append(text)
        active_part = self._active_text_part
        if active_part is None:
            raise RuntimeError("Active text part is missing its durable accumulator.")
        active_part.append(text)
        events.append(TextDeltaChunk(id=text_part_id, delta=text))
        return events

    def append_reasoning_delta(self, text: str) -> list[StreamChunk]:
        """Append provider reasoning while keeping it separate from public text."""

        self._require_in_progress()
        if not text:
            return []
        events = self.finish_active_text_part()
        reasoning_part_id = self.reasoning_part_id
        if reasoning_part_id is None:
            reasoning_part_id = self._start_reasoning_part(perf_counter())
            events.append(
                ReasoningStartChunk(
                    id=reasoning_part_id,
                    providerMetadata=ReasoningProviderMetadata(
                        mathReader=ReasoningTimingMetadata(partId=reasoning_part_id)
                    ),
                )
            )
        active_part = self._active_reasoning_part
        if active_part is None:
            raise RuntimeError(
                "Active reasoning part is missing its durable accumulator."
            )
        active_part.append(text)
        events.append(ReasoningDeltaChunk(id=reasoning_part_id, delta=text))
        return events

    def start_tool_call(
        self,
        *,
        tool_call_id: str,
        tool_name: str,
        tool_input: AssistantToolInput | AssistantToolInputSummary,
        title: str,
    ) -> bool:
        """Register one tool call for transport and final semantic persistence."""

        self._require_in_progress()
        started = self.tool_steps.start_tool_call(
            tool_call_id=tool_call_id,
            tool_name=tool_name,
            tool_input=tool_input,
        )
        if not started:
            return False
        self._resume_activity()
        part_index = len(self._ordered_ui_parts)
        self._tool_part_indexes[tool_call_id] = part_index
        self._ordered_ui_parts.append(
            assistant_tool_input_part(
                tool_name=tool_name,
                tool_call_id=tool_call_id,
                tool_input=tool_input,
                title=title,
            ).model_copy(update={"id": _part_id(self.assistant_message_id, part_index)})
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
            DataStatementSearchSourceChunk
            | DataRagSourcesChunk
            | DataReadFileResultChunk
            | DataProjectDocumentsResultChunk
            | DataExternalSourceToolResultChunk
            | DataSavedArtifactResultChunk
            | DataCitationExclusionsChunk,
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
            raise RuntimeError("Completed tool state is missing its persisted input.")
        current = self._ordered_ui_parts[index]
        if not isinstance(current, AssistantToolInputPart) or (
            current.tool_call_id != tool_call_id
        ):
            raise RuntimeError("Persisted tool lifecycle state is inconsistent.")
        updated = assistant_tool_output_part(
            current,
            error_text=(
                safe_tool_error_text(output_result.error_text)
                if output_result.status == "error"
                else None
            ),
        )
        self._ordered_ui_parts[index] = updated

        for chunk in data_chunks:
            if chunk.transient:
                continue
            part_id = _part_id(
                self.assistant_message_id,
                len(self._ordered_ui_parts),
            )
            # The stream and terminal transcript expose the same application ID.
            # Provider identity remains exact in the separate correlation field.
            chunk.id = part_id
            if not isinstance(chunk, DataCitationExclusionsChunk):
                cast(Any, chunk).data = chunk.data.model_copy(
                    update={"tool_call_id": tool_call_id}
                )
            self._ordered_ui_parts.append(
                assistant_data_part(
                    part_type=chunk.type,
                    part_id=part_id,
                    data=chunk.data,
                )
            )
        return True

    def completed(self) -> CompletedAssistant:
        """Transfer the assembled value into its durable completion owner."""

        if self._completed is None:
            if (
                self.text_part_id is not None
                or self.reasoning_part_id is not None
                or self._active_text_part is not None
                or self._active_reasoning_part is not None
            ):
                raise RuntimeError(
                    "Assistant content parts must be finalized before completion."
                )
            self.settle_activity()
            persisted_ui_parts: list[AssistantUiPart] = []
            for part in self._ordered_ui_parts:
                if isinstance(part, _PersistedContentPartBuilder):
                    persisted_part = part.persisted_part()
                    if persisted_part is not None:
                        persisted_ui_parts.append(persisted_part)
                else:
                    persisted_ui_parts.append(part)
            self._completed = CompletedAssistant(
                assistant_message_id=self.assistant_message_id,
                emitted_text="".join(self._text_fragments),
                persisted_ui_parts=tuple(persisted_ui_parts),
                activity_segment_durations_ms=tuple(
                    self._activity_segment_durations_ms
                ),
            )
            self._ordered_ui_parts.clear()
            self._tool_part_indexes.clear()
        return self._completed

    def finish_active_content_parts(self) -> list[StreamChunk]:
        """Close open content parts before tools or final persistence."""

        self._require_in_progress()
        events = self.finish_active_reasoning_part()
        events.extend(self.finish_active_text_part())
        return events

    def finish_active_text_part(self) -> list[StreamChunk]:
        """Close one visible-text part before reasoning, tools, or completion."""

        self._require_in_progress()
        events: list[StreamChunk] = []
        if self.text_part_id is not None:
            active_part = self._active_text_part
            if active_part is None:
                raise RuntimeError(
                    "Active text part is missing its durable accumulator."
                )
            active_part.close(finished_at=perf_counter())
            self._active_text_part = None
            events.append(TextEndChunk(id=self.text_part_id))
            self.text_part_id = None
        elif self._active_text_part is not None:
            raise RuntimeError("Durable text part is missing its live lifecycle.")
        return events

    def finish_active_reasoning_part(self) -> list[StreamChunk]:
        """Settle one active thought before a tool, answer, or terminal boundary."""

        self._require_in_progress()
        events: list[StreamChunk] = []
        if self.reasoning_part_id is not None:
            active_part = self._active_reasoning_part
            if active_part is None:
                raise RuntimeError(
                    "Active reasoning part is missing its durable accumulator."
                )
            active_part.close(finished_at=perf_counter())
            reasoning_duration_ms = active_part.duration_ms
            if reasoning_duration_ms is None:
                raise RuntimeError("Completed reasoning is missing its duration.")
            self._active_reasoning_part = None
            events.append(
                ReasoningEndChunk(
                    id=self.reasoning_part_id,
                    providerMetadata=ReasoningProviderMetadata(
                        mathReader=ReasoningTimingMetadata(
                            durationMs=reasoning_duration_ms,
                            partId=self.reasoning_part_id,
                        )
                    ),
                )
            )
            self.reasoning_part_id = None
        elif self._active_reasoning_part is not None:
            raise RuntimeError("Durable reasoning part is missing its live lifecycle.")
        return events

    def settle_activity(self) -> None:
        """Freeze the current work segment at its semantic boundary."""

        self._require_in_progress()
        if self._activity_segment_started_at is None:
            return
        self._activity_segment_durations_ms.append(
            _bounded_duration_ms(
                self._activity_segment_started_at,
                perf_counter(),
            )
        )
        self._activity_segment_started_at = None

    def _resume_activity(self, started_at: float | None = None) -> None:
        """Reopen timing when work continues after an earlier text boundary."""

        if self._activity_segment_started_at is None:
            self._activity_segment_started_at = (
                self.execution_started_at
                if not self._activity_segment_durations_ms and not self._text_fragments
                else (started_at if started_at is not None else perf_counter())
            )

    def _start_text_part(self) -> str:
        self.text_part_count += 1
        self.text_part_id = _part_id(
            self.assistant_message_id,
            len(self._ordered_ui_parts),
        )
        active_part = _PersistedContentPartBuilder(
            part_type="text", part_id=self.text_part_id
        )
        self._ordered_ui_parts.append(active_part)
        self._active_text_part = active_part
        return self.text_part_id

    def _start_reasoning_part(self, started_at: float) -> str:
        self.reasoning_part_count += 1
        self.reasoning_part_id = _part_id(
            self.assistant_message_id,
            len(self._ordered_ui_parts),
        )
        self._resume_activity(started_at)
        active_part = _PersistedContentPartBuilder(
            part_type="reasoning",
            part_id=self.reasoning_part_id,
            started_at=started_at,
        )
        self._ordered_ui_parts.append(active_part)
        self._active_reasoning_part = active_part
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

            events.extend(self.state.finish_active_content_parts())
            started = self.state.start_tool_call(
                tool_call_id=tool_call_id,
                tool_name=tool_name,
                tool_input=tool_input,
                title=title,
            )
            if not started:
                continue
            events.append(
                stream_tool_input_chunk(
                    tool_call_id=tool_call_id,
                    tool_name=(
                        tool_name
                        if tool_name in PDF_CHAT_TOOL_INPUT_TYPES
                        else "unavailable"
                    ),
                    tool_input=tool_input,
                    title=title,
                    part_id=_part_id(
                        self.state.assistant_message_id,
                        self.state._tool_part_indexes[tool_call_id],
                    ),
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
        data_chunks = tool_data_chunks(
            tool_call_id,
            output_result,
            current_pdf_document_id=self.state.current_pdf_document_id,
        )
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
        return events

    def _events_from_message_chunk(self, stream_data: Any) -> list[StreamChunk]:
        events: list[StreamChunk] = []
        for content_part in content_parts_from_message_stream_part(stream_data):
            if content_part["type"] == "reasoning":
                events.extend(self.state.append_reasoning_delta(content_part["text"]))
            elif content_part["type"] == "text":
                events.extend(self.state.append_text_delta(content_part["text"]))
        if _message_chunk_is_terminal(stream_data):
            events.extend(self.state.finish_active_reasoning_part())
        return events


def _message_chunk_is_terminal(stream_data: object) -> bool:
    if not isinstance(stream_data, tuple | list) or not stream_data:
        return False
    message = stream_data[0]
    return (
        isinstance(message, AIMessage)
        and getattr(message, "chunk_position", None) == "last"
    )


def _bounded_duration_ms(started_at: float, finished_at: float) -> int:
    elapsed_ms = duration_ms(started_at, finished_at)
    if elapsed_ms > MAX_ASSISTANT_ACTIVITY_DURATION_MS:
        raise ValueError(
            "Assistant activity duration exceeds the persisted timing bound."
        )
    return elapsed_ms


def _part_id(assistant_message_id: UUID, ordinal: int) -> str:
    """Allocate one bounded application identity within the terminal message."""

    return f"part-{assistant_message_id}-{ordinal}"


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
) -> tuple[str, AssistantToolInput | AssistantToolInputSummary]:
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
    except (ValidationError, ValueError):
        if tool_name in PDF_CHAT_TOOL_INPUT_TYPES:
            return tool_name, AssistantToolInputSummary(
                summary=f"Invalid arguments for {tool_name.replace('_', ' ')}"
            )
        return tool_name, AssistantToolInputSummary(summary="Unavailable tool")
    return tool_name, canonical_input
