"""Typed process-local projection for one live assistant response."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from typing import Literal, cast
from uuid import UUID

from app.chat.context.message_metadata_types import (
    PersistedDataPart,
    PersistedStepStartPart,
    PersistedToolPart,
    PersistedUiPart,
)
from app.chat.schemas import (
    ChatLiveAssistantPartRead,
    ChatLiveAssistantRead,
    ChatLiveDataPartRead,
    ChatLiveReasoningPartRead,
    ChatLiveStepStartPartRead,
    ChatLiveTextPartRead,
    ChatLiveToolPartRead,
)
from app.chat.streaming.protocol import (
    DataRagSourcesChunk,
    DataStatementSearchSourceChunk,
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
)

__all__ = [
    "AssistantCommitProjection",
    "CapturedLiveAssistant",
    "LiveAssistantProjection",
]


@dataclass(frozen=True, slots=True)
class AssistantCommitProjection:
    """Canonical assistant facts retained after live generation completes."""

    assistant_message_id: UUID
    emitted_text: str
    persisted_ui_parts: tuple[PersistedUiPart, ...]

    def detached_ui_parts(self) -> list[PersistedUiPart]:
        return cast(list[PersistedUiPart], deepcopy(list(self.persisted_ui_parts)))


@dataclass(frozen=True, slots=True)
class CapturedLiveAssistant:
    """Immutable revisioned input for materializing one live snapshot."""

    revision: int
    assistant_id: UUID | None
    metadata: dict[str, object] | None
    parts: tuple[ChatLiveAssistantPartRead, ...]

    def read(self) -> ChatLiveAssistantRead | None:
        if self.assistant_id is None:
            return None
        return ChatLiveAssistantRead(
            id=self.assistant_id,
            metadata=deepcopy(self.metadata),
            parts=[part.model_copy(deep=True) for part in self.parts],
        )


@dataclass(slots=True)
class LiveAssistantProjection:
    """Maintain one normalized assistant read model without chunk replay."""

    _assistant_id: UUID | None = None
    _metadata: dict[str, object] | None = None
    _parts: tuple[ChatLiveAssistantPartRead, ...] = ()
    _text_part_indexes: dict[str, int] = field(default_factory=dict)
    _reasoning_part_indexes: dict[str, int] = field(default_factory=dict)
    _tool_part_indexes: dict[str, int] = field(default_factory=dict)
    _revision: int = 0

    @property
    def revision(self) -> int:
        return self._revision

    def apply(self, chunk: StreamChunk) -> int | None:
        """Apply one typed protocol transition and return its new revision."""

        changed = self._apply(chunk)
        if not changed:
            return None
        self._revision += 1
        return self._revision

    def capture(self) -> CapturedLiveAssistant:
        return CapturedLiveAssistant(
            revision=self._revision,
            assistant_id=self._assistant_id,
            metadata=self._metadata,
            parts=self._parts,
        )

    def commit_projection(self) -> AssistantCommitProjection | None:
        assistant_id = self._assistant_id
        if assistant_id is None:
            return None

        emitted_text = "".join(
            part.text for part in self._parts if isinstance(part, ChatLiveTextPartRead)
        )
        persisted_parts: list[PersistedUiPart] = []
        for part in self._parts:
            persisted_part = _persisted_part(part)
            if persisted_part is not None:
                persisted_parts.append(persisted_part)
        return AssistantCommitProjection(
            assistant_message_id=assistant_id,
            emitted_text=emitted_text,
            persisted_ui_parts=tuple(persisted_parts),
        )

    def _apply(self, chunk: StreamChunk) -> bool:
        if isinstance(chunk, StartChunk):
            assistant_id = (
                self._assistant_id
                if chunk.message_id is None
                else UUID(str(chunk.message_id))
            )
            metadata = (
                None
                if chunk.message_metadata is None
                else cast(dict[str, object], deepcopy(chunk.message_metadata))
            )
            if assistant_id == self._assistant_id and metadata == self._metadata:
                return False
            self._assistant_id = assistant_id
            self._metadata = metadata
            return True
        if isinstance(chunk, MessageMetadataChunk):
            metadata = cast(dict[str, object], deepcopy(chunk.message_metadata))
            if metadata == self._metadata:
                return False
            self._metadata = metadata
            return True
        if isinstance(chunk, TextStartChunk):
            return self._append_content_part(
                ChatLiveTextPartRead(
                    type="text",
                    id=chunk.id,
                    text="",
                    state="streaming",
                ),
                self._text_part_indexes,
            )
        if isinstance(chunk, TextDeltaChunk):
            return self._append_content_delta(
                part_id=chunk.id,
                delta=chunk.delta,
                indexes=self._text_part_indexes,
                expected_type=ChatLiveTextPartRead,
            )
        if isinstance(chunk, TextEndChunk):
            return self._finish_content_part(
                part_id=chunk.id,
                indexes=self._text_part_indexes,
                expected_type=ChatLiveTextPartRead,
            )
        if isinstance(chunk, ReasoningStartChunk):
            return self._append_content_part(
                ChatLiveReasoningPartRead(
                    type="reasoning",
                    id=chunk.id,
                    text="",
                    state="streaming",
                ),
                self._reasoning_part_indexes,
            )
        if isinstance(chunk, ReasoningDeltaChunk):
            return self._append_content_delta(
                part_id=chunk.id,
                delta=chunk.delta,
                indexes=self._reasoning_part_indexes,
                expected_type=ChatLiveReasoningPartRead,
            )
        if isinstance(chunk, ReasoningEndChunk):
            return self._finish_content_part(
                part_id=chunk.id,
                indexes=self._reasoning_part_indexes,
                expected_type=ChatLiveReasoningPartRead,
            )
        if isinstance(chunk, StartStepChunk):
            self._parts = (*self._parts, ChatLiveStepStartPartRead(type="step-start"))
            return True
        if isinstance(chunk, ToolInputAvailableChunk):
            index = len(self._parts)
            self._parts = (
                *self._parts,
                ChatLiveToolPartRead(
                    type=f"tool-{chunk.tool_name}",
                    toolCallId=chunk.tool_call_id,
                    state="input-available",
                    input=deepcopy(chunk.input),
                    title=chunk.title,
                ),
            )
            self._tool_part_indexes[chunk.tool_call_id] = index
            return True
        if isinstance(chunk, ToolOutputAvailableChunk):
            return self._apply_tool_output(
                tool_call_id=chunk.tool_call_id,
                state="output-available",
                output=chunk.output,
            )
        if isinstance(chunk, ToolOutputErrorChunk):
            return self._apply_tool_output(
                tool_call_id=chunk.tool_call_id,
                state="output-error",
                error_text=chunk.error_text,
            )
        if isinstance(chunk, (DataStatementSearchSourceChunk, DataRagSourcesChunk)):
            self._parts = (
                *self._parts,
                ChatLiveDataPartRead(
                    type=chunk.type,
                    id=chunk.id,
                    data=deepcopy(chunk.data.model_dump(by_alias=True)),
                    transient=chunk.transient,
                ),
            )
            return True
        return False

    def _append_content_part(
        self,
        part: ChatLiveTextPartRead | ChatLiveReasoningPartRead,
        indexes: dict[str, int],
    ) -> bool:
        index = len(self._parts)
        self._parts = (*self._parts, part)
        indexes[part.id] = index
        return True

    def _append_content_delta(
        self,
        *,
        part_id: str,
        delta: str,
        indexes: dict[str, int],
        expected_type: type[ChatLiveTextPartRead] | type[ChatLiveReasoningPartRead],
    ) -> bool:
        index = indexes.get(part_id)
        if index is None:
            return False
        part = self._parts[index]
        if not isinstance(part, expected_type) or not delta:
            return False
        updated = part.model_copy(update={"text": f"{part.text}{delta}"})
        self._replace_part(index, updated)
        return True

    def _finish_content_part(
        self,
        *,
        part_id: str,
        indexes: dict[str, int],
        expected_type: type[ChatLiveTextPartRead] | type[ChatLiveReasoningPartRead],
    ) -> bool:
        index = indexes.get(part_id)
        if index is None:
            return False
        part = self._parts[index]
        if not isinstance(part, expected_type) or part.state == "done":
            return False
        self._replace_part(index, part.model_copy(update={"state": "done"}))
        return True

    def _apply_tool_output(
        self,
        *,
        tool_call_id: str,
        state: Literal["output-available", "output-error"],
        output: object = None,
        error_text: str | None = None,
    ) -> bool:
        index = self._tool_part_indexes.get(tool_call_id)
        if index is None:
            return False
        part = self._parts[index]
        if not isinstance(part, ChatLiveToolPartRead):
            return False
        updated = ChatLiveToolPartRead(
            type=part.type,
            toolCallId=part.tool_call_id,
            state=state,
            input=deepcopy(part.input),
            title=part.title,
            output=deepcopy(output) if state == "output-available" else None,
            errorText=error_text if state == "output-error" else None,
        )
        if updated == part:
            return False
        self._replace_part(index, updated)
        return True

    def _replace_part(self, index: int, part: ChatLiveAssistantPartRead) -> None:
        parts = list(self._parts)
        parts[index] = part
        self._parts = tuple(parts)


def _persisted_part(part: ChatLiveAssistantPartRead) -> PersistedUiPart | None:
    if isinstance(part, ChatLiveStepStartPartRead):
        return PersistedStepStartPart(type="step-start")
    if isinstance(part, ChatLiveToolPartRead):
        if part.title is None:
            raise RuntimeError("Persisted tool parts require a display title.")
        persisted = PersistedToolPart(
            type=part.type,
            toolCallId=part.tool_call_id,
            state=part.state,
            input=deepcopy(part.input),
            title=part.title,
        )
        if part.state == "output-available":
            persisted["output"] = deepcopy(part.output)
        elif part.state == "output-error":
            persisted["errorText"] = part.error_text or ""
        return persisted
    if isinstance(part, ChatLiveDataPartRead):
        if part.transient:
            return None
        persisted_data = PersistedDataPart(
            type=part.type,
            data=deepcopy(part.data),
        )
        if part.id is not None:
            persisted_data["id"] = part.id
        return persisted_data
    return None
