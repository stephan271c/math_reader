"""UI Message Stream Protocol chunk models for chat SSE output.

These models own the serialized wire shape sent to AI SDK clients. CamelCase
aliases are part of the public stream contract; geometry validators normalize
tool-owned source payloads before they cross that boundary.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SerializationInfo,
    field_serializer,
)

from app.chat.assistant_payloads import (
    AssistantRagCitationSource as RagCitationSource,
    AssistantRagSourcesData as RagSourcesData,
    AssistantStatementMentionAnnotationsData as StatementMentionAnnotationsData,
    AssistantStatementSearchSourceData as StatementSearchSourceData,
    AssistantStatementSearchSourceIdentifier as StatementSearchSourceIdentifier,
    AssistantStatementSearchSourceTarget as StatementSearchSourceTarget,
)
from app.chat.context.message_metadata_types import StreamMessageMetadata

__all__ = [
    "RagCitationSource",
    "StatementSearchSourceIdentifier",
    "StatementSearchSourceTarget",
]


class StreamChunkModel(BaseModel):
    """Base model for stream chunks whose JSON shape must stay explicit."""

    model_config = ConfigDict(extra="forbid", populate_by_name=False)


class StartChunk(StreamChunkModel):
    type: Literal["start"] = "start"
    message_id: str | None = Field(default=None, alias="messageId")
    message_metadata: StreamMessageMetadata | None = Field(
        default=None,
        alias="messageMetadata",
    )


class TextStartChunk(StreamChunkModel):
    type: Literal["text-start"] = "text-start"
    id: str


class TextDeltaChunk(StreamChunkModel):
    type: Literal["text-delta"] = "text-delta"
    id: str
    delta: str


class TextEndChunk(StreamChunkModel):
    type: Literal["text-end"] = "text-end"
    id: str


class ReasoningStartChunk(StreamChunkModel):
    type: Literal["reasoning-start"] = "reasoning-start"
    id: str


class ReasoningDeltaChunk(StreamChunkModel):
    type: Literal["reasoning-delta"] = "reasoning-delta"
    id: str
    delta: str


class ReasoningEndChunk(StreamChunkModel):
    type: Literal["reasoning-end"] = "reasoning-end"
    id: str


class StartStepChunk(StreamChunkModel):
    type: Literal["start-step"] = "start-step"


class FinishStepChunk(StreamChunkModel):
    type: Literal["finish-step"] = "finish-step"


class ToolInputAvailableChunk(StreamChunkModel):
    type: Literal["tool-input-available"] = "tool-input-available"
    tool_call_id: str = Field(alias="toolCallId")
    tool_name: str = Field(alias="toolName")
    input: dict[str, Any]
    title: str | None = None


class ToolOutputAvailableChunk(StreamChunkModel):
    type: Literal["tool-output-available"] = "tool-output-available"
    tool_call_id: str = Field(alias="toolCallId")
    output: Any


class ToolOutputErrorChunk(StreamChunkModel):
    type: Literal["tool-output-error"] = "tool-output-error"
    tool_call_id: str = Field(alias="toolCallId")
    error_text: str = Field(alias="errorText")


class MessageMetadataChunk(StreamChunkModel):
    type: Literal["message-metadata"] = "message-metadata"
    message_metadata: StreamMessageMetadata = Field(alias="messageMetadata")


class ErrorChunk(StreamChunkModel):
    type: Literal["error"] = "error"
    error_text: str = Field(alias="errorText")


class FinishChunk(StreamChunkModel):
    type: Literal["finish"] = "finish"
    finish_reason: Literal["stop", "error"] | None = Field(
        default=None,
        alias="finishReason",
    )
    message_metadata: StreamMessageMetadata | None = Field(
        default=None,
        alias="messageMetadata",
    )


class DataStatementSearchSourceChunk(StreamChunkModel):
    type: Literal["data-statement-search-source"] = "data-statement-search-source"
    id: str | None = None
    data: StatementSearchSourceData
    transient: bool | None = None

    @field_serializer("data")
    def serialize_data(
        self,
        value: StatementSearchSourceData,
        info: SerializationInfo,
    ) -> dict[str, object]:
        """Project the shared value with the stream caller's null policy."""

        payload = value.model_dump(
            mode="json",
            by_alias=True,
            exclude_none=info.exclude_none,
            exclude_unset=info.exclude_unset,
        )
        tool_call_id = payload.pop("toolCallId")
        return {"toolCallId": tool_call_id, **payload}


class DataRagSourcesChunk(StreamChunkModel):
    type: Literal["data-rag-sources"] = "data-rag-sources"
    id: str | None = None
    data: RagSourcesData
    transient: bool | None = None

    @field_serializer("data")
    def serialize_data(
        self,
        value: RagSourcesData,
        info: SerializationInfo,
    ) -> dict[str, object]:
        """Project the shared value with the stream caller's null policy."""

        payload = value.model_dump(
            mode="json",
            by_alias=True,
            exclude_none=info.exclude_none,
            exclude_unset=info.exclude_unset,
        )
        tool_call_id = payload.pop("toolCallId")
        return {"toolCallId": tool_call_id, **payload}


class DataStatementMentionAnnotationsChunk(StreamChunkModel):
    """Post-commit application data for resolved assistant text occurrences."""

    type: Literal["data-statement-mention-annotations"] = (
        "data-statement-mention-annotations"
    )
    data: StatementMentionAnnotationsData

    @field_serializer("data")
    def serialize_data(
        self,
        value: StatementMentionAnnotationsData,
        info: SerializationInfo,
    ) -> dict[str, object]:
        """Retain required nullable fields from the generated public contract."""

        return value.model_dump(
            mode="json",
            by_alias=True,
            exclude_none=False,
            exclude_unset=info.exclude_unset,
        )


StreamChunk = Annotated[
    StartChunk
    | TextStartChunk
    | TextDeltaChunk
    | TextEndChunk
    | ReasoningStartChunk
    | ReasoningDeltaChunk
    | ReasoningEndChunk
    | StartStepChunk
    | FinishStepChunk
    | ToolInputAvailableChunk
    | ToolOutputAvailableChunk
    | ToolOutputErrorChunk
    | MessageMetadataChunk
    | ErrorChunk
    | FinishChunk
    | DataStatementSearchSourceChunk
    | DataRagSourcesChunk
    | DataStatementMentionAnnotationsChunk,
    Field(discriminator="type"),
]


def encode_ui_sse_chunk(chunk: StreamChunk) -> str:
    """Serialize one typed UI message stream chunk as an SSE data frame."""

    payload = chunk.model_dump_json(by_alias=True, exclude_none=True)
    return f"data: {payload}\n\n"


def encode_ui_done() -> str:
    return "data: [DONE]\n\n"
