"""UI Message Stream Protocol chunk models for chat SSE output.

These models own the serialized wire shape sent to AI SDK clients. CamelCase
aliases are part of the public stream contract; geometry validators normalize
tool-owned source payloads before they cross that boundary.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SerializationInfo,
    field_serializer,
    model_validator,
)

from app.chat.assistant_payloads import (
    AssistantCitationExclusionsData,
    AssistantCitationLineTarget as CitationLineTarget,
    AssistantCitationPdfTarget as CitationPdfTarget,
    AssistantRagCitationSource as RagCitationSource,
    AssistantRagSourcesData as RagSourcesData,
    AssistantProjectDocumentsDisplayData as ProjectDocumentsDisplayData,
    AssistantReadFileDisplayData as ReadFileDisplayData,
    AssistantSavedArtifactDisplayData,
    AssistantExternalSourceToolDisplayData as ExternalSourceToolDisplayData,
    AssistantStatementMentionAnnotationsData as StatementMentionAnnotationsData,
    AssistantStatementSearchSourceData as StatementSearchSourceData,
    AssistantToolInputSummary,
    TOOL_ERROR_TEXT_MAX_CHARS,
)
from app.chat.context.message_metadata_types import StreamMessageMetadata
from app.chat.context.assistant_metadata import MAX_ASSISTANT_ACTIVITY_DURATION_MS
from app.chat.public_metadata import (
    project_public_external_source_data,
    project_public_rag_data,
    project_public_read_file_data,
    project_public_statement_source_data,
)

__all__ = [
    "DataCitationExclusionsChunk",
    "CitationLineTarget",
    "CitationPdfTarget",
    "RagCitationSource",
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


class ReasoningTimingMetadata(StreamChunkModel):
    duration_ms: (
        Annotated[
            int,
            Field(strict=True, ge=0, le=MAX_ASSISTANT_ACTIVITY_DURATION_MS),
        ]
        | None
    ) = Field(default=None, alias="durationMs")
    part_id: str | None = Field(default=None, alias="partId")

    @model_validator(mode="after")
    def require_owned_metadata(self) -> ReasoningTimingMetadata:
        if self.duration_ms is None and self.part_id is None:
            raise ValueError("Math Reader provider metadata must not be empty")
        return self


class ReasoningProviderMetadata(StreamChunkModel):
    math_reader: ReasoningTimingMetadata = Field(alias="mathReader")


class TextStartChunk(StreamChunkModel):
    type: Literal["text-start"] = "text-start"
    id: str
    provider_metadata: ReasoningProviderMetadata | None = Field(
        default=None,
        alias="providerMetadata",
    )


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
    provider_metadata: ReasoningProviderMetadata | None = Field(
        default=None,
        alias="providerMetadata",
    )


class ReasoningDeltaChunk(StreamChunkModel):
    type: Literal["reasoning-delta"] = "reasoning-delta"
    id: str
    delta: str


class ReasoningEndChunk(StreamChunkModel):
    type: Literal["reasoning-end"] = "reasoning-end"
    id: str
    provider_metadata: ReasoningProviderMetadata = Field(alias="providerMetadata")


class MessageMetadataChunk(StreamChunkModel):
    type: Literal["message-metadata"] = "message-metadata"
    message_metadata: StreamMessageMetadata = Field(alias="messageMetadata")


class ToolInputAvailableChunk(StreamChunkModel):
    type: Literal["tool-input-available"] = "tool-input-available"
    tool_call_id: str = Field(alias="toolCallId")
    tool_name: str = Field(alias="toolName")
    input: AssistantToolInputSummary
    title: str | None = None
    provider_metadata: ReasoningProviderMetadata | None = Field(
        default=None,
        alias="providerMetadata",
    )


class ToolOutputAvailableChunk(StreamChunkModel):
    type: Literal["tool-output-available"] = "tool-output-available"
    tool_call_id: str = Field(alias="toolCallId")
    output: None = None


class ToolOutputErrorChunk(StreamChunkModel):
    type: Literal["tool-output-error"] = "tool-output-error"
    tool_call_id: str = Field(alias="toolCallId")
    error_text: str = Field(
        alias="errorText",
        min_length=1,
        max_length=TOOL_ERROR_TEXT_MAX_CHARS,
    )


class ErrorChunk(StreamChunkModel):
    type: Literal["error"] = "error"
    error_text: str = Field(alias="errorText")


class FinishChunk(StreamChunkModel):
    type: Literal["finish"] = "finish"
    finish_reason: Literal["stop", "error"] | None = Field(
        default=None,
        alias="finishReason",
    )


class DataStatementSearchSourceChunk(StreamChunkModel):
    type: Literal["data-statement-search-source"] = "data-statement-search-source"
    id: str
    data: StatementSearchSourceData
    transient: bool | None = None

    @field_serializer("data")
    def serialize_data(
        self,
        value: StatementSearchSourceData,
        info: SerializationInfo,
    ) -> dict[str, object]:
        """Project the shared value with the stream caller's null policy."""

        return project_public_statement_source_data(value).model_dump(
            mode="json",
            by_alias=True,
            exclude_none=info.exclude_none,
            exclude_unset=info.exclude_unset,
        )


class DataRagSourcesChunk(StreamChunkModel):
    type: Literal["data-rag-sources"] = "data-rag-sources"
    id: str
    data: RagSourcesData
    transient: bool | None = None

    @field_serializer("data")
    def serialize_data(
        self,
        value: RagSourcesData,
        info: SerializationInfo,
    ) -> dict[str, object]:
        """Project the shared value with the stream caller's null policy."""

        return project_public_rag_data(value).model_dump(
            mode="json",
            by_alias=True,
            # ``snippet`` is required-nullable in both live and history DTOs.
            exclude_none=False,
            exclude_unset=info.exclude_unset,
        )


class DataReadFileResultChunk(StreamChunkModel):
    type: Literal["data-read-file-result"] = "data-read-file-result"
    id: str
    data: ReadFileDisplayData
    transient: bool | None = None

    @field_serializer("data")
    def serialize_data(
        self,
        value: ReadFileDisplayData,
        info: SerializationInfo,
    ) -> dict[str, object]:
        return project_public_read_file_data(value).model_dump(
            mode="json",
            by_alias=True,
            exclude_none=False,
            exclude_unset=info.exclude_unset,
        )


class DataProjectDocumentsResultChunk(StreamChunkModel):
    type: Literal["data-project-documents-result"] = "data-project-documents-result"
    id: str
    data: ProjectDocumentsDisplayData
    transient: bool | None = None


class DataSavedArtifactResultChunk(StreamChunkModel):
    type: Literal["data-saved-artifact-result"] = "data-saved-artifact-result"
    id: str
    data: AssistantSavedArtifactDisplayData
    transient: bool | None = None


class DataCitationExclusionsChunk(StreamChunkModel):
    type: Literal["data-citation-exclusions"] = "data-citation-exclusions"
    id: str
    data: AssistantCitationExclusionsData
    transient: bool | None = None


class DataExternalSourceToolResultChunk(StreamChunkModel):
    type: Literal["data-external-source-tool-result"] = (
        "data-external-source-tool-result"
    )
    id: str
    data: ExternalSourceToolDisplayData
    transient: bool | None = None

    @field_serializer("data")
    def serialize_data(
        self,
        value: ExternalSourceToolDisplayData,
        info: SerializationInfo,
    ) -> dict[str, object]:
        """Expose only the public renderer projection on the live stream."""

        return project_public_external_source_data(value).model_dump(
            mode="json",
            by_alias=True,
            exclude_none=info.exclude_none,
            exclude_unset=info.exclude_unset,
        )


class DataStatementMentionAnnotationsChunk(StreamChunkModel):
    """Post-commit application data for resolved assistant text occurrences."""

    type: Literal["data-statement-mention-annotations"] = (
        "data-statement-mention-annotations"
    )
    id: str | None = None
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
    | MessageMetadataChunk
    | ToolInputAvailableChunk
    | ToolOutputAvailableChunk
    | ToolOutputErrorChunk
    | ErrorChunk
    | FinishChunk
    | DataStatementSearchSourceChunk
    | DataRagSourcesChunk
    | DataReadFileResultChunk
    | DataProjectDocumentsResultChunk
    | DataExternalSourceToolResultChunk
    | DataSavedArtifactResultChunk
    | DataCitationExclusionsChunk
    | DataStatementMentionAnnotationsChunk,
    Field(discriminator="type"),
]


def encode_ui_sse_chunk(chunk: StreamChunk) -> str:
    """Serialize one typed UI message stream chunk as an SSE data frame."""

    # ``null`` is the compact success marker required by the AI SDK tool
    # lifecycle protocol. Other chunks retain the protocol's null-omission rule.
    payload = chunk.model_dump_json(
        by_alias=True,
        exclude_none=not isinstance(
            chunk,
            ToolOutputAvailableChunk | MessageMetadataChunk,
        ),
    )
    return f"data: {payload}\n\n"


def encode_ui_done() -> str:
    return "data: [DONE]\n\n"
