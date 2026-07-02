"""UI Message Stream Protocol chunk models for chat SSE output.

These models own the serialized wire shape sent to AI SDK clients. CamelCase
aliases are part of the public stream contract; geometry validators normalize
tool-owned source payloads before they cross that boundary.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictInt,
    TypeAdapter,
    model_validator,
)

from app.chat.context.message_metadata_types import StreamMessageMetadata
from app.documents.regions import (
    AppLineRegionPayload,
    AppPdfRegionPayload,
    line_regions_to_payload,
    normalize_line_regions_for_app,
    normalize_pdf_regions_for_app,
    pdf_regions_to_payload,
)


class StreamChunkModel(BaseModel):
    """Base model for stream chunks whose JSON shape must stay explicit."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)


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


class SourceUrlChunk(StreamChunkModel):
    type: Literal["source-url"] = "source-url"
    source_id: str = Field(alias="sourceId")
    url: str
    title: str | None = None


class SourceDocumentChunk(StreamChunkModel):
    type: Literal["source-document"] = "source-document"
    source_id: str = Field(alias="sourceId")
    media_type: str = Field(alias="mediaType")
    title: str
    filename: str | None = None


class PublicCitationSource(StreamChunkModel):
    source_id: str = Field(alias="sourceId")
    document_id: str = Field(alias="documentId")
    chunk_id: str = Field(alias="chunkId")
    title: str
    page: StrictInt | None = None
    page_indices: list[StrictInt] | None = Field(default=None, alias="pageIndices")
    markdown_start_line: StrictInt | None = Field(
        default=None,
        alias="markdownStartLine",
    )
    markdown_end_line: StrictInt | None = Field(default=None, alias="markdownEndLine")
    url: str | None = None
    snippet: str | None = None


class DataSourcesChunk(StreamChunkModel):
    type: Literal["data-sources"] = "data-sources"
    id: str | None = None
    data: list[PublicCitationSource]
    transient: bool | None = None


_source_page_indices_adapter = TypeAdapter(list[StrictInt])


@dataclass(frozen=True, slots=True)
class SourceGeometry:
    """Validated citation geometry shared by RAG and statement source events."""

    page_indices: list[StrictInt]
    line_regions: list[AppLineRegionPayload]
    pdf_regions: list[AppPdfRegionPayload]

    @classmethod
    def from_flat_payload(
        cls,
        payload: Mapping[str, Any],
        *,
        page_indices_keys: tuple[str, ...],
    ) -> SourceGeometry:
        page_indices = _source_page_indices_from_payload(
            payload,
            page_indices_keys=page_indices_keys,
        )
        line_regions = line_regions_to_payload(
            normalize_line_regions_for_app(
                payload["line_regions"],
                field_name="line_regions",
            )
        )
        pdf_regions = pdf_regions_to_payload(
            normalize_pdf_regions_for_app(
                payload["pdf_regions"],
                field_name="pdf_regions",
            )
        )
        return cls(
            page_indices=page_indices,
            line_regions=line_regions,
            pdf_regions=pdf_regions,
        )

    def to_flat_payload(self, *, page_indices_key: str) -> dict[str, Any]:
        return {
            page_indices_key: self.page_indices,
            "line_regions": self.line_regions,
            "pdf_regions": self.pdf_regions,
        }


def _source_page_indices_from_payload(
    payload: Mapping[str, Any],
    *,
    page_indices_keys: tuple[str, ...],
) -> list[StrictInt]:
    page_indices: list[StrictInt] | None = None
    for key in page_indices_keys:
        if key in payload:
            checked_page_indices = _source_page_indices_adapter.validate_python(
                payload[key]
            )
            if page_indices is None:
                page_indices = checked_page_indices
    if page_indices is not None:
        return page_indices
    return _source_page_indices_adapter.validate_python(None)


def _normalize_source_geometry_payload(
    value: Any,
    *,
    page_indices_keys: tuple[str, ...],
    output_page_indices_key: str,
) -> Any:
    """Accept one legacy page-index spelling and emit the event-owned spelling."""

    if not isinstance(value, Mapping):
        return value
    present_page_indices_keys = tuple(key for key in page_indices_keys if key in value)
    if len(present_page_indices_keys) > 1:
        return value
    if (
        not present_page_indices_keys
        or "line_regions" not in value
        or "pdf_regions" not in value
    ):
        return value
    geometry = SourceGeometry.from_flat_payload(
        value,
        page_indices_keys=page_indices_keys,
    )
    normalized = dict(value)
    for key in page_indices_keys:
        normalized.pop(key, None)
    normalized.update(
        geometry.to_flat_payload(page_indices_key=output_page_indices_key)
    )
    return normalized


class RagCitationSource(StreamChunkModel):
    """RAG citation source payload streamed from tool artifacts to the UI."""

    source_id: str = Field(alias="sourceId")
    source_ref: str = Field(alias="sourceRef")
    document_id: str = Field(alias="documentId")
    document_ref: str = Field(alias="documentRef")
    document_title: str = Field(alias="documentTitle")
    chunk_id: str = Field(alias="chunkId")
    citation_id: str = Field(alias="citationId")
    title: str
    page_indices: list[StrictInt] = Field(alias="pageIndices")
    markdown_start_line: StrictInt | None = Field(alias="markdownStartLine")
    markdown_end_line: StrictInt | None = Field(alias="markdownEndLine")
    line_regions: list[AppLineRegionPayload]
    pdf_regions: list[AppPdfRegionPayload]
    snippet: str | None = None

    @model_validator(mode="before")
    @classmethod
    def _normalize_source_geometry(cls, value: Any) -> Any:
        return _normalize_source_geometry_payload(
            value,
            page_indices_keys=("pageIndices", "page_indices"),
            output_page_indices_key="pageIndices",
        )


class RagSourcesData(StreamChunkModel):
    tool_call_id: str = Field(alias="toolCallId")
    sources: list[RagCitationSource]


class StatementSearchSourceTarget(StreamChunkModel):
    """Statement-search target geometry emitted as source data for one hit."""

    kind: str
    label: str
    page_indices: list[StrictInt]
    line_regions: list[AppLineRegionPayload]
    pdf_regions: list[AppPdfRegionPayload]

    @model_validator(mode="before")
    @classmethod
    def _normalize_source_geometry(cls, value: Any) -> Any:
        return _normalize_source_geometry_payload(
            value,
            page_indices_keys=("page_indices",),
            output_page_indices_key="page_indices",
        )


class StatementSearchSourceData(StreamChunkModel):
    tool_call_id: str = Field(alias="toolCallId")
    document_id: str
    document_title: str
    statement_index: StrictInt
    name: str
    targets: list[StatementSearchSourceTarget]


class DataStatementSearchSourceChunk(StreamChunkModel):
    type: Literal["data-statement-search-source"] = "data-statement-search-source"
    id: str | None = None
    data: StatementSearchSourceData
    transient: bool | None = None


class DataRagSourcesChunk(StreamChunkModel):
    type: Literal["data-rag-sources"] = "data-rag-sources"
    id: str | None = None
    data: RagSourcesData
    transient: bool | None = None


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
    | SourceUrlChunk
    | SourceDocumentChunk
    | DataSourcesChunk
    | DataStatementSearchSourceChunk
    | DataRagSourcesChunk,
    Field(discriminator="type"),
]

stream_chunk_adapter = TypeAdapter(StreamChunk)


def encode_ui_sse_chunk(chunk: StreamChunk) -> str:
    """Serialize one validated UI message stream chunk as an SSE data frame."""

    validated = stream_chunk_adapter.validate_python(chunk)
    payload = validated.model_dump_json(by_alias=True, exclude_none=True)
    return f"data: {payload}\n\n"


def encode_ui_done() -> str:
    return "data: [DONE]\n\n"
