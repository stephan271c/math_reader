"""Immutable application payloads shared by PDF-chat tools and assistants.

Ownership inventory:

* ``agent.tool.types`` and ``statement_index.types`` own mutable JSON shapes
  produced for LangChain/model consumption.  This module admits those external
  payloads once and owns their frozen, normalized application values.
* Source geometry and source-data values live here because stream state and
  durable assistant metadata have identical field invariants and spelling.
* ``context.assistant_metadata`` owns durable UI-part lifecycle state,
  ``streaming.protocol`` owns transport-only chunks, aliases, and null omission,
  and ``public_metadata`` owns the intentionally narrower privacy allowlist.

The boundary TypedDicts remain deliberately separate: they describe mutable
JSON containers returned to LangChain, while these tuple-backed models are
trusted internal values.  Public DTOs likewise stay separate because they omit
private fields and impose consumer-facing constraints.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictFloat,
    StrictInt,
    StrictStr,
    model_validator,
)

from app.chat.context.model_document_status import ModelDocumentStatus
from app.chat.context.read_file_limits import DEFAULT_READ_FILE_LIMIT
from app.documents.regions import (
    line_regions_to_payload,
    normalize_line_regions_for_app,
    normalize_pdf_regions_for_app,
    pdf_regions_to_payload,
)


PositiveStrictInt = Annotated[StrictInt, Field(ge=1)]
RetrievalTarget = Literal["project", "current_pdf", "document"]


class AssistantPayload(BaseModel):
    """Closed immutable application value with exact input spelling."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        populate_by_name=False,
    )


class AssistantNoToolInput(AssistantPayload):
    pass


class AssistantRetrieveProjectContextInput(AssistantPayload):
    query: StrictStr
    scope: RetrievalTarget | None = None
    document_id: StrictStr | None = None
    limit: PositiveStrictInt = 5


class AssistantReadFileInput(AssistantPayload):
    document_id: StrictStr | None = None
    offset: PositiveStrictInt = 1
    limit: PositiveStrictInt = DEFAULT_READ_FILE_LIMIT


class AssistantStatementSearchInput(AssistantPayload):
    query: StrictStr
    document_id: StrictStr | None = None


type AssistantToolInput = (
    AssistantNoToolInput
    | AssistantRetrieveProjectContextInput
    | AssistantReadFileInput
    | AssistantStatementSearchInput
)


class AssistantProjectDocumentSummary(AssistantPayload):
    id: StrictStr
    title: StrictStr
    status: ModelDocumentStatus


class AssistantMarkdownLocation(AssistantPayload):
    start_line: StrictInt | None
    end_line: StrictInt | None
    start_offset: StrictInt | None
    end_offset: StrictInt | None


class AssistantRetrievalStatementContext(AssistantPayload):
    name: StrictStr
    references: tuple[StrictStr, ...]
    used_by: tuple[StrictStr, ...]


class AssistantHistoricalRetrievalStatementLocation(AssistantPayload):
    start_line: StrictInt | None
    end_line: StrictInt | None


class AssistantHistoricalRetrievalStatementContext(AssistantPayload):
    """One observed pre-compact retrieval statement stored by schema v1."""

    name: StrictStr
    proof: StrictStr | None
    statement: StrictStr
    author_label: StrictStr | None
    system_number: StrictStr | None
    used_by_names: tuple[StrictStr, ...]
    statement_type: StrictStr | None
    reference_names: tuple[StrictStr, ...]
    markdown_location: AssistantHistoricalRetrievalStatementLocation
    proof_markdown_location: AssistantMarkdownLocation


class AssistantRetrievalResult(AssistantPayload):
    document_id: StrictStr
    document_title: StrictStr
    document_ref: StrictStr
    chunk_id: StrictStr
    source_ref: StrictStr
    citation_id: StrictStr
    score: StrictFloat
    text: StrictStr
    markdown_location: AssistantMarkdownLocation
    statements: tuple[
        AssistantRetrievalStatementContext
        | AssistantHistoricalRetrievalStatementContext,
        ...,
    ]


class AssistantDocumentMarkdownRead(AssistantPayload):
    document_id: StrictStr
    title: StrictStr
    content_type: Literal["ocr_markdown"]
    line_numbering: Literal["1-indexed"]
    offset: PositiveStrictInt
    limit: PositiveStrictInt
    total_lines: PositiveStrictInt
    start_line: PositiveStrictInt
    end_line: PositiveStrictInt
    has_more: StrictBool
    next_offset: PositiveStrictInt | None
    truncated_by: Literal["total_chars", "line_limit"] | None
    text: StrictStr


class AssistantStatementSearchNameResolution(AssistantPayload):
    method: StrictStr
    type_match_method: StrictStr | None
    ambiguous: StrictBool
    candidate_count: StrictInt


class AssistantStatementSearchResult(AssistantPayload):
    document_id: StrictStr
    document_title: StrictStr
    name: StrictStr
    statement: StrictStr
    proof: StrictStr | None
    markdown_location: AssistantMarkdownLocation
    proof_markdown_location: AssistantMarkdownLocation
    equations: tuple[StrictStr, ...]
    references: tuple[StrictStr, ...]
    used_by: tuple[StrictStr, ...]
    name_resolution: AssistantStatementSearchNameResolution | None = None

    @model_validator(mode="before")
    @classmethod
    def reject_explicit_null_name_resolution(cls, value: Any) -> Any:
        if (
            isinstance(value, Mapping)
            and "name_resolution" in value
            and value["name_resolution"] is None
        ):
            raise ValueError("name_resolution must be omitted or an object")
        return value


class AssistantPdfRegion(AssistantPayload):
    page_index: StrictInt
    bbox_2d: tuple[StrictFloat, StrictFloat, StrictFloat, StrictFloat]

    @model_validator(mode="before")
    @classmethod
    def normalize_geometry(cls, value: Any) -> Any:
        if not isinstance(value, Mapping):
            return value
        payload: dict[str, Any] = dict(
            pdf_regions_to_payload(
                normalize_pdf_regions_for_app([value], field_name="pdf_regions")
            )[0]
        )
        payload.update({key: item for key, item in value.items() if key not in payload})
        return payload


class AssistantLineRegion(AssistantPayload):
    page_index: StrictInt
    bbox_2d: tuple[StrictFloat, StrictFloat, StrictFloat, StrictFloat] | None
    global_line_index: StrictInt | None = None
    block_index: StrictInt | None = None
    line_index: StrictInt | None = None

    @model_validator(mode="before")
    @classmethod
    def normalize_geometry(cls, value: Any) -> Any:
        if not isinstance(value, Mapping):
            return value
        # ``bbox_2d`` is a required wire member even when its value is null.
        # Let Pydantic report an omitted member instead of allowing the
        # geometry normalizer to manufacture an explicit null.
        if "bbox_2d" not in value:
            return value
        # Optional identity members historically admit an explicit null in
        # durable metadata. Treat those nulls as absent for geometry checking,
        # then restore them so fields-set/exclude-unset round trips stay exact.
        optional_identity = ("global_line_index", "block_index", "line_index")
        explicit_nulls = {
            key for key in optional_identity if key in value and value[key] is None
        }
        geometry_value = dict(value)
        for key in explicit_nulls:
            geometry_value.pop(key)
        payload: dict[str, Any] = dict(
            line_regions_to_payload(
                normalize_line_regions_for_app(
                    [geometry_value],
                    field_name="line_regions",
                )
            )[0]
        )
        payload.update(dict.fromkeys(explicit_nulls))
        payload.update({key: item for key, item in value.items() if key not in payload})
        return payload


class AssistantStatementSearchSourceIdentifier(AssistantPayload):
    kind: Literal["author_label", "system_number", "declared_alias"]
    normalized_type: StrictStr | None = None
    normalized_label: StrictStr
    display_value: StrictStr


class AssistantStatementSearchSourceTarget(AssistantPayload):
    kind: Literal["statement", "proof"]
    label: StrictStr
    page_indices: tuple[StrictInt, ...]
    line_regions: tuple[AssistantLineRegion, ...]
    pdf_regions: tuple[AssistantPdfRegion, ...]


class AssistantStatementSearchSourcePayload(AssistantPayload):
    """Statement source members independent of artifact/stream call identity."""

    document_id: StrictStr
    document_title: StrictStr
    statement_index: StrictInt
    name: StrictStr
    statement_type: StrictStr | None = None
    author_label: StrictStr | None = None
    system_number: StrictStr | None = None
    identifiers: tuple[AssistantStatementSearchSourceIdentifier, ...] = ()
    aliases: tuple[StrictStr, ...] = ()
    targets: tuple[AssistantStatementSearchSourceTarget, ...]


class AssistantStatementSearchSourceData(AssistantStatementSearchSourcePayload):
    tool_call_id: StrictStr = Field(alias="toolCallId")


class AssistantRagCitationSource(AssistantPayload):
    source_id: StrictStr = Field(alias="sourceId")
    source_ref: StrictStr = Field(alias="sourceRef")
    document_id: StrictStr = Field(alias="documentId")
    document_ref: StrictStr = Field(alias="documentRef")
    document_title: StrictStr = Field(alias="documentTitle")
    chunk_id: StrictStr = Field(alias="chunkId")
    citation_id: StrictStr = Field(alias="citationId")
    title: StrictStr
    page_indices: tuple[StrictInt, ...] = Field(alias="pageIndices")
    markdown_start_line: StrictInt | None = Field(alias="markdownStartLine")
    markdown_end_line: StrictInt | None = Field(alias="markdownEndLine")
    line_regions: tuple[AssistantLineRegion, ...]
    pdf_regions: tuple[AssistantPdfRegion, ...]
    snippet: StrictStr | None = None


class AssistantRagSourcesPayload(AssistantPayload):
    """RAG source members independent of artifact/stream call identity."""

    sources: tuple[AssistantRagCitationSource, ...]


class AssistantRagSourcesData(AssistantRagSourcesPayload):
    tool_call_id: StrictStr = Field(alias="toolCallId")


type AssistantToolOutput = (
    tuple[AssistantProjectDocumentSummary, ...]
    | tuple[AssistantRetrievalResult, ...]
    | AssistantDocumentMarkdownRead
    | AssistantStatementSearchResult
    | None
)
