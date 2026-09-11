"""Frozen DTOs for the sole durable chat message-parts schema.

Version 2 separates bounded application part identity from opaque provider
tool-call correlation. These DTOs describe bytes owned by SQL and intentionally
do not inherit from, or embed, mutable live ``Assistant*`` construction models.
Hydration reconstructs nested types and exact discriminators. Semantic admission
belongs to the assistant payload constructors and the durable part writer.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictFloat,
    StrictInt,
    StrictStr,
    TypeAdapter,
    model_validator,
)

PartId = Annotated[StrictStr, Field(min_length=1, max_length=255)]
PositiveInt = Annotated[StrictInt, Field(ge=1)]
NonNegativeInt = Annotated[StrictInt, Field(ge=0)]
DurationMs = Annotated[StrictInt, Field(ge=0, le=604_800_000)]
StoredToolPartType = Literal[
    "tool-ls",
    "tool-read_file",
    "tool-write_file",
    "tool-edit_file",
    "tool-grep",
    "tool-task",
    "tool-write_todos",
    "tool-list_project_documents",
    "tool-search_project",
    "tool-read_source",
    "tool-search_statements",
    "tool-search_external_sources",
    "tool-search_arxiv",
    "tool-unavailable",
]
StoredDocumentStatus = Literal[
    "no_ocr_markdown",
    "ocr_markdown_no_rag_chunks",
    "fully_indexed",
]


class StoredValue(BaseModel):
    # Durable rows use exact stored alias spelling rather than also accepting
    # Python field names.
    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=False)


class StoredPart(StoredValue):
    id: PartId


class StoredToolInputSummary(StoredValue):
    summary: Annotated[StrictStr, Field(min_length=1, max_length=200)]


class StoredTextPart(StoredPart):
    type: Literal["text"]
    text: StrictStr
    state: Literal["completed"]


class StoredReasoningPart(StoredPart):
    type: Literal["reasoning"]
    text: StrictStr
    state: Literal["completed"]
    duration_ms: DurationMs | None = None


class StoredToolPart(StoredPart):
    type: StoredToolPartType
    # Provider correlation is opaque and never reused as bounded durable part ID.
    tool_call_id: Annotated[StrictStr, Field(min_length=1)]
    title: StrictStr
    input: StoredToolInputSummary


class StoredToolOutputPart(StoredToolPart):
    state: Literal["completed"]


class StoredToolErrorPart(StoredToolPart):
    state: Literal["failed"]
    error_text: Annotated[StrictStr, Field(min_length=1, max_length=200)]


class StoredDataPart(StoredPart):
    pass


class StoredProjectDocumentDisplay(StoredValue):
    title: Annotated[StrictStr, Field(max_length=160)]
    status: StoredDocumentStatus


class StoredProjectDocumentsDisplayData(StoredValue):
    tool_call_id: Annotated[StrictStr, Field(min_length=1)] | None = Field(
        default=None,
        alias="toolCallId",
    )
    document_count: NonNegativeInt
    documents: tuple[StoredProjectDocumentDisplay, ...] = Field(max_length=5)
    omitted_count: NonNegativeInt
    truncated: StrictBool


class StoredStatementSearchNameResolution(StoredValue):
    method: StrictStr
    type_match_method: StrictStr | None
    ambiguous: StrictBool
    candidate_count: StrictInt


class StoredPdfRegion(StoredValue):
    page_index: StrictInt
    bbox_2d: tuple[StrictFloat, StrictFloat, StrictFloat, StrictFloat]


class StoredLineRegion(StoredValue):
    page_index: StrictInt
    bbox_2d: tuple[StrictFloat, StrictFloat, StrictFloat, StrictFloat] | None
    global_line_index: StrictInt | None = None
    block_index: StrictInt | None = None
    line_index: StrictInt | None = None


class StoredCitationLineTarget(StoredValue):
    kind: Literal["lines"]
    regions: tuple[StoredLineRegion, ...] = Field(max_length=64)


class StoredCitationPdfTarget(StoredValue):
    kind: Literal["pdf"]
    page_indices: tuple[StrictInt, ...] = Field(alias="pageIndices", max_length=64)
    regions: tuple[StoredPdfRegion, ...] = Field(max_length=64)


StoredCitationTarget = Annotated[
    StoredCitationLineTarget | StoredCitationPdfTarget,
    Field(discriminator="kind"),
]


class StoredReadFileCitationSource(StoredValue):
    citation_id: StrictStr = Field(alias="citationId")
    document_id: StrictStr = Field(alias="documentId")
    title: Annotated[StrictStr, Field(max_length=160)]
    start_line: PositiveInt = Field(alias="startLine")
    end_line: PositiveInt = Field(alias="endLine")
    target: StoredCitationLineTarget


class StoredReadFileDisplayData(StoredValue):
    tool_call_id: Annotated[StrictStr, Field(min_length=1)] | None = Field(
        default=None,
        alias="toolCallId",
    )
    document_title: Annotated[StrictStr, Field(max_length=160)]
    show_document_label: StrictBool
    requested_offset: PositiveInt
    effective_limit: PositiveInt
    start_line: PositiveInt
    end_line: PositiveInt
    total_lines: PositiveInt
    preview: Annotated[StrictStr, Field(max_length=800)]
    source: StoredReadFileCitationSource | None = None


class StoredStatementSearchSourceData(StoredValue):
    tool_call_id: Annotated[StrictStr, Field(min_length=1)] | None = Field(
        default=None,
        alias="toolCallId",
    )
    citation_id: StrictStr = Field(alias="citationId")
    document_id: StrictStr = Field(alias="documentId")
    title: StrictStr
    statement_index: StrictInt = Field(alias="statementIndex")
    name: StrictStr
    source_ref: StrictStr | None = Field(default=None, alias="sourceRef")
    target: StoredCitationTarget | None
    snippet: StrictStr | None = None
    name_resolution: StoredStatementSearchNameResolution | None = None


class StoredMarkdownLocation(StoredValue):
    start_line: StrictInt | None
    end_line: StrictInt | None
    start_offset: StrictInt | None
    end_offset: StrictInt | None


class StoredRagCompanionTarget(StoredValue):
    """Historical companions may lack recorded Markdown provenance."""

    statement_index: NonNegativeInt = Field(alias="statementIndex")
    name: StrictStr
    part_kind: Literal["statement", "proof"] = Field(alias="partKind")
    markdown_location: StoredMarkdownLocation | None = Field(
        default=None, alias="markdownLocation"
    )
    target: StoredCitationTarget | None


class StoredRagCitationSource(StoredValue):
    """Preserve recorded provenance without requiring it in older history.

    Live admission requires these fields for new sources. Missing historical
    values stay missing through hydration and Fork; readers do not infer them.
    """

    citation_id: StrictStr = Field(alias="citationId")
    source_ref: StrictStr = Field(alias="sourceRef")
    document_id: StrictStr = Field(alias="documentId")
    title: StrictStr
    chunk_id: StrictStr = Field(alias="chunkId")
    rank: PositiveInt | None = None
    score: StrictFloat | None = None
    markdown_location: StoredMarkdownLocation | None = Field(
        default=None, alias="markdownLocation"
    )
    target: StoredCitationTarget | None
    companions: tuple[StoredRagCompanionTarget, ...] = ()
    snippet: StrictStr | None = None


class StoredRagSourcesData(StoredValue):
    tool_call_id: Annotated[StrictStr, Field(min_length=1)] | None = Field(
        default=None,
        alias="toolCallId",
    )
    sources: tuple[StoredRagCitationSource, ...] = Field(max_length=20)


class StoredExternalSourceArtifactEntry(StoredValue):
    source: Literal["nlab", "stacks", "wikipedia", "arxiv"]
    article_id: StrictStr
    upstream_source_key: StrictStr
    title: StrictStr
    canonical_url: StrictStr
    section_label_or_tag: StrictStr | None
    exact_model_visible_text: StrictStr
    canonical_text: StrictStr
    display_markdown: Annotated[StrictStr, Field(min_length=1, max_length=50_000)]
    result_kind: Literal["search", "fetch"]
    source_ref: StrictStr | None = None
    start_offset: StrictInt | None = None
    end_offset: StrictInt | None = None
    canonical_source_length: StrictInt | None = None
    renderer: Literal["official", "ar5iv"] | None = None


class StoredExternalSourceStatus(StoredValue):
    source: Literal["nlab", "stacks", "wikipedia"]
    status: Literal["success", "no_results", "error"]


class StoredExternalSourceToolDisplayData(StoredValue):
    tool_call_id: Annotated[StrictStr, Field(min_length=1)] | None = Field(
        default=None,
        alias="toolCallId",
    )
    result_kind: Literal["search", "fetch"]
    entries: tuple[StoredExternalSourceArtifactEntry, ...] = Field(max_length=20)
    source_statuses: tuple[StoredExternalSourceStatus, ...] = Field(
        default=(), max_length=3
    )


class StoredStatementSearchSourcePart(StoredDataPart):
    type: Literal["data-statement-search-source"]
    data: StoredStatementSearchSourceData


class StoredRagSourcesPart(StoredDataPart):
    type: Literal["data-rag-sources"]
    data: StoredRagSourcesData


class StoredReadFileResultPart(StoredDataPart):
    type: Literal["data-read-file-result"]
    data: StoredReadFileDisplayData


class StoredProjectDocumentsResultPart(StoredDataPart):
    type: Literal["data-project-documents-result"]
    data: StoredProjectDocumentsDisplayData


class StoredExternalSourceToolResultPart(StoredDataPart):
    type: Literal["data-external-source-tool-result"]
    data: StoredExternalSourceToolDisplayData


class StoredSavedArtifactDisplayData(StoredValue):
    tool_call_id: Annotated[StrictStr, Field(min_length=1)] | None = Field(
        default=None, alias="toolCallId"
    )
    project_id: Annotated[StrictStr, Field(min_length=1)]
    artifact_id: Annotated[StrictStr, Field(min_length=1)]
    filename: Annotated[StrictStr, Field(min_length=1, max_length=255)]
    title: Annotated[StrictStr, Field(min_length=1, max_length=255)]
    updated_at: Annotated[StrictStr, Field(min_length=1)]


class StoredSavedArtifactResultPart(StoredDataPart):
    type: Literal["data-saved-artifact-result"]
    data: StoredSavedArtifactDisplayData


class StoredCitationExclusionsData(StoredValue):
    canonical_ids: tuple[StrictStr, ...] = Field(alias="canonicalIds")
    aliases: tuple[StrictStr, ...]


class StoredCitationExclusionsPart(StoredDataPart):
    type: Literal["data-citation-exclusions"]
    data: StoredCitationExclusionsData


class StoredStatementMentionOccurrence(StoredValue):
    text_part_id: PartId
    start_utf16: NonNegativeInt
    end_utf16: Annotated[StrictInt, Field(gt=0)]
    overlap_group: StrictStr | None
    statement_index: NonNegativeInt
    statement_name: Annotated[StrictStr, Field(min_length=1)]
    snippet: Annotated[StrictStr, Field(min_length=1)] | None = None


class StoredStatementMentionAnnotationsData(StoredValue):
    occurrences: tuple[StoredStatementMentionOccurrence, ...]


class StoredStatementMentionAnnotationsPart(StoredPart):
    type: Literal["data-statement-mention-annotations"]
    data: StoredStatementMentionAnnotationsData


StoredToolPartUnion = Annotated[
    StoredToolOutputPart | StoredToolErrorPart,
    Field(discriminator="state"),
]

MessagePart = Annotated[
    StoredTextPart
    | StoredReasoningPart
    | StoredToolPartUnion
    | StoredStatementSearchSourcePart
    | StoredRagSourcesPart
    | StoredReadFileResultPart
    | StoredProjectDocumentsResultPart
    | StoredExternalSourceToolResultPart
    | StoredSavedArtifactResultPart
    | StoredCitationExclusionsPart
    | StoredStatementMentionAnnotationsPart,
    Field(union_mode="left_to_right"),
]


class MessagePartsDocumentV1(StoredValue):
    """Current durable product transcript representation."""

    schema_version: Literal[1]
    parts: tuple[MessagePart, ...] = Field(min_length=1)

    @model_validator(mode="before")
    @classmethod
    def require_exact_integer_version(cls, value: object) -> object:
        if isinstance(value, Mapping):
            version = value.get("schema_version")
            if isinstance(version, bool) or not isinstance(version, int):
                raise TypeError("message parts schema version must be an integer")
        return value

    def validate_owned_references(self) -> MessagePartsDocumentV1:
        """Admit the stable IDs and annotation links allocated by the writer."""

        ids = [part.id for part in self.parts]
        if len(ids) != len(set(ids)):
            raise ValueError("message part IDs must be unique within their message")
        text_lengths = {
            part.id: len(part.text.encode("utf-16-le")) // 2
            for part in self.parts
            if isinstance(part, StoredTextPart)
        }
        annotations = [
            part
            for part in self.parts
            if isinstance(part, StoredStatementMentionAnnotationsPart)
        ]
        if len(annotations) > 1 or (
            annotations and self.parts[-1] is not annotations[0]
        ):
            raise ValueError("statement annotations must be the final unique part")
        for annotation in annotations:
            for occurrence in annotation.data.occurrences:
                length = text_lengths.get(occurrence.text_part_id)
                if length is None:
                    raise ValueError(
                        "statement mention references an unknown text part"
                    )
                if occurrence.end_utf16 > length:
                    raise ValueError("statement mention interval exceeds its text part")
        return self


MESSAGE_PART_ADAPTER = TypeAdapter(MessagePart)
