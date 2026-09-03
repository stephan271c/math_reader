"""Frozen DTOs for the sole durable chat message-parts schema.

Version 2 separates bounded application part identity from opaque provider
tool-call correlation. These DTOs describe bytes owned by SQL and intentionally
do not inherit from, or embed, mutable live ``Assistant*`` construction models.
"""

from __future__ import annotations

from collections.abc import Mapping
from math import isfinite
from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictFloat,
    StrictInt,
    StrictStr,
    TypeAdapter,
    field_validator,
    model_validator,
)

PartId = Annotated[StrictStr, Field(min_length=1, max_length=255)]
PositiveInt = Annotated[StrictInt, Field(ge=1)]
NonNegativeInt = Annotated[StrictInt, Field(ge=0)]
DurationMs = Annotated[StrictInt, Field(ge=0, le=604_800_000)]
StoredToolPartType = Literal[
    "tool-list_project_documents",
    "tool-retrieve_project_context",
    "tool-read_file",
    "tool-statement_search",
    "tool-external_source_search",
    "tool-external_source_fetch",
    "tool-arxiv_search",
    "tool-arxiv_read",
    "tool-unavailable",
]
StoredDocumentStatus = Literal[
    "no_ocr_markdown",
    "ocr_markdown_no_rag_chunks",
    "fully_indexed",
]


def _non_negative_int(value: Mapping[str, Any], key: str) -> int:
    if key not in value:
        raise ValueError(f"{key} is required")
    item = value[key]
    if not isinstance(item, int) or isinstance(item, bool) or item < 0:
        raise ValueError(f"{key} must be a strict non-negative integer")
    return item


def _optional_non_negative_int(value: Mapping[str, Any], key: str) -> int | None:
    if key not in value or value[key] is None:
        return None
    return _non_negative_int(value, key)


def _bbox_2d(value: Any, *, required: bool) -> list[float] | None:
    if value is None and not required:
        return None
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        raise ValueError("bbox_2d must contain exactly four numeric values")
    result: list[float] = []
    for item in value:
        if not isinstance(item, (int, float)) or isinstance(item, bool):
            raise ValueError("bbox_2d must contain only numeric values")
        try:
            number = float(item)
        except OverflowError as exc:
            raise ValueError("bbox_2d must contain only finite numeric values") from exc
        if not isfinite(number):
            raise ValueError("bbox_2d must contain only finite numeric values")
        result.append(number)
    x0, y0, x1, y1 = result
    if x0 >= x1 or y0 >= y1:
        raise ValueError("bbox_2d must satisfy x0 < x1 and y0 < y1")
    return result


class StoredValue(BaseModel):
    # Durable rows use exact stored alias spelling rather than also accepting
    # Python field names.
    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=False)


class StoredPart(StoredValue):
    id: PartId

    @model_validator(mode="after")
    def require_stripped_id(self) -> StoredPart:
        if self.id != self.id.strip():
            raise ValueError("message part IDs must be stripped")
        return self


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

    @model_validator(mode="after")
    def require_consistent_document_count(
        self,
    ) -> StoredProjectDocumentsDisplayData:
        if self.document_count != len(self.documents) + self.omitted_count:
            raise ValueError(
                "document display count must include shown and omitted rows"
            )
        return self


class StoredStatementSearchNameResolution(StoredValue):
    method: StrictStr
    type_match_method: StrictStr | None
    ambiguous: StrictBool
    candidate_count: StrictInt


class StoredPdfRegion(StoredValue):
    page_index: StrictInt
    bbox_2d: tuple[StrictFloat, StrictFloat, StrictFloat, StrictFloat]

    @model_validator(mode="before")
    @classmethod
    def normalize_geometry(cls, value: Any) -> Any:
        if not isinstance(value, Mapping):
            return value
        payload: dict[str, Any] = {
            "page_index": _non_negative_int(value, "page_index"),
            "bbox_2d": _bbox_2d(value.get("bbox_2d"), required=True),
        }
        payload.update({key: item for key, item in value.items() if key not in payload})
        return payload


class StoredLineRegion(StoredValue):
    page_index: StrictInt
    bbox_2d: tuple[StrictFloat, StrictFloat, StrictFloat, StrictFloat] | None
    global_line_index: StrictInt | None = None
    block_index: StrictInt | None = None
    line_index: StrictInt | None = None

    @model_validator(mode="before")
    @classmethod
    def normalize_geometry(cls, value: Any) -> Any:
        if not isinstance(value, Mapping) or "bbox_2d" not in value:
            return value
        optional_identity = ("global_line_index", "block_index", "line_index")
        explicit_nulls = {
            key for key in optional_identity if key in value and value[key] is None
        }
        page_index = _non_negative_int(value, "page_index")
        bbox_2d = _bbox_2d(value["bbox_2d"], required=False)
        identities = {
            key: _optional_non_negative_int(value, key)
            for key in ("global_line_index", "block_index", "line_index")
        }
        if (identities["block_index"] is None) != (identities["line_index"] is None):
            raise ValueError(
                "line region must include both block_index and line_index or neither"
            )
        if (
            bbox_2d is None
            and identities["global_line_index"] is None
            and identities["block_index"] is None
        ):
            raise ValueError(
                "line region must include geometry or a complete line identity"
            )
        payload: dict[str, Any] = {
            "page_index": page_index,
            "bbox_2d": bbox_2d,
            **{key: item for key, item in identities.items() if item is not None},
        }
        payload.update(dict.fromkeys(explicit_nulls))
        payload.update({key: item for key, item in value.items() if key not in payload})
        return payload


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

    @model_validator(mode="after")
    def require_ordered_range(self) -> StoredReadFileCitationSource:
        if self.end_line < self.start_line:
            raise ValueError("read citation line range must be ordered")
        if not any(region.bbox_2d is not None for region in self.target.regions):
            raise ValueError("read citation requires drawable line geometry")
        return self


class StoredReadFileDisplayData(StoredValue):
    tool_call_id: Annotated[StrictStr, Field(min_length=1)] | None = Field(
        default=None,
        alias="toolCallId",
    )
    document_title: Annotated[StrictStr, Field(max_length=160)]
    show_document_label: StrictBool
    requested_offset: PositiveInt
    requested_limit: PositiveInt
    start_line: PositiveInt
    end_line: PositiveInt
    total_lines: PositiveInt
    preview: Annotated[StrictStr, Field(max_length=800)]
    source: StoredReadFileCitationSource | None = None

    @model_validator(mode="after")
    def require_valid_actual_range(self) -> StoredReadFileDisplayData:
        if self.end_line < self.start_line or self.end_line > self.total_lines:
            raise ValueError("read display line range must be ordered and in bounds")
        if self.source is not None and (
            self.source.start_line != self.start_line
            or self.source.end_line != self.end_line
        ):
            raise ValueError("read citation range must match the displayed range")
        return self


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
    """Retained schema-v2 rows may predate companion Markdown locations."""

    statement_index: NonNegativeInt = Field(alias="statementIndex")
    name: StrictStr
    part_kind: Literal["statement", "proof"] = Field(alias="partKind")
    markdown_location: StoredMarkdownLocation | None = Field(
        default=None, alias="markdownLocation"
    )
    target: StoredCitationTarget | None


class StoredRagCitationSource(StoredValue):
    """Retained schema-v2 rows may predate rank, score, and Markdown locations."""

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

    @field_validator("display_markdown")
    @classmethod
    def require_nonblank_display_markdown(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("external-source display Markdown must not be blank")
        return value

    @model_validator(mode="after")
    def require_local_citation_locator(self) -> StoredExternalSourceArtifactEntry:
        fields = (
            self.source_ref,
            self.start_offset,
            self.end_offset,
            self.canonical_source_length,
        )
        if self.source in {"nlab", "stacks"}:
            if all(value is None for value in fields):
                return self
            if any(value is None for value in fields):
                raise ValueError("local external-source locator must be complete")
            assert self.source_ref is not None
            assert self.start_offset is not None
            assert self.end_offset is not None
            assert self.canonical_source_length is not None
            if not self.source_ref.strip():
                raise ValueError("external-source source_ref must not be blank")
            if not (
                0 <= self.start_offset < self.end_offset <= self.canonical_source_length
            ):
                raise ValueError("external-source locator must be in canonical source")
            if len(self.canonical_text) != self.end_offset - self.start_offset:
                raise ValueError(
                    "external-source canonical text must match locator span"
                )
        elif any(value is not None for value in fields):
            raise ValueError("unlocated external sources cannot contain locator fields")
        return self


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


class StoredStatementMentionOccurrence(StoredValue):
    text_part_id: PartId
    start_utf16: NonNegativeInt
    end_utf16: Annotated[StrictInt, Field(gt=0)]
    overlap_group: StrictStr | None
    statement_index: NonNegativeInt
    statement_name: Annotated[StrictStr, Field(min_length=1)]
    snippet: Annotated[StrictStr, Field(min_length=1)] | None = None

    @model_validator(mode="after")
    def validate_interval_and_names(self) -> StoredStatementMentionOccurrence:
        if self.end_utf16 <= self.start_utf16:
            raise ValueError("statement mention intervals must have positive length")
        if self.statement_name != self.statement_name.strip():
            raise ValueError("statement mention names must be stripped")
        if self.overlap_group is not None and not self.overlap_group.strip():
            raise ValueError("overlap groups must be nonblank when present")
        return self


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
    | StoredStatementMentionAnnotationsPart,
    Field(union_mode="left_to_right"),
]


class MessagePartsDocumentV2(StoredValue):
    """Current durable product transcript representation."""

    schema_version: Literal[2]
    parts: tuple[MessagePart, ...] = Field(min_length=1)

    @model_validator(mode="before")
    @classmethod
    def require_exact_integer_version(cls, value: object) -> object:
        if isinstance(value, Mapping):
            version = value.get("schema_version")
            if isinstance(version, bool) or not isinstance(version, int):
                raise TypeError("message parts schema version must be an integer")
        return value

    @model_validator(mode="after")
    def validate_owned_references(self) -> MessagePartsDocumentV2:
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
