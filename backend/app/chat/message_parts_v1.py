"""Frozen DTOs for durable chat message-parts schema version 1.

These classes describe bytes already owned by SQL.  They intentionally do not
inherit from, or embed, the live ``Assistant*`` construction models.  Runtime
payload changes therefore cannot silently redefine an existing v1 row.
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
    field_validator,
    model_validator,
)

from app.documents.regions import (
    line_regions_to_payload,
    normalize_line_regions_for_app,
    normalize_pdf_regions_for_app,
    pdf_regions_to_payload,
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
]
StoredDocumentStatus = Literal[
    "no_ocr_markdown",
    "ocr_markdown_no_rag_chunks",
    "fully_indexed",
]


class StoredValueV1(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)


class StoredPartV1(StoredValueV1):
    id: PartId

    @model_validator(mode="after")
    def require_stripped_id(self) -> StoredPartV1:
        if self.id != self.id.strip():
            raise ValueError("message part IDs must be stripped")
        return self


class StoredToolInputSummaryV1(StoredValueV1):
    summary: Annotated[StrictStr, Field(min_length=1, max_length=200)]


class StoredTextPart(StoredPartV1):
    type: Literal["text"]
    text: StrictStr
    state: Literal["completed"]


class StoredReasoningPart(StoredPartV1):
    type: Literal["reasoning"]
    text: StrictStr
    state: Literal["completed"]
    duration_ms: DurationMs | None = None


class StoredToolPartV1(StoredPartV1):
    type: StoredToolPartType
    # Opaque provider correlation: it is not an application part identity.
    tool_call_id: Annotated[StrictStr, Field(min_length=1)]
    title: StrictStr
    input: StoredToolInputSummaryV1


class StoredToolOutputPart(StoredToolPartV1):
    state: Literal["completed"]


class StoredToolErrorPart(StoredToolPartV1):
    state: Literal["failed"]
    error_text: Annotated[StrictStr, Field(min_length=1, max_length=200)]


class StoredDataPartV1(StoredPartV1):
    pass


class StoredToolCorrelatedDataV1(StoredValueV1):
    # Rows written before tool/data correlation was explicit omit this field.
    tool_call_id: Annotated[StrictStr, Field(min_length=1)] | None = Field(
        default=None,
        alias="toolCallId",
    )


class StoredProjectDocumentDisplayV1(StoredValueV1):
    title: Annotated[StrictStr, Field(max_length=160)]
    status: StoredDocumentStatus


class StoredProjectDocumentsDisplayDataV1(StoredToolCorrelatedDataV1):
    document_count: NonNegativeInt
    documents: tuple[StoredProjectDocumentDisplayV1, ...] = Field(max_length=5)
    omitted_count: NonNegativeInt
    truncated: StrictBool

    @model_validator(mode="after")
    def require_consistent_document_count(
        self,
    ) -> StoredProjectDocumentsDisplayDataV1:
        if self.document_count != len(self.documents) + self.omitted_count:
            raise ValueError(
                "document display count must include shown and omitted rows"
            )
        return self


class StoredStatementSearchNameResolutionV1(StoredValueV1):
    method: StrictStr
    type_match_method: StrictStr | None
    ambiguous: StrictBool
    candidate_count: StrictInt


class StoredPdfRegionV1(StoredValueV1):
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


class StoredLineRegionV1(StoredValueV1):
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
        geometry_value = dict(value)
        for key in explicit_nulls:
            geometry_value.pop(key)
        payload: dict[str, Any] = dict(
            line_regions_to_payload(
                normalize_line_regions_for_app(
                    [geometry_value], field_name="line_regions"
                )
            )[0]
        )
        payload.update(dict.fromkeys(explicit_nulls))
        payload.update({key: item for key, item in value.items() if key not in payload})
        return payload


class StoredCitationLineTargetV1(StoredValueV1):
    kind: Literal["lines"]
    regions: tuple[StoredLineRegionV1, ...] = Field(max_length=64)


class StoredCitationPdfTargetV1(StoredValueV1):
    kind: Literal["pdf"]
    page_indices: tuple[StrictInt, ...] = Field(alias="pageIndices", max_length=64)
    regions: tuple[StoredPdfRegionV1, ...] = Field(max_length=64)


StoredCitationTargetV1 = Annotated[
    StoredCitationLineTargetV1 | StoredCitationPdfTargetV1,
    Field(discriminator="kind"),
]


class StoredReadFileCitationSourceV1(StoredValueV1):
    citation_id: StrictStr = Field(alias="citationId")
    document_id: StrictStr = Field(alias="documentId")
    title: Annotated[StrictStr, Field(max_length=160)]
    start_line: PositiveInt = Field(alias="startLine")
    end_line: PositiveInt = Field(alias="endLine")
    target: StoredCitationLineTargetV1

    @model_validator(mode="after")
    def require_ordered_range(self) -> StoredReadFileCitationSourceV1:
        if self.end_line < self.start_line:
            raise ValueError("read citation line range must be ordered")
        if not any(region.bbox_2d is not None for region in self.target.regions):
            raise ValueError("read citation requires drawable line geometry")
        return self


class StoredReadFileDisplayDataV1(StoredToolCorrelatedDataV1):
    document_title: Annotated[StrictStr, Field(max_length=160)]
    show_document_label: StrictBool
    requested_offset: PositiveInt
    requested_limit: PositiveInt
    start_line: PositiveInt
    end_line: PositiveInt
    total_lines: PositiveInt
    preview: Annotated[StrictStr, Field(max_length=800)]
    source: StoredReadFileCitationSourceV1 | None = None

    @model_validator(mode="after")
    def require_valid_actual_range(self) -> StoredReadFileDisplayDataV1:
        if self.end_line < self.start_line or self.end_line > self.total_lines:
            raise ValueError("read display line range must be ordered and in bounds")
        if self.source is not None and (
            self.source.start_line != self.start_line
            or self.source.end_line != self.end_line
        ):
            raise ValueError("read citation range must match the displayed range")
        return self


class StoredStatementSearchSourceDataV1(StoredToolCorrelatedDataV1):
    citation_id: StrictStr = Field(alias="citationId")
    document_id: StrictStr = Field(alias="documentId")
    title: StrictStr
    statement_index: StrictInt = Field(alias="statementIndex")
    name: StrictStr
    target: StoredCitationTargetV1 | None
    snippet: StrictStr | None = None
    name_resolution: StoredStatementSearchNameResolutionV1 | None = None


class StoredRagCompanionTargetV1(StoredValueV1):
    statement_index: NonNegativeInt = Field(alias="statementIndex")
    name: StrictStr
    part_kind: Literal["statement", "proof"] = Field(alias="partKind")
    target: StoredCitationTargetV1 | None


class StoredRagCitationSourceV1(StoredValueV1):
    citation_id: StrictStr = Field(alias="citationId")
    source_ref: StrictStr = Field(alias="sourceRef")
    document_id: StrictStr = Field(alias="documentId")
    title: StrictStr
    chunk_id: StrictStr = Field(alias="chunkId")
    target: StoredCitationTargetV1 | None
    companions: tuple[StoredRagCompanionTargetV1, ...] = ()
    snippet: StrictStr | None = None


class StoredRagSourcesDataV1(StoredToolCorrelatedDataV1):
    sources: tuple[StoredRagCitationSourceV1, ...] = Field(max_length=20)


class StoredExternalSourceArtifactEntryV1(StoredValueV1):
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
    def require_local_citation_locator(self) -> StoredExternalSourceArtifactEntryV1:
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


class StoredExternalSourceStatusV1(StoredValueV1):
    source: Literal["nlab", "stacks", "wikipedia"]
    status: Literal["success", "no_results", "error"]


class StoredExternalSourceToolDisplayDataV1(StoredToolCorrelatedDataV1):
    result_kind: Literal["search", "fetch"]
    entries: tuple[StoredExternalSourceArtifactEntryV1, ...] = Field(max_length=20)
    source_statuses: tuple[StoredExternalSourceStatusV1, ...] = Field(
        default=(), max_length=3
    )


class StoredStatementSearchSourcePart(StoredDataPartV1):
    type: Literal["data-statement-search-source"]
    data: StoredStatementSearchSourceDataV1


class StoredRagSourcesPart(StoredDataPartV1):
    type: Literal["data-rag-sources"]
    data: StoredRagSourcesDataV1


class StoredReadFileResultPart(StoredDataPartV1):
    type: Literal["data-read-file-result"]
    data: StoredReadFileDisplayDataV1


class StoredProjectDocumentsResultPart(StoredDataPartV1):
    type: Literal["data-project-documents-result"]
    data: StoredProjectDocumentsDisplayDataV1


class StoredExternalSourceToolResultPart(StoredDataPartV1):
    type: Literal["data-external-source-tool-result"]
    data: StoredExternalSourceToolDisplayDataV1


class StoredStatementMentionOccurrence(StoredValueV1):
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


class StoredStatementMentionAnnotationsData(StoredValueV1):
    occurrences: tuple[StoredStatementMentionOccurrence, ...]


class StoredStatementMentionAnnotationsPart(StoredPartV1):
    type: Literal["data-statement-mention-annotations"]
    data: StoredStatementMentionAnnotationsData
