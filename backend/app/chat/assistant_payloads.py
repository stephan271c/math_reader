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
from datetime import date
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

from app.chat.context.model_document_status import ModelDocumentStatus
from app.chat.context.read_file_limits import (
    DEFAULT_READ_FILE_LIMIT,
    MAX_READ_FILE_LIMIT,
)
from app.documents.regions import (
    line_regions_to_payload,
    normalize_line_regions_for_app,
    normalize_pdf_regions_for_app,
    pdf_regions_to_payload,
)
from doc_processing.arxiv.research import admit_versioned_arxiv_id


PositiveStrictInt = Annotated[StrictInt, Field(ge=1)]
NonNegativeStrictInt = Annotated[StrictInt, Field(ge=0)]
RetrievalLimit = Annotated[StrictInt, Field(ge=1, le=20)]
ReadFileLimit = Annotated[StrictInt, Field(ge=1, le=MAX_READ_FILE_LIMIT)]
RetrievalTarget = Literal["project", "current_pdf", "document"]
ExternalSourceName = Literal["nlab", "stacks", "wikipedia", "arxiv"]
ExternalSourceSearchSourceName = Literal["nlab", "stacks", "wikipedia"]

EXTERNAL_SOURCE_SEARCH_MAX_RESULTS_PER_SOURCE = 5
EXTERNAL_SOURCE_SEARCH_MAX_SOURCES = 3
EXTERNAL_SOURCE_FETCH_DEFAULT_MAX_CHARS = 6_000
EXTERNAL_SOURCE_FETCH_MAX_CHARS = 12_000
EXTERNAL_SOURCE_FETCH_MIN_CHARS = 1
EXTERNAL_SOURCE_ARTIFACT_MAX_ENTRIES = max(
    20,
    EXTERNAL_SOURCE_SEARCH_MAX_RESULTS_PER_SOURCE * EXTERNAL_SOURCE_SEARCH_MAX_SOURCES,
)
ExternalSourceSearchLimit = Annotated[
    StrictInt, Field(ge=1, le=EXTERNAL_SOURCE_SEARCH_MAX_RESULTS_PER_SOURCE)
]
ExternalSourceFetchMaxChars = Annotated[
    StrictInt,
    Field(ge=EXTERNAL_SOURCE_FETCH_MIN_CHARS, le=EXTERNAL_SOURCE_FETCH_MAX_CHARS),
]
ArxivSearchLimit = Annotated[StrictInt, Field(ge=1, le=20)]
ArxivReadMaxChars = Annotated[StrictInt, Field(ge=1, le=20_000)]

TOOL_INPUT_SUMMARY_MAX_CHARS = 200
TOOL_ERROR_TEXT_MAX_CHARS = 200
CITATION_SOURCE_MAX_COUNT = 20
CITATION_TARGET_MAX_REGIONS = 64
TOOL_RESULT_PREVIEW_MAX_CHARS = 800
TOOL_DOCUMENT_TITLE_MAX_CHARS = 160
TOOL_DOCUMENT_DISPLAY_MAX_COUNT = 5
RAG_SOURCE_PREVIEW_MAX_CHARS = 320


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
    limit: RetrievalLimit = 5


class AssistantReadFileInput(AssistantPayload):
    document_id: StrictStr | None = None
    offset: PositiveStrictInt = 1
    limit: ReadFileLimit = DEFAULT_READ_FILE_LIMIT


class AssistantStatementSearchInput(AssistantPayload):
    query: StrictStr
    document_id: StrictStr | None = None


class AssistantExternalSourceSearchInput(AssistantPayload):
    query: Annotated[StrictStr, Field(min_length=1)]
    sources: tuple[ExternalSourceSearchSourceName, ...] = Field(
        default=(),
        max_length=EXTERNAL_SOURCE_SEARCH_MAX_SOURCES,
    )
    limit_per_source: ExternalSourceSearchLimit = (
        EXTERNAL_SOURCE_SEARCH_MAX_RESULTS_PER_SOURCE
    )

    @field_validator("query")
    @classmethod
    def reject_blank_query(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("external source search query must not be blank")
        return value

    @field_validator("sources")
    @classmethod
    def reject_duplicate_sources(
        cls, value: tuple[ExternalSourceSearchSourceName, ...]
    ) -> tuple[ExternalSourceSearchSourceName, ...]:
        if len(set(value)) != len(value):
            raise ValueError("external source search sources must be unique")
        return value


class AssistantExternalSourceFetchInput(AssistantPayload):
    article_id: Annotated[StrictStr, Field(min_length=1, max_length=2048)] | None = None
    source: ExternalSourceSearchSourceName | None = None
    title: Annotated[StrictStr, Field(min_length=1, max_length=2048)] | None = None
    section_key: Annotated[StrictStr, Field(min_length=1, max_length=2048)] | None = (
        None
    )
    section_id: Annotated[StrictStr, Field(min_length=1, max_length=4096)] | None = None
    cursor: Annotated[StrictStr, Field(min_length=1, max_length=4096)] | None = None
    navigation_cursor: (
        Annotated[StrictStr, Field(min_length=1, max_length=4096)] | None
    ) = None
    max_chars: ExternalSourceFetchMaxChars = EXTERNAL_SOURCE_FETCH_DEFAULT_MAX_CHARS

    @model_validator(mode="after")
    def require_one_fetch_identity(self) -> AssistantExternalSourceFetchInput:
        has_handle = self.article_id is not None
        has_reference = self.source is not None or self.title is not None
        if has_handle == has_reference:
            raise ValueError(
                "external source fetch requires either article_id or source and title"
            )
        if has_reference and (self.source is None or self.title is None):
            raise ValueError("external source reference requires source and title")
        if has_reference and self.section_id is not None:
            raise ValueError("section_id cannot be mixed with a stable section_key")
        if has_handle and self.section_key is not None:
            raise ValueError("section_key cannot be mixed with an opaque article_id")
        return self


class AssistantArxivSearchInput(AssistantPayload):
    query: Annotated[StrictStr, Field(min_length=1, max_length=512)]
    authors: tuple[Annotated[StrictStr, Field(min_length=1, max_length=160)], ...] = (
        Field(default=(), max_length=8)
    )
    categories: tuple[Annotated[StrictStr, Field(min_length=1, max_length=32)], ...] = (
        Field(default=(), max_length=8)
    )
    submitted_from: date | None = None
    submitted_until: date | None = None
    limit: ArxivSearchLimit = 5

    @model_validator(mode="after")
    def require_ordered_date_range(self) -> AssistantArxivSearchInput:
        if (
            self.submitted_from is not None
            and self.submitted_until is not None
            and self.submitted_from > self.submitted_until
        ):
            raise ValueError("arXiv submitted date range is reversed")
        return self


class AssistantArxivReadInput(AssistantPayload):
    versioned_arxiv_id: Annotated[StrictStr, Field(min_length=1, max_length=72)]
    section_id: Annotated[StrictStr, Field(min_length=1, max_length=64)] | None = None
    cursor: Annotated[StrictStr, Field(min_length=1, max_length=512)] | None = None
    max_chars: ArxivReadMaxChars = 8_000

    @model_validator(mode="after")
    def require_one_navigation_mode(self) -> AssistantArxivReadInput:
        admit_versioned_arxiv_id(self.versioned_arxiv_id)
        if self.section_id is not None and self.cursor is not None:
            raise ValueError("arXiv section_id and cursor are mutually exclusive")
        return self


type AssistantToolInput = (
    AssistantNoToolInput
    | AssistantRetrieveProjectContextInput
    | AssistantReadFileInput
    | AssistantStatementSearchInput
    | AssistantExternalSourceSearchInput
    | AssistantExternalSourceFetchInput
    | AssistantArxivSearchInput
    | AssistantArxivReadInput
)
PDF_CHAT_TOOL_INPUT_TYPES: Mapping[str, type[AssistantToolInput]] = {
    "list_project_documents": AssistantNoToolInput,
    "retrieve_project_context": AssistantRetrieveProjectContextInput,
    "read_file": AssistantReadFileInput,
    "statement_search": AssistantStatementSearchInput,
    "external_source_search": AssistantExternalSourceSearchInput,
    "external_source_fetch": AssistantExternalSourceFetchInput,
    "arxiv_search": AssistantArxivSearchInput,
    "arxiv_read": AssistantArxivReadInput,
}


class AssistantToolInputSummary(AssistantPayload):
    """Small user-facing explanation retained while a tool call is pending."""

    summary: Annotated[
        StrictStr,
        Field(min_length=1, max_length=TOOL_INPUT_SUMMARY_MAX_CHARS),
    ]


def compact_tool_input_summary(
    tool_input: AssistantToolInput,
) -> AssistantToolInputSummary:
    """Project admitted tool arguments to one bounded display-only sentence."""

    if isinstance(tool_input, AssistantNoToolInput):
        text = "All project documents"
    elif isinstance(tool_input, AssistantRetrieveProjectContextInput):
        text = f"Query: {tool_input.query}"
    elif isinstance(tool_input, AssistantReadFileInput):
        text = f"Starting at line {tool_input.offset}, up to {tool_input.limit} lines"
    elif isinstance(tool_input, AssistantStatementSearchInput):
        text = f"Query: {tool_input.query}"
    elif isinstance(tool_input, AssistantExternalSourceSearchInput):
        source_text = (
            ", ".join(tool_input.sources)
            if tool_input.sources
            else "enabled external sources"
        )
        text = f"Query: {tool_input.query} ({source_text})"
    elif isinstance(tool_input, AssistantExternalSourceFetchInput):
        text = (
            f"Article: {tool_input.article_id}"
            if tool_input.article_id is not None
            else f"Article: {tool_input.source}:{tool_input.title}"
        )
    elif isinstance(tool_input, AssistantArxivSearchInput):
        text = f"Query: {tool_input.query}"
    else:
        text = f"arXiv: {tool_input.versioned_arxiv_id}"
    normalized = (
        text
        if isinstance(
            tool_input,
            (
                AssistantRetrieveProjectContextInput,
                AssistantStatementSearchInput,
                AssistantExternalSourceSearchInput,
                AssistantArxivSearchInput,
            ),
        )
        else " ".join(text.split())
    )
    if len(normalized) > TOOL_INPUT_SUMMARY_MAX_CHARS:
        normalized = normalized[: TOOL_INPUT_SUMMARY_MAX_CHARS - 1].rstrip() + "…"
    return AssistantToolInputSummary(summary=normalized)


def safe_tool_error_text() -> str:
    """Return a bounded error safe for persistence and browser display."""

    return "Unable to complete this tool call."


class AssistantProjectDocumentSummary(AssistantPayload):
    id: StrictStr
    title: StrictStr
    status: ModelDocumentStatus


class AssistantProjectDocumentsResult(AssistantPayload):
    documents: tuple[AssistantProjectDocumentSummary, ...]
    truncated: StrictBool


class AssistantProjectDocumentDisplay(AssistantPayload):
    """One UUID-free document row admitted for compact tool rendering."""

    title: Annotated[
        StrictStr,
        Field(max_length=TOOL_DOCUMENT_TITLE_MAX_CHARS),
    ]
    status: ModelDocumentStatus


class AssistantProjectDocumentsDisplayData(AssistantPayload):
    """Bounded result projection for ``list_project_documents``."""

    document_count: NonNegativeStrictInt
    documents: tuple[AssistantProjectDocumentDisplay, ...] = Field(
        max_length=TOOL_DOCUMENT_DISPLAY_MAX_COUNT
    )
    omitted_count: NonNegativeStrictInt
    truncated: StrictBool

    @model_validator(mode="after")
    def require_consistent_document_count(self) -> AssistantProjectDocumentsDisplayData:
        if self.document_count != len(self.documents) + self.omitted_count:
            raise ValueError(
                "document display count must include shown and omitted rows"
            )
        return self


class AssistantMarkdownLocation(AssistantPayload):
    start_line: StrictInt | None
    end_line: StrictInt | None
    start_offset: StrictInt | None
    end_offset: StrictInt | None


class AssistantRetrievalStatementContext(AssistantPayload):
    name: StrictStr
    references: tuple[StrictStr, ...]
    used_by: tuple[StrictStr, ...]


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
    statements: tuple[AssistantRetrievalStatementContext, ...]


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


class AssistantReadFileDisplayData(AssistantPayload):
    """Bounded actual-result projection for ``read_file``."""

    document_title: Annotated[
        StrictStr,
        Field(max_length=TOOL_DOCUMENT_TITLE_MAX_CHARS),
    ]
    show_document_label: StrictBool
    requested_offset: PositiveStrictInt
    requested_limit: PositiveStrictInt
    start_line: PositiveStrictInt
    end_line: PositiveStrictInt
    total_lines: PositiveStrictInt
    preview: Annotated[
        StrictStr,
        Field(max_length=TOOL_RESULT_PREVIEW_MAX_CHARS),
    ]

    @model_validator(mode="after")
    def require_valid_actual_range(self) -> AssistantReadFileDisplayData:
        if self.end_line < self.start_line or self.end_line > self.total_lines:
            raise ValueError("read display line range must be ordered and in bounds")
        return self


class AssistantStatementSearchNameResolution(AssistantPayload):
    method: StrictStr
    type_match_method: StrictStr | None
    ambiguous: StrictBool
    candidate_count: StrictInt


class AssistantStatementMentionOccurrence(AssistantPayload):
    """One resolved, part-relative interval in browser UTF-16 coordinates."""

    text_part_index: NonNegativeStrictInt
    start_utf16: NonNegativeStrictInt
    end_utf16: PositiveStrictInt
    overlap_group: StrictStr | None
    statement_index: NonNegativeStrictInt
    statement_name: Annotated[StrictStr, Field(min_length=1)]

    @field_validator("statement_name")
    @classmethod
    def require_canonical_statement_name(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("statement mention name must not be blank")
        if value != value.strip():
            raise ValueError("statement mention name must be stripped")
        return value

    @model_validator(mode="after")
    def require_nonempty_half_open_interval(
        self,
    ) -> AssistantStatementMentionOccurrence:
        if self.start_utf16 >= self.end_utf16:
            raise ValueError("statement mention interval must be nonempty")
        if self.overlap_group is not None and not self.overlap_group:
            raise ValueError("statement mention overlap group must not be empty")
        return self


class AssistantStatementMentionAnnotationsData(AssistantPayload):
    """Completed backend resolution result, including a confirmed empty result."""

    occurrences: tuple[AssistantStatementMentionOccurrence, ...]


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


class AssistantExternalSourceSearchResult(AssistantPayload):
    article_id: StrictStr
    title: StrictStr
    chunk: StrictStr


class AssistantExternalSourceSearchSourceResult(AssistantPayload):
    source: ExternalSourceSearchSourceName
    status: Literal["success", "no_results", "error"]
    results: tuple[AssistantExternalSourceSearchResult, ...] = Field(
        max_length=EXTERNAL_SOURCE_SEARCH_MAX_RESULTS_PER_SOURCE
    )

    @model_validator(mode="after")
    def require_status_result_consistency(
        self,
    ) -> AssistantExternalSourceSearchSourceResult:
        if self.status == "success" and not self.results:
            raise ValueError("successful external source requires results")
        if self.status != "success" and self.results:
            raise ValueError("empty or failed external source cannot contain results")
        return self


class AssistantExternalSourceSearchOutput(AssistantPayload):
    sources: tuple[AssistantExternalSourceSearchSourceResult, ...] = Field(
        min_length=1,
        max_length=EXTERNAL_SOURCE_SEARCH_MAX_SOURCES,
    )


class AssistantExternalSourceFetchSection(AssistantPayload):
    section_id: StrictStr
    title: StrictStr


class AssistantExternalSourceFetchOutput(AssistantPayload):
    article_id: StrictStr
    title: StrictStr
    content: StrictStr
    next_cursor: StrictStr | None
    next_navigation_cursor: StrictStr | None
    sections: tuple[AssistantExternalSourceFetchSection, ...] | None = None


class AssistantExternalSourceArtifactEntry(AssistantPayload):
    source: ExternalSourceName
    article_id: StrictStr
    upstream_source_key: StrictStr
    title: StrictStr
    canonical_url: StrictStr
    section_label_or_tag: StrictStr | None
    exact_model_visible_text: StrictStr
    result_kind: Literal["search", "fetch"]
    renderer: Literal["official", "ar5iv"] | None = None


class AssistantExternalSourceToolArtifact(AssistantPayload):
    entries: tuple[AssistantExternalSourceArtifactEntry, ...] = Field(
        max_length=EXTERNAL_SOURCE_ARTIFACT_MAX_ENTRIES
    )


class AssistantExternalSourceStatus(AssistantPayload):
    source: ExternalSourceSearchSourceName
    status: Literal["success", "no_results", "error"]


class AssistantExternalSourceToolDisplayData(AssistantPayload):
    result_kind: Literal["search", "fetch"]
    entries: tuple[AssistantExternalSourceArtifactEntry, ...] = Field(
        max_length=EXTERNAL_SOURCE_ARTIFACT_MAX_ENTRIES
    )
    source_statuses: tuple[AssistantExternalSourceStatus, ...] = Field(
        default=(), max_length=EXTERNAL_SOURCE_SEARCH_MAX_SOURCES
    )


class AssistantArxivSearchResult(AssistantPayload):
    versioned_arxiv_id: StrictStr
    title: StrictStr
    authors: tuple[StrictStr, ...]
    abstract: StrictStr
    categories: tuple[StrictStr, ...]
    published: StrictStr
    updated: StrictStr
    canonical_abstract_url: StrictStr
    html_availability: Literal["unknown", "available", "unavailable"]


class AssistantArxivSearchOutput(AssistantPayload):
    results: tuple[AssistantArxivSearchResult, ...] = Field(max_length=20)


class AssistantArxivReadSection(AssistantPayload):
    section_id: StrictStr
    title: StrictStr


class AssistantArxivReadOutput(AssistantPayload):
    versioned_arxiv_id: StrictStr
    title: StrictStr
    content: StrictStr
    section_id: StrictStr
    section_title: StrictStr
    renderer: Literal["official", "ar5iv"]
    canonical_abstract_url: StrictStr
    next_cursor: StrictStr | None
    sections: tuple[AssistantArxivReadSection, ...] | None = None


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


class AssistantCitationLineTarget(AssistantPayload):
    kind: Literal["lines"]
    regions: tuple[AssistantLineRegion, ...] = Field(
        max_length=CITATION_TARGET_MAX_REGIONS
    )


class AssistantCitationPdfTarget(AssistantPayload):
    kind: Literal["pdf"]
    page_indices: tuple[StrictInt, ...] = Field(
        alias="pageIndices",
        max_length=CITATION_TARGET_MAX_REGIONS,
    )
    regions: tuple[AssistantPdfRegion, ...] = Field(
        max_length=CITATION_TARGET_MAX_REGIONS
    )


type AssistantCitationPreferredTarget = Annotated[
    AssistantCitationLineTarget | AssistantCitationPdfTarget,
    Field(discriminator="kind"),
]


class AssistantStatementSearchSourcePayload(AssistantPayload):
    """Statement source members independent of artifact/stream call identity."""

    citation_id: StrictStr = Field(alias="citationId")
    document_id: StrictStr = Field(alias="documentId")
    title: StrictStr
    statement_index: StrictInt = Field(alias="statementIndex")
    name: StrictStr
    target: AssistantCitationPreferredTarget | None


class AssistantStatementSearchSourceData(AssistantStatementSearchSourcePayload):
    """Statement target plus an independently bounded display projection."""

    snippet: (
        Annotated[
            StrictStr,
            Field(max_length=TOOL_RESULT_PREVIEW_MAX_CHARS),
        ]
        | None
    ) = None
    name_resolution: AssistantStatementSearchNameResolution | None = None


class AssistantRagCitationSource(AssistantPayload):
    citation_id: StrictStr = Field(alias="citationId")
    source_ref: StrictStr = Field(alias="sourceRef")
    document_id: StrictStr = Field(alias="documentId")
    title: StrictStr
    chunk_id: StrictStr = Field(alias="chunkId")
    target: AssistantCitationPreferredTarget | None
    snippet: StrictStr | None = None


class AssistantRagSourcesPayload(AssistantPayload):
    """RAG source members independent of artifact/stream call identity."""

    sources: tuple[AssistantRagCitationSource, ...] = Field(
        max_length=CITATION_SOURCE_MAX_COUNT
    )


class AssistantRagSourcesData(AssistantRagSourcesPayload):
    pass


type AssistantToolOutput = (
    AssistantProjectDocumentsResult
    | tuple[AssistantRetrievalResult, ...]
    | AssistantDocumentMarkdownRead
    | AssistantStatementSearchResult
    | AssistantExternalSourceSearchOutput
    | AssistantExternalSourceFetchOutput
    | AssistantArxivSearchOutput
    | AssistantArxivReadOutput
    | None
)
