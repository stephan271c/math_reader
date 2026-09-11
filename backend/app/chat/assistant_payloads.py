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
from uuid import UUID

from pydantic import (
    AfterValidator,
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
from app.external_sources.citations import CITABLE_EXTERNAL_SOURCES
from app.external_sources.contracts import (
    EXTERNAL_SOURCE_PREVIEW_MARKDOWN_MAX_CODE_POINTS,
)

PositiveStrictInt = Annotated[StrictInt, Field(ge=1)]
NonNegativeStrictInt = Annotated[StrictInt, Field(ge=0)]
ReadSourceLimit = Annotated[StrictInt, Field(ge=1, le=MAX_READ_FILE_LIMIT)]
RetrievalTarget = Literal["project", "document"]
ExternalSourceName = Literal["nlab", "stacks", "wikipedia", "arxiv"]
ExternalSourceSearchSourceName = Literal["nlab", "stacks", "wikipedia"]
SourceName = Literal["project", "arxiv", "nlab", "stacks", "wikipedia"]

EXTERNAL_SOURCE_SEARCH_MAX_RESULTS_PER_SOURCE = 5
EXTERNAL_SOURCE_SEARCH_MAX_SOURCES = 3
EXTERNAL_SOURCE_ARTIFACT_MAX_ENTRIES = max(
    20,
    EXTERNAL_SOURCE_SEARCH_MAX_RESULTS_PER_SOURCE * EXTERNAL_SOURCE_SEARCH_MAX_SOURCES,
)


def _require_nonblank_reference(value: str) -> str:
    if not value.strip():
        raise ValueError(
            "reference must not be blank; use a reference from source discovery"
        )
    return value


SourceReference = Annotated[
    StrictStr, Field(min_length=1), AfterValidator(_require_nonblank_reference)
]


def _canonicalize_document_id(value: str) -> str:
    try:
        return str(UUID(value))
    except ValueError as exc:
        raise ValueError("document_id must be a valid UUID") from exc


CanonicalDocumentId = Annotated[
    StrictStr,
    AfterValidator(_canonicalize_document_id),
]

TOOL_INPUT_SUMMARY_MAX_CHARS = 200
TOOL_ERROR_TEXT_MAX_CHARS = 200
CITATION_SOURCE_MAX_COUNT = 20
CITATION_TARGET_MAX_REGIONS = 64
TOOL_RESULT_PREVIEW_MAX_CHARS = 800
TOOL_DOCUMENT_TITLE_MAX_CHARS = 160
TOOL_DOCUMENT_DISPLAY_MAX_COUNT = 5


class AssistantPayload(BaseModel):
    """Closed immutable application value with canonical field spelling."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        populate_by_name=False,
    )


class AssistantNoToolInput(AssistantPayload):
    pass


class AssistantSearchProjectInput(AssistantPayload):
    query: StrictStr
    scope: RetrievalTarget
    document_id: StrictStr | None = None

    @model_validator(mode="after")
    def normalize_document_id(self) -> AssistantSearchProjectInput:
        if self.scope == "project" and self.document_id is not None:
            return self.model_copy(update={"document_id": None})
        if self.scope == "document" and self.document_id is not None:
            return self.model_copy(
                update={"document_id": _canonicalize_document_id(self.document_id)}
            )
        return self


class AssistantReadSourceInput(AssistantPayload):
    source: SourceName = Field(description="Collection containing the source.")
    reference: SourceReference = Field(
        description=(
            "Exact stored project filename, arXiv identifier, canonical nLab page name, "
            "Stacks tag/article key, or canonical Wikipedia article title from discovery."
        )
    )
    offset: PositiveStrictInt = Field(
        default=1,
        description="One-based line in the current readable source; use next_offset to continue.",
    )
    limit: ReadSourceLimit = Field(
        default=DEFAULT_READ_FILE_LIMIT,
        description="Maximum source lines requested, up to 2,000, subject to output-size bounds.",
    )


class AssistantLsInput(AssistantPayload):
    path: StrictStr


class AssistantReadFileInput(AssistantPayload):
    """Native Deep Agents arguments; its offset is zero-based."""

    file_path: StrictStr
    offset: StrictInt = 0
    limit: StrictInt = 100


class AssistantWriteFileInput(AssistantPayload):
    file_path: StrictStr
    content: StrictStr


class AssistantEditFileInput(AssistantPayload):
    file_path: StrictStr
    old_string: StrictStr
    new_string: StrictStr
    replace_all: StrictBool = False


class AssistantGrepInput(AssistantPayload):
    pattern: StrictStr
    path: StrictStr | None = None
    glob: StrictStr | None = None
    output_mode: Literal["files_with_matches", "content", "count"] = (
        "files_with_matches"
    )
    max_count: PositiveStrictInt | None = None


class AssistantTaskInput(AssistantPayload):
    description: StrictStr
    subagent_type: StrictStr


class AssistantTodoItem(AssistantPayload):
    content: StrictStr
    status: Literal["pending", "in_progress", "completed"]


class AssistantWriteTodosInput(AssistantPayload):
    todos: tuple[AssistantTodoItem, ...]


class AssistantSearchStatementsInput(AssistantPayload):
    query: StrictStr
    document_id: CanonicalDocumentId


class AssistantSearchExternalSourcesInput(AssistantPayload):
    query: Annotated[StrictStr, Field(min_length=1)]
    sources: tuple[ExternalSourceSearchSourceName, ...] = Field(
        default=(),
        max_length=EXTERNAL_SOURCE_SEARCH_MAX_SOURCES,
        json_schema_extra={"uniqueItems": True},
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


class AssistantSearchArxivInput(AssistantPayload):
    query: Annotated[StrictStr, Field(min_length=1, max_length=512)]
    authors: tuple[Annotated[StrictStr, Field(min_length=1, max_length=160)], ...] = (
        Field(default=(), max_length=8)
    )
    categories: tuple[Annotated[StrictStr, Field(min_length=1, max_length=32)], ...] = (
        Field(default=(), max_length=8)
    )
    submitted_from: date | None = None
    submitted_until: date | None = None

    @model_validator(mode="after")
    def require_ordered_date_range(self) -> AssistantSearchArxivInput:
        if (
            self.submitted_from is not None
            and self.submitted_until is not None
            and self.submitted_from > self.submitted_until
        ):
            raise ValueError("arXiv submitted date range is reversed")
        return self


type AssistantToolInput = (
    AssistantNoToolInput
    | AssistantSearchProjectInput
    | AssistantReadSourceInput
    | AssistantLsInput
    | AssistantReadFileInput
    | AssistantWriteFileInput
    | AssistantEditFileInput
    | AssistantGrepInput
    | AssistantTaskInput
    | AssistantWriteTodosInput
    | AssistantSearchStatementsInput
    | AssistantSearchExternalSourcesInput
    | AssistantSearchArxivInput
)
PDF_CHAT_TOOL_INPUT_TYPES: Mapping[str, type[AssistantToolInput]] = {
    "ls": AssistantLsInput,
    "read_file": AssistantReadFileInput,
    "write_file": AssistantWriteFileInput,
    "edit_file": AssistantEditFileInput,
    "grep": AssistantGrepInput,
    "task": AssistantTaskInput,
    "write_todos": AssistantWriteTodosInput,
    "list_project_documents": AssistantNoToolInput,
    "search_project": AssistantSearchProjectInput,
    "read_source": AssistantReadSourceInput,
    "search_statements": AssistantSearchStatementsInput,
    "search_external_sources": AssistantSearchExternalSourcesInput,
    "search_arxiv": AssistantSearchArxivInput,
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
    elif isinstance(tool_input, AssistantLsInput):
        text = tool_input.path
    elif isinstance(tool_input, AssistantReadFileInput):
        text = (
            f"{tool_input.file_path}, starting at offset {tool_input.offset}, "
            f"up to {tool_input.limit} lines"
        )
    elif isinstance(tool_input, AssistantWriteFileInput | AssistantEditFileInput):
        text = tool_input.file_path
    elif isinstance(tool_input, AssistantGrepInput):
        text = f"Find: {tool_input.pattern} in {tool_input.path or '/'}"
    elif isinstance(tool_input, AssistantTaskInput):
        text = f"{tool_input.subagent_type}: {tool_input.description}"
    elif isinstance(tool_input, AssistantWriteTodosInput):
        text = f"{len(tool_input.todos)} planned tasks"
    elif isinstance(tool_input, AssistantSearchProjectInput):
        text = f"Query: {tool_input.query}"
    elif isinstance(tool_input, AssistantReadSourceInput):
        text = (
            f"{tool_input.reference} ({tool_input.source}), starting at line "
            f"{tool_input.offset}, up to {tool_input.limit} lines"
        )
    elif isinstance(tool_input, AssistantSearchStatementsInput):
        text = f"Query: {tool_input.query}"
    elif isinstance(tool_input, AssistantSearchExternalSourcesInput):
        source_text = (
            ", ".join(tool_input.sources)
            if tool_input.sources
            else "enabled external sources"
        )
        text = f"Query: {tool_input.query} ({source_text})"
    else:
        text = f"Query: {tool_input.query}"
    normalized = (
        text
        if isinstance(
            tool_input,
            (
                AssistantSearchProjectInput,
                AssistantSearchStatementsInput,
                AssistantSearchExternalSourcesInput,
                AssistantSearchArxivInput,
            ),
        )
        else " ".join(text.split())
    )
    if len(normalized) > TOOL_INPUT_SUMMARY_MAX_CHARS:
        normalized = normalized[: TOOL_INPUT_SUMMARY_MAX_CHARS - 1].rstrip() + "…"
    return AssistantToolInputSummary(summary=normalized)


def safe_tool_error_text(error_text: str | None = None) -> str:
    """Bound already model-safe tool error text for persistence and display."""

    normalized = " ".join((error_text or "").split())
    if not normalized:
        return "Unable to complete this tool call."
    if len(normalized) > TOOL_ERROR_TEXT_MAX_CHARS:
        return normalized[: TOOL_ERROR_TEXT_MAX_CHARS - 1].rstrip() + "…"
    return normalized


class AssistantSavedArtifactReceipt(AssistantPayload):
    """Identity of an independently committed project Markdown write."""

    kind: Literal["saved_artifact"] = "saved_artifact"
    project_id: CanonicalDocumentId
    artifact_id: CanonicalDocumentId
    filename: Annotated[StrictStr, Field(min_length=1, max_length=255)]
    title: Annotated[StrictStr, Field(min_length=1, max_length=255)]
    updated_at: Annotated[StrictStr, Field(min_length=1)]


class AssistantSavedArtifactDisplayData(AssistantPayload):
    tool_call_id: StrictStr | None = Field(default=None, alias="toolCallId")
    project_id: CanonicalDocumentId
    artifact_id: CanonicalDocumentId
    filename: Annotated[StrictStr, Field(min_length=1, max_length=255)]
    title: Annotated[StrictStr, Field(min_length=1, max_length=255)]
    updated_at: Annotated[StrictStr, Field(min_length=1)]


class AssistantCitationExclusionsData(AssistantPayload):
    """Source references excluded by the saved artifact's provenance policy."""

    canonical_ids: tuple[StrictStr, ...] = Field(alias="canonicalIds")
    aliases: tuple[StrictStr, ...]


class AssistantProjectDocumentSummary(AssistantPayload):
    source: Literal["project"]
    reference: SourceReference
    file_path: StrictStr | None = None
    id: StrictStr
    title: StrictStr


class AssistantProjectDocumentsResult(AssistantPayload):
    documents: tuple[AssistantProjectDocumentSummary, ...]
    truncated: StrictBool


class AssistantProjectDocumentArtifact(AssistantProjectDocumentSummary):
    """Internal discovery row retaining status for the tool-result UI."""

    status: ModelDocumentStatus


class AssistantProjectDocumentsArtifact(AssistantPayload):
    documents: tuple[AssistantProjectDocumentArtifact, ...]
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

    tool_call_id: StrictStr | None = Field(default=None, alias="toolCallId")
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


class AssistantRetrievalAdditionalStatementPart(AssistantPayload):
    name: StrictStr
    kind: Literal["statement", "proof"]
    text: StrictStr


class AssistantRetrievalResult(AssistantPayload):
    source: Literal["project"]
    reference: SourceReference
    file_path: StrictStr | None = None
    offset: NonNegativeStrictInt | None = None
    document_id: StrictStr
    document_title: StrictStr
    source_ref: StrictStr
    text: StrictStr
    statements: tuple[AssistantRetrievalStatementContext, ...]
    additional_statement_parts: tuple[
        AssistantRetrievalAdditionalStatementPart, ...
    ] = ()


class AssistantReadSourceOutput(AssistantPayload):
    source: SourceName
    title: StrictStr
    next_offset: PositiveStrictInt | None
    text: StrictStr
    source_ref: Annotated[StrictStr, Field(min_length=1)] | None = None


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
    snippet: Annotated[StrictStr, Field(min_length=1)] | None = None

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


class AssistantStatementSearchMatch(AssistantPayload):
    source: Literal["project"]
    reference: SourceReference
    file_path: StrictStr | None = None
    offset: NonNegativeStrictInt | None = None
    name: StrictStr
    statement: StrictStr
    proof: StrictStr | None
    references: tuple[StrictStr, ...]
    used_by: tuple[StrictStr, ...]
    source_ref: Annotated[StrictStr, Field(min_length=1)]


class AssistantStatementSearchResult(AssistantPayload):
    matches: tuple[AssistantStatementSearchMatch, ...] = Field(max_length=5)


class AssistantExternalSourceLinkedArticle(AssistantPayload):
    source: ExternalSourceSearchSourceName
    reference: SourceReference
    file_path: StrictStr | None = None
    offset: NonNegativeStrictInt | None = None
    title: StrictStr


class AssistantExternalSourceSearchResult(AssistantPayload):
    source: ExternalSourceSearchSourceName
    reference: SourceReference
    file_path: StrictStr | None = None
    offset: NonNegativeStrictInt | None = None
    title: StrictStr
    text: StrictStr
    linked_articles: tuple[AssistantExternalSourceLinkedArticle, ...] = ()
    source_ref: StrictStr | None = None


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
        if any(result.source != self.source for result in self.results):
            raise ValueError("external discovery result source must match its group")
        if self.source in CITABLE_EXTERNAL_SOURCES and any(
            result.source_ref is None or not result.source_ref.strip()
            for result in self.results
        ):
            raise ValueError("local external-source results require source_ref")
        return self


class AssistantExternalSourceSearchOutput(AssistantPayload):
    sources: tuple[AssistantExternalSourceSearchSourceResult, ...] = Field(
        min_length=1,
        max_length=EXTERNAL_SOURCE_SEARCH_MAX_SOURCES,
    )


class AssistantExternalSourceArtifactEntry(AssistantPayload):
    source: ExternalSourceName
    article_id: StrictStr
    upstream_source_key: StrictStr
    title: StrictStr
    canonical_url: StrictStr
    section_label_or_tag: StrictStr | None
    exact_model_visible_text: StrictStr
    canonical_text: StrictStr
    display_markdown: Annotated[
        StrictStr,
        Field(
            min_length=1,
            max_length=EXTERNAL_SOURCE_PREVIEW_MARKDOWN_MAX_CODE_POINTS,
        ),
    ]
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
    def require_local_citation_locator(self) -> AssistantExternalSourceArtifactEntry:
        fields = (
            self.source_ref,
            self.start_offset,
            self.end_offset,
            self.canonical_source_length,
        )
        if self.source in CITABLE_EXTERNAL_SOURCES:
            # Retained unlocated entries remain displayable but cannot become a
            # citation target. Live tool artifacts must carry every locator field.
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


class AssistantExternalSourceToolArtifact(AssistantPayload):
    entries: tuple[AssistantExternalSourceArtifactEntry, ...] = Field(
        max_length=EXTERNAL_SOURCE_ARTIFACT_MAX_ENTRIES
    )


class AssistantExternalReadSourceToolArtifact(AssistantExternalSourceToolArtifact):
    kind: Literal["external"]


class AssistantExternalSourceStatus(AssistantPayload):
    source: ExternalSourceSearchSourceName
    status: Literal["success", "no_results", "error"]


class AssistantExternalSourceToolDisplayData(AssistantPayload):
    tool_call_id: StrictStr | None = Field(default=None, alias="toolCallId")
    result_kind: Literal["search", "fetch"]
    entries: tuple[AssistantExternalSourceArtifactEntry, ...] = Field(
        max_length=EXTERNAL_SOURCE_ARTIFACT_MAX_ENTRIES
    )
    source_statuses: tuple[AssistantExternalSourceStatus, ...] = Field(
        default=(), max_length=EXTERNAL_SOURCE_SEARCH_MAX_SOURCES
    )


class AssistantArxivSearchResult(AssistantPayload):
    source: Literal["arxiv"]
    reference: SourceReference
    file_path: StrictStr | None = None
    offset: NonNegativeStrictInt | None = None
    title: StrictStr
    authors: tuple[StrictStr, ...]
    abstract: StrictStr
    categories: tuple[StrictStr, ...]
    published: StrictStr
    updated: StrictStr


class AssistantArxivSearchOutput(AssistantPayload):
    results: tuple[AssistantArxivSearchResult, ...] = Field(max_length=20)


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


def _is_degenerate_bbox(value: object) -> bool:
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return False
    if not all(
        isinstance(item, (int, float)) and not isinstance(item, bool) for item in value
    ):
        return False
    x0, y0, x1, y1 = value
    return x0 == x1 or y0 == y1


class AssistantCitationLineTarget(AssistantPayload):
    kind: Literal["lines"]
    regions: tuple[AssistantLineRegion, ...] = Field(
        max_length=CITATION_TARGET_MAX_REGIONS
    )

    @model_validator(mode="before")
    @classmethod
    def omit_degenerate_geometry(cls, value: Any) -> Any:
        if not isinstance(value, Mapping) or not isinstance(
            value.get("regions"), (list, tuple)
        ):
            return value
        regions: list[object] = []
        for region in value["regions"]:
            parsed = (
                region
                if isinstance(region, AssistantLineRegion)
                else AssistantLineRegion.model_validate(region)
            )
            if not _is_degenerate_bbox(parsed.bbox_2d):
                regions.append(parsed)
                continue
            if any(
                identity is not None
                for identity in (
                    parsed.global_line_index,
                    parsed.block_index,
                    parsed.line_index,
                )
            ):
                regions.append(parsed.model_copy(update={"bbox_2d": None}))
        return {**value, "regions": regions}


class AssistantCitationPdfTarget(AssistantPayload):
    kind: Literal["pdf"]
    page_indices: tuple[StrictInt, ...] = Field(
        alias="pageIndices",
        max_length=CITATION_TARGET_MAX_REGIONS,
    )
    regions: tuple[AssistantPdfRegion, ...] = Field(
        max_length=CITATION_TARGET_MAX_REGIONS
    )

    @model_validator(mode="before")
    @classmethod
    def omit_degenerate_geometry(cls, value: Any) -> Any:
        if not isinstance(value, Mapping) or not isinstance(
            value.get("regions"), (list, tuple)
        ):
            return value
        regions = [
            region
            if isinstance(region, AssistantPdfRegion)
            else AssistantPdfRegion.model_validate(region)
            for region in value["regions"]
        ]
        return {
            **value,
            "regions": [
                region for region in regions if not _is_degenerate_bbox(region.bbox_2d)
            ],
        }


type AssistantCitationPreferredTarget = Annotated[
    AssistantCitationLineTarget | AssistantCitationPdfTarget,
    Field(discriminator="kind"),
]


class AssistantReadFileCitationSource(AssistantPayload):
    """Exact drawable range returned by a project ``read_source`` call."""

    citation_id: StrictStr = Field(alias="citationId")
    document_id: StrictStr = Field(alias="documentId")
    title: Annotated[StrictStr, Field(max_length=TOOL_DOCUMENT_TITLE_MAX_CHARS)]
    start_line: PositiveStrictInt = Field(alias="startLine")
    end_line: PositiveStrictInt = Field(alias="endLine")
    target: AssistantCitationLineTarget

    @model_validator(mode="after")
    def require_ordered_range(self) -> AssistantReadFileCitationSource:
        if self.end_line < self.start_line:
            raise ValueError("read citation line range must be ordered")
        if not any(region.bbox_2d is not None for region in self.target.regions):
            raise ValueError("read citation requires drawable line geometry")
        return self


class AssistantReadFileArtifact(AssistantPayload):
    """Internal source and display metadata for one successful file read."""

    kind: Literal["project"]
    document_id: StrictStr = Field(alias="documentId")
    title: StrictStr
    requested_offset: PositiveStrictInt = Field(alias="requestedOffset")
    effective_limit: PositiveStrictInt = Field(alias="effectiveLimit")
    total_lines: PositiveStrictInt = Field(alias="totalLines")
    start_line: PositiveStrictInt = Field(alias="startLine")
    end_line: PositiveStrictInt = Field(alias="endLine")
    truncated_by: Literal["total_chars", "line_limit"] | None = Field(
        alias="truncatedBy"
    )
    source: AssistantReadFileCitationSource | None
    # New native reads capture this before framework gutters and citation hints.
    exact_source_text: StrictStr | None = None

    @model_validator(mode="after")
    def require_valid_actual_range(self) -> AssistantReadFileArtifact:
        if self.end_line < self.start_line or self.end_line > self.total_lines:
            raise ValueError("read artifact line range must be ordered and in bounds")
        if self.source is not None and (
            self.source.document_id != self.document_id
            or self.source.title != self.title
            or self.source.start_line != self.start_line
            or self.source.end_line != self.end_line
        ):
            raise ValueError("read citation source must match read artifact metadata")
        return self


type AssistantReadSourceArtifact = Annotated[
    AssistantReadFileArtifact | AssistantExternalReadSourceToolArtifact,
    Field(discriminator="kind"),
]


class AssistantReadFileDisplayData(AssistantPayload):
    """Bounded actual-result projection for project ``read_source`` calls."""

    tool_call_id: StrictStr | None = Field(default=None, alias="toolCallId")
    document_title: Annotated[
        StrictStr,
        Field(max_length=TOOL_DOCUMENT_TITLE_MAX_CHARS),
    ]
    show_document_label: StrictBool
    requested_offset: PositiveStrictInt
    effective_limit: PositiveStrictInt
    start_line: PositiveStrictInt
    end_line: PositiveStrictInt
    total_lines: PositiveStrictInt
    preview: Annotated[
        StrictStr,
        Field(max_length=TOOL_RESULT_PREVIEW_MAX_CHARS),
    ]
    source: AssistantReadFileCitationSource | None = None

    @model_validator(mode="after")
    def require_valid_actual_range(self) -> AssistantReadFileDisplayData:
        if self.end_line < self.start_line or self.end_line > self.total_lines:
            raise ValueError("read display line range must be ordered and in bounds")
        if self.source is not None and (
            self.source.start_line != self.start_line
            or self.source.end_line != self.end_line
        ):
            raise ValueError("read citation range must match the displayed range")
        return self


class AssistantStatementSearchSourcePayload(AssistantPayload):
    """Statement source members independent of artifact/stream call identity."""

    citation_id: StrictStr = Field(alias="citationId")
    document_id: StrictStr = Field(alias="documentId")
    title: StrictStr
    statement_index: StrictInt = Field(alias="statementIndex")
    name: StrictStr
    target: AssistantCitationPreferredTarget | None


class AssistantStatementSearchArtifactSource(AssistantStatementSearchSourcePayload):
    """Internal exact source and resolution data for one statement candidate."""

    source_ref: Annotated[StrictStr, Field(min_length=1)] = Field(alias="sourceRef")
    rank: PositiveStrictInt
    markdown_location: AssistantMarkdownLocation = Field(alias="markdownLocation")
    proof_markdown_location: AssistantMarkdownLocation = Field(
        alias="proofMarkdownLocation"
    )
    name_resolution: AssistantStatementSearchNameResolution = Field(
        alias="nameResolution"
    )

    @model_validator(mode="after")
    def require_canonical_citation_identity(
        self,
    ) -> AssistantStatementSearchArtifactSource:
        expected = f"{self.document_id}:statement:{self.statement_index}"
        if self.citation_id != expected or self.source_ref != expected:
            raise ValueError(
                "statement citationId and sourceRef must match document identity"
            )
        return self


class AssistantStatementSearchArtifact(AssistantPayload):
    sources: tuple[AssistantStatementSearchArtifactSource, ...] = Field(max_length=5)


class AssistantStatementSearchSourceData(AssistantStatementSearchSourcePayload):
    """Statement target plus its complete stored Markdown source."""

    source_ref: Annotated[StrictStr, Field(min_length=1)] | None = Field(
        default=None,
        alias="sourceRef",
    )
    tool_call_id: StrictStr | None = Field(default=None, alias="toolCallId")
    snippet: StrictStr | None = None
    name_resolution: AssistantStatementSearchNameResolution | None = None


class AssistantRagCompanionTarget(AssistantPayload):
    statement_index: NonNegativeStrictInt = Field(alias="statementIndex")
    name: StrictStr
    part_kind: Literal["statement", "proof"] = Field(alias="partKind")
    markdown_location: AssistantMarkdownLocation = Field(alias="markdownLocation")
    target: AssistantCitationPreferredTarget | None


class AssistantRagCitationSource(AssistantPayload):
    citation_id: StrictStr = Field(alias="citationId")
    source_ref: StrictStr = Field(alias="sourceRef")
    document_id: StrictStr = Field(alias="documentId")
    title: StrictStr
    chunk_id: StrictStr = Field(alias="chunkId")
    rank: PositiveStrictInt
    score: StrictFloat
    markdown_location: AssistantMarkdownLocation = Field(alias="markdownLocation")
    target: AssistantCitationPreferredTarget | None
    companions: tuple[AssistantRagCompanionTarget, ...] = ()
    snippet: StrictStr | None = None


class AssistantRagSourcesPayload(AssistantPayload):
    """RAG source members independent of artifact/stream call identity."""

    sources: tuple[AssistantRagCitationSource, ...] = Field(
        max_length=CITATION_SOURCE_MAX_COUNT
    )


class AssistantRagSourcesData(AssistantRagSourcesPayload):
    tool_call_id: StrictStr | None = Field(default=None, alias="toolCallId")


type AssistantToolOutput = (
    AssistantProjectDocumentsResult
    | tuple[AssistantRetrievalResult, ...]
    | AssistantReadSourceOutput
    | AssistantStatementSearchResult
    | AssistantExternalSourceSearchOutput
    | AssistantArxivSearchOutput
    | None
)
