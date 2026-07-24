"""Closed public metadata contracts for persisted chat-history responses."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Annotated, Any, Literal, TypeVar, cast

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictInt,
    StrictStr,
    TypeAdapter,
    ValidationError,
    field_validator,
    model_validator,
)
from pydantic.experimental.missing_sentinel import MISSING

from app.chat.context.message_metadata_types import (
    CHAT_MESSAGE_METADATA_SCHEMA_VERSION_KEY,
    CURRENT_CHAT_MESSAGE_METADATA_SCHEMA_VERSION,
)
from app.chat.enums import ChatMessageRole
from app.chat.streaming.protocol import (
    RagCitationSource,
    RagSourcesData,
    StatementSearchSourceData,
    StatementSearchSourceTarget,
)


NonNegativeInt = Annotated[StrictInt, Field(ge=0)]
PositiveInt = Annotated[StrictInt, Field(ge=1)]
NonBlankStr = Annotated[StrictStr, Field(min_length=1)]


class _PublicMetadataModel(BaseModel):
    """Base for public metadata objects whose fields are an exact allowlist."""

    model_config = ConfigDict(extra="forbid")


class PublicChatSelectionRect(_PublicMetadataModel):
    x0: float = Field(allow_inf_nan=False)
    y0: float = Field(allow_inf_nan=False)
    x1: float = Field(allow_inf_nan=False)
    y1: float = Field(allow_inf_nan=False)

    @model_validator(mode="after")
    def require_positive_area(self) -> PublicChatSelectionRect:
        if self.x1 <= self.x0 or self.y1 <= self.y0:
            raise ValueError("selection rectangles must have positive area")
        return self


class PublicChatSelectionPage(_PublicMetadataModel):
    page_index: NonNegativeInt
    rects: list[PublicChatSelectionRect] = Field(min_length=1)


class PublicChatSelection(_PublicMetadataModel):
    """Selection fields used by sent cards and PDF navigation."""

    document_id: StrictStr = Field(min_length=1)
    document_title: StrictStr | None | MISSING = MISSING
    pages: list[PublicChatSelectionPage] = Field(min_length=1)
    text: StrictStr = Field(min_length=1)

    @field_validator("text")
    @classmethod
    def require_non_blank_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("selection text must not be blank")
        return value


class PublicCitationContext(_PublicMetadataModel):
    current_pdf_document_id: StrictStr | None

    @field_validator("current_pdf_document_id")
    @classmethod
    def reject_blank_document_id(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("citation document id must not be blank")
        return value


class PublicStepStartPart(_PublicMetadataModel):
    type: Literal["step-start"]


class PublicTextPart(_PublicMetadataModel):
    model_config = ConfigDict(json_schema_serialization_defaults_required=True)

    type: Literal["text"]
    text: StrictStr
    state: Literal["done"] = "done"


class PublicReasoningPart(_PublicMetadataModel):
    model_config = ConfigDict(json_schema_serialization_defaults_required=True)

    type: Literal["reasoning"]
    text: StrictStr
    state: Literal["done"] = "done"


class PublicProjectDocumentSummary(_PublicMetadataModel):
    id: StrictStr
    title: StrictStr
    status: Literal[
        "no_ocr_markdown",
        "ocr_markdown_no_rag_chunks",
        "fully_indexed",
    ]


class PublicRetrievalStatementMarkdownLocation(_PublicMetadataModel):
    start_line: NonNegativeInt | None
    end_line: NonNegativeInt | None
    start_offset: NonNegativeInt | None | MISSING = MISSING
    end_offset: NonNegativeInt | None | MISSING = MISSING


class PublicStatementMarkdownLocation(_PublicMetadataModel):
    start_line: NonNegativeInt | None
    end_line: NonNegativeInt | None
    start_offset: NonNegativeInt | None
    end_offset: NonNegativeInt | None


class PublicRetrievalStatementResult(_PublicMetadataModel):
    name: StrictStr
    statement_type: StrictStr | None
    author_label: StrictStr | None
    system_number: StrictStr | None
    statement: StrictStr
    proof: StrictStr | None
    reference_names: list[StrictStr]
    used_by_names: list[StrictStr]
    markdown_location: PublicRetrievalStatementMarkdownLocation
    proof_markdown_location: PublicRetrievalStatementMarkdownLocation


class PublicRetrievalResult(_PublicMetadataModel):
    document_id: StrictStr
    document_title: StrictStr
    document_ref: StrictStr
    chunk_id: StrictStr
    source_ref: StrictStr
    citation_id: StrictStr
    score: float = Field(allow_inf_nan=False)
    text: StrictStr
    markdown_location: PublicStatementMarkdownLocation
    statements: list[PublicRetrievalStatementResult]


class PublicDocumentMarkdownRead(_PublicMetadataModel):
    document_id: StrictStr
    title: StrictStr
    content_type: Literal["ocr_markdown"]
    line_numbering: Literal["1-indexed"]
    offset: PositiveInt
    limit: PositiveInt
    total_lines: PositiveInt
    start_line: PositiveInt
    end_line: PositiveInt
    has_more: StrictBool
    next_offset: PositiveInt | None
    truncated_by: Literal["total_chars", "line_limit"] | None
    text: StrictStr


class PublicStatementSearchResult(_PublicMetadataModel):
    document_id: StrictStr
    document_title: StrictStr
    name: StrictStr
    statement: StrictStr
    proof: StrictStr | None
    markdown_location: PublicStatementMarkdownLocation
    proof_markdown_location: PublicStatementMarkdownLocation
    equations: list[StrictStr]
    references: list[StrictStr]
    used_by: list[StrictStr]


class PublicNoToolInput(_PublicMetadataModel):
    pass


class PublicRetrieveProjectContextInput(_PublicMetadataModel):
    query: StrictStr
    scope: Literal["project", "current_pdf", "document"] | None | MISSING = MISSING
    document_id: StrictStr | None | MISSING = MISSING
    limit: NonNegativeInt | MISSING = MISSING


class PublicReadFileInput(_PublicMetadataModel):
    document_id: StrictStr | None | MISSING = MISSING
    offset: PositiveInt | MISSING = MISSING
    limit: PositiveInt | MISSING = MISSING


class PublicStatementSearchInput(_PublicMetadataModel):
    query: StrictStr
    document_id: StrictStr | None | MISSING = MISSING


class _PublicToolPart(_PublicMetadataModel):
    toolCallId: StrictStr = Field(min_length=1)
    title: StrictStr


class PublicListProjectDocumentsInputPart(_PublicToolPart):
    type: Literal["tool-list_project_documents"]
    state: Literal["input-available"]
    input: PublicNoToolInput


class PublicListProjectDocumentsOutputPart(_PublicToolPart):
    type: Literal["tool-list_project_documents"]
    state: Literal["output-available"]
    input: PublicNoToolInput
    output: list[PublicProjectDocumentSummary]


class PublicListProjectDocumentsErrorPart(_PublicToolPart):
    type: Literal["tool-list_project_documents"]
    state: Literal["output-error"]
    input: PublicNoToolInput
    errorText: StrictStr


type PublicListProjectDocumentsPart = Annotated[
    PublicListProjectDocumentsInputPart
    | PublicListProjectDocumentsOutputPart
    | PublicListProjectDocumentsErrorPart,
    Field(discriminator="state"),
]


class PublicRetrieveProjectContextInputPart(_PublicToolPart):
    type: Literal["tool-retrieve_project_context"]
    state: Literal["input-available"]
    input: PublicRetrieveProjectContextInput


class PublicRetrieveProjectContextOutputPart(_PublicToolPart):
    type: Literal["tool-retrieve_project_context"]
    state: Literal["output-available"]
    input: PublicRetrieveProjectContextInput
    output: list[PublicRetrievalResult]


class PublicRetrieveProjectContextErrorPart(_PublicToolPart):
    type: Literal["tool-retrieve_project_context"]
    state: Literal["output-error"]
    input: PublicRetrieveProjectContextInput
    errorText: StrictStr


type PublicRetrieveProjectContextPart = Annotated[
    PublicRetrieveProjectContextInputPart
    | PublicRetrieveProjectContextOutputPart
    | PublicRetrieveProjectContextErrorPart,
    Field(discriminator="state"),
]


class PublicReadFileInputPart(_PublicToolPart):
    type: Literal["tool-read_file"]
    state: Literal["input-available"]
    input: PublicReadFileInput


class PublicReadFileOutputPart(_PublicToolPart):
    type: Literal["tool-read_file"]
    state: Literal["output-available"]
    input: PublicReadFileInput
    output: PublicDocumentMarkdownRead


class PublicReadFileErrorPart(_PublicToolPart):
    type: Literal["tool-read_file"]
    state: Literal["output-error"]
    input: PublicReadFileInput
    errorText: StrictStr


type PublicReadFilePart = Annotated[
    PublicReadFileInputPart | PublicReadFileOutputPart | PublicReadFileErrorPart,
    Field(discriminator="state"),
]


class PublicStatementSearchInputPart(_PublicToolPart):
    type: Literal["tool-statement_search"]
    state: Literal["input-available"]
    input: PublicStatementSearchInput


class PublicStatementSearchOutputPart(_PublicToolPart):
    type: Literal["tool-statement_search"]
    state: Literal["output-available"]
    input: PublicStatementSearchInput
    output: PublicStatementSearchResult | None


class PublicStatementSearchErrorPart(_PublicToolPart):
    type: Literal["tool-statement_search"]
    state: Literal["output-error"]
    input: PublicStatementSearchInput
    errorText: StrictStr


type PublicStatementSearchPart = Annotated[
    PublicStatementSearchInputPart
    | PublicStatementSearchOutputPart
    | PublicStatementSearchErrorPart,
    Field(discriminator="state"),
]


class PublicStatementSearchSourceTarget(StatementSearchSourceTarget):
    kind: Literal["statement", "proof"]
    label: NonBlankStr
    page_indices: list[NonNegativeInt]


class PublicStatementSearchSourceData(StatementSearchSourceData):
    tool_call_id: NonBlankStr = Field(alias="toolCallId")
    document_id: NonBlankStr
    statement_index: NonNegativeInt
    targets: list[PublicStatementSearchSourceTarget]


class PublicRagCitationSource(RagCitationSource):
    model_config = ConfigDict(json_schema_serialization_defaults_required=True)

    source_id: NonBlankStr = Field(alias="sourceId")
    source_ref: NonBlankStr = Field(alias="sourceRef")
    document_id: NonBlankStr = Field(alias="documentId")
    document_ref: NonBlankStr = Field(alias="documentRef")
    chunk_id: NonBlankStr = Field(alias="chunkId")
    citation_id: NonBlankStr = Field(alias="citationId")
    page_indices: list[NonNegativeInt] = Field(alias="pageIndices")
    markdown_start_line: NonNegativeInt | None = Field(alias="markdownStartLine")
    markdown_end_line: NonNegativeInt | None = Field(alias="markdownEndLine")


class PublicRagSourcesData(RagSourcesData):
    tool_call_id: NonBlankStr = Field(alias="toolCallId")
    sources: list[PublicRagCitationSource]


class PublicStatementSearchSourcePart(_PublicMetadataModel):
    type: Literal["data-statement-search-source"]
    id: NonBlankStr | MISSING = MISSING
    data: PublicStatementSearchSourceData


class PublicRagSourcesPart(_PublicMetadataModel):
    type: Literal["data-rag-sources"]
    id: NonBlankStr | MISSING = MISSING
    data: PublicRagSourcesData


PublicUiPart = Annotated[
    PublicStepStartPart
    | PublicTextPart
    | PublicReasoningPart
    | PublicListProjectDocumentsPart
    | PublicRetrieveProjectContextPart
    | PublicReadFilePart
    | PublicStatementSearchPart
    | PublicStatementSearchSourcePart
    | PublicRagSourcesPart,
    Field(discriminator="type"),
]

_public_ui_part_adapter = TypeAdapter(PublicUiPart)


class CurrentChatMessageMetadataInvalidError(RuntimeError):
    """Raised when versioned app-written metadata is mechanically malformed."""


class PublicChatMessageMetadata(_PublicMetadataModel):
    """Consumer-shaped metadata emitted by the public history endpoint."""

    selections: list[PublicChatSelection] | MISSING = Field(
        default=MISSING,
        min_length=1,
    )
    ui_parts: list[PublicUiPart] | MISSING = Field(
        default=MISSING,
        min_length=1,
    )
    citation_context: PublicCitationContext | MISSING = MISSING


def project_public_chat_message_metadata(
    *,
    role: ChatMessageRole,
    metadata: object,
) -> PublicChatMessageMetadata | None:
    """Project one closed privacy allowlist for current and legacy rows.

    Versioned current rows take the mechanical trusted projection. Unversioned
    rows are the evidenced compatibility domain and retain member-by-member
    salvage. The internal version discriminator is never part of the public DTO.
    """

    if not isinstance(metadata, Mapping):
        return None
    schema_version = metadata.get(CHAT_MESSAGE_METADATA_SCHEMA_VERSION_KEY)
    if schema_version == CURRENT_CHAT_MESSAGE_METADATA_SCHEMA_VERSION:
        return _project_current_chat_message_metadata(role=role, metadata=metadata)
    if CHAT_MESSAGE_METADATA_SCHEMA_VERSION_KEY in metadata:
        raise CurrentChatMessageMetadataInvalidError(
            f"Unsupported chat message metadata schema version {schema_version!r}."
        )
    return _project_legacy_chat_message_metadata(role=role, metadata=metadata)


def _project_current_chat_message_metadata(
    *,
    role: ChatMessageRole,
    metadata: Mapping[object, object],
) -> PublicChatMessageMetadata | None:
    if role == ChatMessageRole.human:
        if "selections" not in metadata:
            return None
        selections = [
            _current_public_selection(selection)
            for selection in _current_list(metadata["selections"], "selections")
        ]
        if not selections:
            raise CurrentChatMessageMetadataInvalidError(
                "Current human selections must not be empty."
            )
        return PublicChatMessageMetadata.model_construct(selections=selections)
    if role != ChatMessageRole.ai:
        return None

    ui_parts = None
    if "ui_parts" in metadata:
        raw_parts = _current_list(metadata["ui_parts"], "ui_parts")
        if not raw_parts:
            raise CurrentChatMessageMetadataInvalidError(
                "Current assistant UI parts must not be empty."
            )
        ui_parts = [_current_public_ui_part(part) for part in raw_parts]
    citation_context = (
        _current_public_citation_context(metadata["citation_context"])
        if "citation_context" in metadata
        else None
    )
    if ui_parts is None and citation_context is None:
        return None
    values: dict[str, object] = {}
    if ui_parts is not None:
        values["ui_parts"] = ui_parts
    if citation_context is not None:
        values["citation_context"] = citation_context
    return PublicChatMessageMetadata.model_construct(**cast(Any, values))


def _project_legacy_chat_message_metadata(
    *,
    role: ChatMessageRole,
    metadata: Mapping[object, object],
) -> PublicChatMessageMetadata | None:
    if role == ChatMessageRole.human:
        selections = _project_public_selections(metadata.get("selections"))
        return PublicChatMessageMetadata(selections=selections) if selections else None
    if role != ChatMessageRole.ai:
        return None

    ui_parts = _project_public_ui_parts(metadata.get("ui_parts"))
    citation_context = _project_public_citation_context(
        metadata.get("citation_context")
    )
    if citation_context is None:
        return PublicChatMessageMetadata(ui_parts=ui_parts) if ui_parts else None
    if not ui_parts:
        return PublicChatMessageMetadata(citation_context=citation_context)
    return PublicChatMessageMetadata(
        ui_parts=ui_parts, citation_context=citation_context
    )


def _current_public_selection(value: object) -> PublicChatSelection:
    selection = _current_mapping(value, "selection")
    _require_current_keys(
        selection,
        required={"document_id", "pages", "text"},
        optional={
            "document_title",
            "raw_pdf_text",
            "source_offsets",
            "sentence_indices",
            "statements",
            "selection_expansion",
        },
        label="selection",
    )
    pages = [
        _current_public_selection_page(page)
        for page in _current_list(selection["pages"], "selection.pages")
    ]
    values: dict[str, object] = {
        "document_id": selection["document_id"],
        "pages": pages,
        "text": selection["text"],
    }
    if "document_title" in selection:
        values["document_title"] = selection["document_title"]
    return PublicChatSelection.model_construct(**cast(Any, values))


def _current_public_selection_page(value: object) -> PublicChatSelectionPage:
    page = _current_mapping(value, "selection page")
    _require_current_keys(
        page,
        required={"page_index", "rects"},
        label="selection page",
    )
    rects = [
        _construct_current_model(
            PublicChatSelectionRect,
            rect,
            required={"x0", "y0", "x1", "y1"},
            label="selection rectangle",
        )
        for rect in _current_list(page["rects"], "selection page rects")
    ]
    if not rects:
        raise CurrentChatMessageMetadataInvalidError(
            "Current selection pages must contain rectangles."
        )
    return PublicChatSelectionPage.model_construct(
        page_index=page["page_index"],
        rects=rects,
    )


def _current_public_citation_context(value: object) -> PublicCitationContext:
    return _construct_current_model(
        PublicCitationContext,
        value,
        required={"current_pdf_document_id"},
        label="citation context",
    )


def _current_public_ui_part(value: object) -> PublicUiPart:
    part = _current_mapping(value, "assistant UI part")
    part_type = part.get("type")
    if part_type == "step-start":
        return _construct_current_model(
            PublicStepStartPart,
            part,
            required={"type"},
            label="step-start part",
        )
    if part_type in {
        "tool-list_project_documents",
        "tool-retrieve_project_context",
        "tool-read_file",
        "tool-statement_search",
    }:
        return _current_public_tool_part(part, cast(str, part_type))
    if part_type == "data-statement-search-source":
        return _current_statement_search_source_part(part)
    if part_type == "data-rag-sources":
        return _current_rag_sources_part(part)
    raise CurrentChatMessageMetadataInvalidError(
        f"Unsupported current assistant UI part type {part_type!r}."
    )


def _current_public_tool_part(
    part: Mapping[object, object],
    part_type: str,
) -> PublicUiPart:
    state = part.get("state")
    required = {"type", "toolCallId", "state", "input", "title"}
    if state == "output-available":
        required.add("output")
    elif state == "output-error":
        required.add("errorText")
    elif state != "input-available":
        raise CurrentChatMessageMetadataInvalidError(
            f"Unsupported current tool part state {state!r}."
        )

    input_model: BaseModel
    output: object = None
    if part_type == "tool-list_project_documents":
        input_model = _construct_current_model(
            PublicNoToolInput,
            part["input"],
            required=set(),
            label="list-project-documents input",
        )
        if state == "output-available":
            output = [
                _construct_current_model(
                    PublicProjectDocumentSummary,
                    item,
                    required={"id", "title", "status"},
                    label="project document summary",
                )
                for item in _current_list(part["output"], "project document output")
            ]
        model_types = {
            "input-available": PublicListProjectDocumentsInputPart,
            "output-available": PublicListProjectDocumentsOutputPart,
            "output-error": PublicListProjectDocumentsErrorPart,
        }
    elif part_type == "tool-retrieve_project_context":
        input_model = _construct_current_model(
            PublicRetrieveProjectContextInput,
            part["input"],
            required={"query"},
            optional={"scope", "document_id", "limit"},
            label="retrieve-project-context input",
        )
        if state == "output-available":
            output = [
                _current_retrieval_result(item)
                for item in _current_list(part["output"], "retrieval output")
            ]
        model_types = {
            "input-available": PublicRetrieveProjectContextInputPart,
            "output-available": PublicRetrieveProjectContextOutputPart,
            "output-error": PublicRetrieveProjectContextErrorPart,
        }
    elif part_type == "tool-read_file":
        input_model = _construct_current_model(
            PublicReadFileInput,
            part["input"],
            required=set(),
            optional={"document_id", "offset", "limit"},
            label="read-file input",
        )
        if state == "output-available":
            output = _current_document_markdown_read(part["output"])
        model_types = {
            "input-available": PublicReadFileInputPart,
            "output-available": PublicReadFileOutputPart,
            "output-error": PublicReadFileErrorPart,
        }
    else:
        input_model = _construct_current_model(
            PublicStatementSearchInput,
            part["input"],
            required={"query"},
            optional={"document_id"},
            label="statement-search input",
        )
        if state == "output-available" and part["output"] is not None:
            output = _current_statement_search_result(part["output"])
        model_types = {
            "input-available": PublicStatementSearchInputPart,
            "output-available": PublicStatementSearchOutputPart,
            "output-error": PublicStatementSearchErrorPart,
        }

    overrides: dict[str, object] = {"input": input_model}
    if state == "output-available":
        overrides["output"] = output
    return _construct_current_model(
        model_types[cast(str, state)],
        part,
        required=required,
        label=f"{part_type} part",
        overrides=overrides,
    )


def _current_retrieval_result(value: object) -> PublicRetrievalResult:
    result = _current_mapping(value, "retrieval result")
    required = {
        "document_id",
        "document_title",
        "document_ref",
        "chunk_id",
        "source_ref",
        "citation_id",
        "score",
        "text",
        "markdown_location",
        "statements",
    }
    return _construct_current_model(
        PublicRetrievalResult,
        result,
        required=required,
        label="retrieval result",
        overrides={
            "markdown_location": _current_statement_markdown_location(
                result["markdown_location"]
            ),
            "statements": [
                _current_retrieval_statement(item)
                for item in _current_list(
                    result["statements"],
                    "retrieval statements",
                )
            ],
        },
    )


def _current_retrieval_statement(value: object) -> PublicRetrievalStatementResult:
    statement = _current_mapping(value, "retrieval statement")
    return _construct_current_model(
        PublicRetrievalStatementResult,
        statement,
        required={
            "name",
            "statement_type",
            "author_label",
            "system_number",
            "statement",
            "proof",
            "reference_names",
            "used_by_names",
            "markdown_location",
            "proof_markdown_location",
        },
        label="retrieval statement",
        overrides={
            "markdown_location": _current_retrieval_markdown_location(
                statement["markdown_location"]
            ),
            "proof_markdown_location": _current_retrieval_markdown_location(
                statement["proof_markdown_location"]
            ),
        },
    )


def _current_retrieval_markdown_location(
    value: object,
) -> PublicRetrievalStatementMarkdownLocation:
    return _construct_current_model(
        PublicRetrievalStatementMarkdownLocation,
        value,
        required={"start_line", "end_line"},
        optional={"start_offset", "end_offset"},
        label="retrieval statement markdown location",
    )


def _current_statement_markdown_location(
    value: object,
) -> PublicStatementMarkdownLocation:
    return _construct_current_model(
        PublicStatementMarkdownLocation,
        value,
        required={"start_line", "end_line", "start_offset", "end_offset"},
        label="statement markdown location",
    )


def _current_document_markdown_read(value: object) -> PublicDocumentMarkdownRead:
    return _construct_current_model(
        PublicDocumentMarkdownRead,
        value,
        required={
            "document_id",
            "title",
            "content_type",
            "line_numbering",
            "offset",
            "limit",
            "total_lines",
            "start_line",
            "end_line",
            "has_more",
            "next_offset",
            "truncated_by",
            "text",
        },
        label="document markdown read",
    )


def _current_statement_search_result(value: object) -> PublicStatementSearchResult:
    result = _current_mapping(value, "statement-search result")
    return _construct_current_model(
        PublicStatementSearchResult,
        result,
        required={
            "document_id",
            "document_title",
            "name",
            "statement",
            "proof",
            "markdown_location",
            "proof_markdown_location",
            "equations",
            "references",
            "used_by",
        },
        label="statement-search result",
        overrides={
            "markdown_location": _current_statement_markdown_location(
                result["markdown_location"]
            ),
            "proof_markdown_location": _current_statement_markdown_location(
                result["proof_markdown_location"]
            ),
        },
    )


def _current_statement_search_source_part(
    part: Mapping[object, object],
) -> PublicStatementSearchSourcePart:
    data = _current_mapping(part.get("data"), "statement-search source data")
    targets = [
        _construct_current_model(
            PublicStatementSearchSourceTarget,
            target,
            required={"kind", "label", "page_indices", "line_regions", "pdf_regions"},
            label="statement-search source target",
            overrides=_current_source_geometry(target),
        )
        for target in _current_list(data["targets"], "statement-search targets")
    ]
    data_model = _construct_current_model(
        PublicStatementSearchSourceData,
        data,
        required={
            "toolCallId",
            "document_id",
            "document_title",
            "statement_index",
            "name",
            "targets",
        },
        label="statement-search source data",
        overrides={"targets": targets},
    )
    return _construct_current_model(
        PublicStatementSearchSourcePart,
        part,
        required={"type", "data"},
        optional={"id"},
        label="statement-search source part",
        overrides={"data": data_model},
    )


def _current_rag_sources_part(
    part: Mapping[object, object],
) -> PublicRagSourcesPart:
    data = _current_mapping(part.get("data"), "RAG sources data")
    sources = []
    for source_value in _current_list(data["sources"], "RAG sources"):
        source = _current_mapping(source_value, "RAG source")
        sources.append(
            _construct_current_model(
                PublicRagCitationSource,
                source,
                required={
                    "sourceId",
                    "sourceRef",
                    "documentId",
                    "documentRef",
                    "documentTitle",
                    "chunkId",
                    "citationId",
                    "title",
                    "pageIndices",
                    "markdownStartLine",
                    "markdownEndLine",
                    "line_regions",
                    "pdf_regions",
                    "snippet",
                },
                label="RAG source",
                overrides=_current_source_geometry(source),
            )
        )
    data_model = _construct_current_model(
        PublicRagSourcesData,
        data,
        required={"toolCallId", "sources"},
        label="RAG sources data",
        overrides={"sources": sources},
    )
    return _construct_current_model(
        PublicRagSourcesPart,
        part,
        required={"type", "data"},
        optional={"id"},
        label="RAG sources part",
        overrides={"data": data_model},
    )


def _current_source_geometry(value: object) -> dict[str, object]:
    source = _current_mapping(value, "source geometry")
    return {
        "line_regions": [
            _current_region(region, line_region=True)
            for region in _current_list(source["line_regions"], "line regions")
        ],
        "pdf_regions": [
            _current_region(region, line_region=False)
            for region in _current_list(source["pdf_regions"], "PDF regions")
        ],
    }


def _current_region(value: object, *, line_region: bool) -> dict[str, object]:
    region = _current_mapping(value, "source region")
    required = {"page_index", "bbox_2d"}
    optional = (
        {"global_line_index", "block_index", "line_index"} if line_region else set()
    )
    _require_current_keys(
        region,
        required=required,
        optional=optional,
        label="source region",
    )
    return {cast(str, key): region[key] for key in required | optional if key in region}


_CurrentModelT = TypeVar("_CurrentModelT", bound=BaseModel)


def _construct_current_model(
    model_type: type[_CurrentModelT],
    value: object,
    *,
    required: set[str],
    label: str,
    optional: set[str] | None = None,
    overrides: Mapping[str, object] | None = None,
) -> _CurrentModelT:
    mapping = _current_mapping(value, label)
    allowed_optional = optional or set()
    _require_current_keys(
        mapping,
        required=required,
        optional=allowed_optional,
        label=label,
    )
    values = {
        cast(str, key): mapping[key]
        for key in required | allowed_optional
        if key in mapping
    }
    if overrides:
        values.update(overrides)
    return model_type.model_construct(**cast(Any, values))


def _current_mapping(value: object, label: str) -> Mapping[object, object]:
    if not isinstance(value, Mapping):
        raise CurrentChatMessageMetadataInvalidError(
            f"Current {label} must be an object."
        )
    return value


def _current_list(value: object, label: str) -> list[object]:
    if not isinstance(value, list):
        raise CurrentChatMessageMetadataInvalidError(
            f"Current {label} must be an array."
        )
    return value


def _require_current_keys(
    value: Mapping[object, object],
    *,
    required: set[str],
    label: str,
    optional: set[str] | None = None,
) -> None:
    actual = set(value)
    missing = required - actual
    unexpected = actual - required - (optional or set())
    if missing or unexpected:
        details = []
        if missing:
            details.append(f"missing keys {sorted(missing)!r}")
        if unexpected:
            details.append(
                f"unexpected keys {sorted((repr(key) for key in unexpected))!r}"
            )
        raise CurrentChatMessageMetadataInvalidError(
            f"Current {label} has {' and '.join(details)}."
        )


def _project_public_selections(value: object) -> list[PublicChatSelection]:
    if not isinstance(value, list):
        return []
    projected: list[PublicChatSelection] = []
    for selection in value:
        payload = _public_selection_payload(selection)
        if payload is None:
            continue
        try:
            projected.append(PublicChatSelection.model_validate(payload))
        except ValidationError:
            continue
    return projected


def _public_selection_payload(value: object) -> dict[str, object] | None:
    if not isinstance(value, Mapping):
        return None
    pages = value.get("pages")
    if not isinstance(pages, list):
        return None
    public_pages: list[dict[str, object]] = []
    for page in pages:
        if not isinstance(page, Mapping):
            return None
        rects = page.get("rects")
        if not isinstance(rects, list):
            return None
        public_rects: list[dict[str, object]] = []
        for rect in rects:
            if not isinstance(rect, Mapping):
                return None
            public_rects.append(
                {key: rect[key] for key in ("x0", "y0", "x1", "y1") if key in rect}
            )
        public_pages.append(
            {
                "page_index": page.get("page_index"),
                "rects": public_rects,
            }
        )
    payload: dict[str, object] = {
        "document_id": value.get("document_id"),
        "pages": public_pages,
        "text": value.get("text"),
    }
    if "document_title" in value:
        payload["document_title"] = value["document_title"]
    return payload


def _project_public_ui_parts(value: object) -> list[PublicUiPart]:
    if not isinstance(value, list):
        return []
    projected: list[PublicUiPart] = []
    for part in value:
        try:
            projected.append(_public_ui_part_adapter.validate_python(part))
        except ValidationError:
            continue
    return projected


def _project_public_citation_context(value: object) -> PublicCitationContext | None:
    if not isinstance(value, Mapping) or "current_pdf_document_id" not in value:
        return None
    try:
        return PublicCitationContext.model_validate(
            {"current_pdf_document_id": value["current_pdf_document_id"]}
        )
    except ValidationError:
        return None


__all__ = [
    "PublicChatMessageMetadata",
    "PublicChatSelection",
    "PublicCitationContext",
    "PublicUiPart",
    "project_public_chat_message_metadata",
]
