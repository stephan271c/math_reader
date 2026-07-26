"""Closed public metadata contracts for persisted chat-history responses."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Annotated, Any, Literal, TypeVar, cast

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SerializeAsAny,
    StrictBool,
    StrictInt,
    StrictStr,
    field_serializer,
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
    StatementSearchSourceIdentifier,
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
    statement_type: StrictStr | None | MISSING = MISSING
    author_label: StrictStr | None | MISSING = MISSING
    system_number: StrictStr | None | MISSING = MISSING
    identifiers: list[StatementSearchSourceIdentifier] | MISSING = MISSING
    aliases: list[StrictStr] | MISSING = MISSING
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

    @field_serializer("selections")
    def _serialize_projected_selections(
        self, value: object
    ) -> SerializeAsAny[list[PublicChatSelection]]:
        return cast(SerializeAsAny[list[PublicChatSelection]], value)

    @field_serializer("ui_parts")
    def _serialize_projected_ui_parts(
        self, value: object
    ) -> SerializeAsAny[list[PublicUiPart]]:
        return cast(SerializeAsAny[list[PublicUiPart]], value)

    @field_serializer("citation_context")
    def _serialize_projected_citation_context(
        self, value: object
    ) -> SerializeAsAny[PublicCitationContext]:
        return cast(SerializeAsAny[PublicCitationContext], value)


def project_public_chat_message_metadata(
    *,
    role: ChatMessageRole,
    metadata: object,
) -> PublicChatMessageMetadata | None:
    """Project the current canonical metadata format through a closed allowlist."""

    if not isinstance(metadata, Mapping):
        return None
    public_keys = (
        {"selections"}
        if role == ChatMessageRole.human
        else {"ui_parts", "citation_context"}
        if role == ChatMessageRole.ai
        else set()
    )
    if not public_keys.intersection(metadata):
        return None

    schema_version = metadata.get(CHAT_MESSAGE_METADATA_SCHEMA_VERSION_KEY)
    if schema_version != CURRENT_CHAT_MESSAGE_METADATA_SCHEMA_VERSION:
        raise CurrentChatMessageMetadataInvalidError(
            f"Unsupported chat message metadata schema version {schema_version!r}."
        )
    return _project_current_chat_message_metadata(role=role, metadata=metadata)


def _project_current_chat_message_metadata(
    *,
    role: ChatMessageRole,
    metadata: Mapping[object, object],
) -> PublicChatMessageMetadata | None:
    if role == ChatMessageRole.human:
        selections = [
            _project_selection(selection)
            for selection in _current_list(metadata["selections"], "selections")
        ]
        if not selections:
            raise CurrentChatMessageMetadataInvalidError(
                "Current human selections must not be empty."
            )
        return PublicChatMessageMetadata.model_construct(selections=selections)

    values: dict[str, object] = {}
    if "ui_parts" in metadata:
        raw_parts = _current_list(metadata["ui_parts"], "ui_parts")
        if not raw_parts:
            raise CurrentChatMessageMetadataInvalidError(
                "Current assistant UI parts must not be empty."
            )
        values["ui_parts"] = [_project_ui_part(part) for part in raw_parts]
    if "citation_context" in metadata:
        values["citation_context"] = _project_public_fields(
            PublicCitationContext,
            metadata["citation_context"],
            label="citation context",
        )
    return PublicChatMessageMetadata.model_construct(**cast(dict[str, Any], values))


def _project_selection(value: object) -> dict[str, object]:
    selection = _current_mapping(value, "selection")
    pages = [
        _project_selection_page(page)
        for page in _current_list(
            _required_member(selection, "pages", "selection"),
            "selection.pages",
        )
    ]
    return _project_public_fields(
        PublicChatSelection,
        selection,
        label="selection",
        overrides={"pages": pages},
    )


def _project_selection_page(value: object) -> dict[str, object]:
    page = _current_mapping(value, "selection page")
    rects = [
        _project_public_fields(
            PublicChatSelectionRect,
            rect,
            label="selection rectangle",
        )
        for rect in _current_list(
            _required_member(page, "rects", "selection page"),
            "selection page rects",
        )
    ]
    if not rects:
        raise CurrentChatMessageMetadataInvalidError(
            "Current selection pages must contain rectangles."
        )
    return _project_public_fields(
        PublicChatSelectionPage,
        page,
        label="selection page",
        overrides={"rects": rects},
    )


def _project_ui_part(value: object) -> dict[str, object]:
    part = _current_mapping(value, "assistant UI part")
    part_type = part.get("type")
    if part_type == "step-start":
        return _project_public_fields(
            PublicStepStartPart,
            part,
            label="step-start part",
        )
    if isinstance(part_type, str) and part_type in {
        "tool-list_project_documents",
        "tool-retrieve_project_context",
        "tool-read_file",
        "tool-statement_search",
    }:
        return _project_tool_part(part, part_type)
    if part_type == "data-statement-search-source":
        return _project_statement_search_source_part(part)
    if part_type == "data-rag-sources":
        return _project_rag_sources_part(part)
    raise CurrentChatMessageMetadataInvalidError(
        f"Unsupported current assistant UI part type {part_type!r}."
    )


def _project_tool_part(
    part: Mapping[object, object],
    part_type: str,
) -> dict[str, object]:
    state = part.get("state")
    if state not in {"input-available", "output-available", "output-error"}:
        raise CurrentChatMessageMetadataInvalidError(
            f"Unsupported current tool part state {state!r}."
        )

    raw_input = _required_member(part, "input", f"{part_type} part")
    output: object = None
    if part_type == "tool-list_project_documents":
        tool_input = _project_public_fields(
            PublicNoToolInput,
            raw_input,
            label="list-project-documents input",
        )
        if state == "output-available":
            output = [
                _project_public_fields(
                    PublicProjectDocumentSummary,
                    item,
                    label="project document summary",
                )
                for item in _current_list(
                    _required_member(part, "output", f"{part_type} part"),
                    "project document output",
                )
            ]
        if state == "input-available":
            model_type = PublicListProjectDocumentsInputPart
        elif state == "output-available":
            model_type = PublicListProjectDocumentsOutputPart
        else:
            model_type = PublicListProjectDocumentsErrorPart
    elif part_type == "tool-retrieve_project_context":
        tool_input = _project_public_fields(
            PublicRetrieveProjectContextInput,
            raw_input,
            label="retrieve-project-context input",
        )
        if state == "output-available":
            output = [
                _project_retrieval_result(item)
                for item in _current_list(
                    _required_member(part, "output", f"{part_type} part"),
                    "retrieval output",
                )
            ]
        if state == "input-available":
            model_type = PublicRetrieveProjectContextInputPart
        elif state == "output-available":
            model_type = PublicRetrieveProjectContextOutputPart
        else:
            model_type = PublicRetrieveProjectContextErrorPart
    elif part_type == "tool-read_file":
        tool_input = _project_public_fields(
            PublicReadFileInput,
            raw_input,
            label="read-file input",
        )
        if state == "output-available":
            output = _project_public_fields(
                PublicDocumentMarkdownRead,
                _required_member(part, "output", f"{part_type} part"),
                label="document markdown read",
            )
        if state == "input-available":
            model_type = PublicReadFileInputPart
        elif state == "output-available":
            model_type = PublicReadFileOutputPart
        else:
            model_type = PublicReadFileErrorPart
    else:
        tool_input = _project_public_fields(
            PublicStatementSearchInput,
            raw_input,
            label="statement-search input",
        )
        if state == "output-available":
            raw_output = _required_member(part, "output", f"{part_type} part")
            output = (
                None if raw_output is None else _project_statement_result(raw_output)
            )
        if state == "input-available":
            model_type = PublicStatementSearchInputPart
        elif state == "output-available":
            model_type = PublicStatementSearchOutputPart
        else:
            model_type = PublicStatementSearchErrorPart

    overrides: dict[str, object] = {"input": tool_input}
    if state == "output-available":
        overrides["output"] = output
    return _project_public_fields(
        model_type,
        part,
        label=f"{part_type} part",
        overrides=overrides,
    )


def _project_retrieval_result(value: object) -> dict[str, object]:
    result = _current_mapping(value, "retrieval result")
    return _project_public_fields(
        PublicRetrievalResult,
        result,
        label="retrieval result",
        overrides={
            "markdown_location": _project_public_fields(
                PublicStatementMarkdownLocation,
                _required_member(result, "markdown_location", "retrieval result"),
                label="statement markdown location",
            ),
            "statements": [
                _project_retrieval_statement(item)
                for item in _current_list(
                    _required_member(result, "statements", "retrieval result"),
                    "retrieval statements",
                )
            ],
        },
    )


def _project_retrieval_statement(value: object) -> dict[str, object]:
    statement = _current_mapping(value, "retrieval statement")
    return _project_public_fields(
        PublicRetrievalStatementResult,
        statement,
        label="retrieval statement",
        overrides={
            "markdown_location": _project_public_fields(
                PublicRetrievalStatementMarkdownLocation,
                _required_member(
                    statement,
                    "markdown_location",
                    "retrieval statement",
                ),
                label="retrieval statement markdown location",
            ),
            "proof_markdown_location": _project_public_fields(
                PublicRetrievalStatementMarkdownLocation,
                _required_member(
                    statement,
                    "proof_markdown_location",
                    "retrieval statement",
                ),
                label="retrieval statement proof markdown location",
            ),
        },
    )


def _project_statement_result(value: object) -> dict[str, object]:
    result = _current_mapping(value, "statement-search result")
    return _project_public_fields(
        PublicStatementSearchResult,
        result,
        label="statement-search result",
        overrides={
            "markdown_location": _project_public_fields(
                PublicStatementMarkdownLocation,
                _required_member(
                    result,
                    "markdown_location",
                    "statement-search result",
                ),
                label="statement markdown location",
            ),
            "proof_markdown_location": _project_public_fields(
                PublicStatementMarkdownLocation,
                _required_member(
                    result,
                    "proof_markdown_location",
                    "statement-search result",
                ),
                label="statement proof markdown location",
            ),
        },
    )


def _project_statement_search_source_part(
    part: Mapping[object, object],
) -> dict[str, object]:
    data = _current_mapping(part.get("data"), "statement-search source data")
    targets = [
        _project_public_fields(
            PublicStatementSearchSourceTarget,
            target,
            label="statement-search source target",
            overrides=_project_source_geometry(target),
        )
        for target in _current_list(
            _required_member(data, "targets", "statement-search source data"),
            "statement-search targets",
        )
    ]
    public_data = _project_public_fields(
        PublicStatementSearchSourceData,
        data,
        label="statement-search source data",
        overrides={"targets": targets},
    )
    return _project_public_fields(
        PublicStatementSearchSourcePart,
        part,
        label="statement-search source part",
        overrides={"data": public_data},
    )


def _project_rag_sources_part(
    part: Mapping[object, object],
) -> dict[str, object]:
    data = _current_mapping(part.get("data"), "RAG sources data")
    sources: list[dict[str, object]] = []
    for source_value in _current_list(
        _required_member(data, "sources", "RAG sources data"),
        "RAG sources",
    ):
        source = _current_mapping(source_value, "RAG source")
        sources.append(
            _project_public_fields(
                PublicRagCitationSource,
                source,
                label="RAG source",
                overrides=_project_source_geometry(source),
            )
        )
    public_data = _project_public_fields(
        PublicRagSourcesData,
        data,
        label="RAG sources data",
        overrides={"sources": sources},
    )
    return _project_public_fields(
        PublicRagSourcesPart,
        part,
        label="RAG sources part",
        overrides={"data": public_data},
    )


def _project_source_geometry(value: object) -> dict[str, object]:
    source = _current_mapping(value, "source geometry")
    return {
        "line_regions": [
            _project_region(region, line_region=True)
            for region in _current_list(
                _required_member(source, "line_regions", "source geometry"),
                "line regions",
            )
        ],
        "pdf_regions": [
            _project_region(region, line_region=False)
            for region in _current_list(
                _required_member(source, "pdf_regions", "source geometry"),
                "PDF regions",
            )
        ],
    }


def _project_region(value: object, *, line_region: bool) -> dict[str, object]:
    region = _current_mapping(value, "source region")
    public_names = ["page_index", "bbox_2d"]
    if line_region:
        public_names.extend(("global_line_index", "block_index", "line_index"))
    for name in ("page_index", "bbox_2d"):
        _required_member(region, name, "source region")
    return {name: region[name] for name in public_names if name in region}


_PublicModelT = TypeVar("_PublicModelT", bound=BaseModel)


def _project_public_fields(
    model_type: type[_PublicModelT],
    value: object,
    *,
    label: str,
    overrides: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Select one DTO's declared fields without recursively validating values."""

    mapping = _current_mapping(value, label)
    projected: dict[str, object] = {}
    replacements = overrides or {}
    for field_name, field in model_type.model_fields.items():
        public_name = field.serialization_alias or field.alias or field_name
        if field_name in replacements:
            projected[public_name] = replacements[field_name]
        elif public_name in mapping:
            projected[public_name] = mapping[public_name]
        elif field_name in mapping:
            projected[public_name] = mapping[field_name]
        elif field.is_required():
            raise CurrentChatMessageMetadataInvalidError(
                f"Current {label} is missing field {public_name!r}."
            )
        else:
            default = field.get_default(call_default_factory=True)
            if default is not MISSING:
                projected[public_name] = default
    return projected


def _required_member(
    value: Mapping[object, object],
    name: str,
    label: str,
) -> object:
    if name not in value:
        raise CurrentChatMessageMetadataInvalidError(
            f"Current {label} is missing field {name!r}."
        )
    return value[name]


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


__all__ = [
    "PublicChatMessageMetadata",
    "PublicChatSelection",
    "PublicCitationContext",
    "PublicUiPart",
    "project_public_chat_message_metadata",
]
