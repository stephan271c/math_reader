"""Closed public metadata contracts for persisted chat-history responses."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Annotated, Any, Literal, cast
from uuid import UUID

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

from app.chat.assistant_payloads import AssistantStatementMentionOccurrence
from app.chat.context import assistant_metadata as assistant
from app.chat.context.message_metadata_types import (
    CHAT_MESSAGE_METADATA_SCHEMA_VERSION_KEY,
    CURRENT_CHAT_MESSAGE_METADATA_SCHEMA_VERSION,
)
from app.chat.context.selection_types import (
    ChatSelection,
    ChatSelectionDecodeError,
    chat_selections_from_storage_v1,
)
from app.chat.enums import ChatMessageRole
from app.documents.regions import (
    AppLineRegionPayload,
    AppPdfRegionPayload,
)
from app.statement_index.normalization import StatementTypeMatchMethod
from app.statement_index.resolution import (
    StatementLabelNormalizationTier,
    StatementNameMatchedLabelKind,
    StatementNameResolutionMethod,
    StatementNameTieBreaker,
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


class PublicStatementMarkdownLocation(_PublicMetadataModel):
    start_line: NonNegativeInt | None
    end_line: NonNegativeInt | None
    start_offset: NonNegativeInt | None
    end_offset: NonNegativeInt | None


class PublicRetrievalStatementResult(_PublicMetadataModel):
    name: StrictStr
    references: list[StrictStr]
    used_by: list[StrictStr]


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


class PublicStatementSearchSourceIdentifier(_PublicMetadataModel):
    kind: Literal["author_label", "system_number", "declared_alias"]
    normalized_type: StrictStr | None | MISSING = MISSING
    normalized_label: StrictStr
    display_value: StrictStr


class PublicStatementSearchSourceTarget(_PublicMetadataModel):
    kind: Literal["statement", "proof"]
    label: NonBlankStr
    page_indices: list[NonNegativeInt]
    line_regions: list[AppLineRegionPayload]
    pdf_regions: list[AppPdfRegionPayload]


class PublicStatementSearchSourceData(_PublicMetadataModel):
    tool_call_id: NonBlankStr = Field(alias="toolCallId")
    document_id: NonBlankStr
    document_title: StrictStr
    statement_index: NonNegativeInt
    name: StrictStr
    statement_type: StrictStr | None | MISSING = MISSING
    author_label: StrictStr | None | MISSING = MISSING
    system_number: StrictStr | None | MISSING = MISSING
    identifiers: list[PublicStatementSearchSourceIdentifier] | MISSING = MISSING
    aliases: list[StrictStr] | MISSING = MISSING
    targets: list[PublicStatementSearchSourceTarget]


class PublicRagCitationSource(_PublicMetadataModel):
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
    document_title: StrictStr = Field(alias="documentTitle")
    title: StrictStr
    line_regions: list[AppLineRegionPayload]
    pdf_regions: list[AppPdfRegionPayload]
    snippet: StrictStr | None | MISSING = MISSING


class PublicRagSourcesData(_PublicMetadataModel):
    tool_call_id: NonBlankStr = Field(alias="toolCallId")
    sources: list[PublicRagCitationSource]


class PublicStatementMentionResolution(_PublicMetadataModel):
    method: StatementNameResolutionMethod
    matched_label_kind: StatementNameMatchedLabelKind
    label_normalization_tier: StatementLabelNormalizationTier
    canonical_type: StrictStr | None
    matched_alias: StrictStr | None
    type_edit_distance: NonNegativeInt | None
    type_match_method: StatementTypeMatchMethod | None
    candidate_count: PositiveInt
    tied_candidate_count: PositiveInt
    ambiguous: StrictBool
    tie_breaker: StatementNameTieBreaker
    alternatives: list[NonNegativeInt]


class PublicStatementMentionOccurrence(_PublicMetadataModel):
    text_part_index: NonNegativeInt
    start_utf16: NonNegativeInt
    end_utf16: PositiveInt
    overlap_group: StrictStr | None
    statement_index: NonNegativeInt
    statement_name: NonBlankStr
    resolution: PublicStatementMentionResolution


class PublicStatementMentionAnnotationsData(_PublicMetadataModel):
    occurrences: list[PublicStatementMentionOccurrence]


class PublicStatementSearchSourcePart(_PublicMetadataModel):
    type: Literal["data-statement-search-source"]
    id: NonBlankStr | MISSING = MISSING
    data: PublicStatementSearchSourceData


class PublicRagSourcesPart(_PublicMetadataModel):
    type: Literal["data-rag-sources"]
    id: NonBlankStr | MISSING = MISSING
    data: PublicRagSourcesData


class PublicStatementMentionAnnotationsPart(_PublicMetadataModel):
    type: Literal["data-statement-mention-annotations"]
    data: PublicStatementMentionAnnotationsData


PublicUiPart = Annotated[
    PublicStepStartPart
    | PublicTextPart
    | PublicReasoningPart
    | PublicListProjectDocumentsPart
    | PublicRetrieveProjectContextPart
    | PublicReadFilePart
    | PublicStatementSearchPart
    | PublicStatementSearchSourcePart
    | PublicRagSourcesPart
    | PublicStatementMentionAnnotationsPart,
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
    message_id: UUID,
    role: ChatMessageRole,
    metadata: object,
) -> PublicChatMessageMetadata | None:
    """Hydrate one canonical row and project its closed public allowlist."""

    if metadata is None:
        return None
    if not isinstance(metadata, Mapping):
        raise CurrentChatMessageMetadataInvalidError(
            "Current chat message metadata must be an object or null."
        )
    if role == ChatMessageRole.human:
        if "selections" not in metadata:
            return None
        schema_version = metadata.get(CHAT_MESSAGE_METADATA_SCHEMA_VERSION_KEY)
        if (
            type(schema_version) is not int
            or schema_version != CURRENT_CHAT_MESSAGE_METADATA_SCHEMA_VERSION
        ):
            raise CurrentChatMessageMetadataInvalidError(
                f"Unsupported chat message metadata schema version {schema_version!r}."
            )
        try:
            selections = chat_selections_from_storage_v1(
                metadata["selections"],
                require_non_empty=True,
            )
        except ChatSelectionDecodeError as exc:
            raise CurrentChatMessageMetadataInvalidError(
                "Current human selections are mechanically undecodable."
            ) from exc
        return PublicChatMessageMetadata.model_construct(
            selections=[_project_selection(selection) for selection in selections]
        )
    if role != ChatMessageRole.ai:
        return None
    try:
        canonical = assistant.assistant_metadata_from_storage(
            metadata,
            message_id=message_id,
        )
    except assistant.AssistantMetadataDecodeError as exc:
        raise CurrentChatMessageMetadataInvalidError(str(exc)) from exc
    return project_public_assistant_metadata(canonical)


def project_public_assistant_metadata(
    metadata: assistant.AssistantMessageMetadata,
    *,
    ui_parts_override: Sequence[assistant.AssistantUiPartV2] | None = None,
) -> PublicChatMessageMetadata | None:
    """Project trusted typed assistant metadata without reparsing its structure."""

    values: dict[str, object] = {}
    ui_parts = metadata.ui_parts if ui_parts_override is None else ui_parts_override
    if ui_parts:
        values["ui_parts"] = [_project_ui_part(part) for part in ui_parts]
    if metadata.citation_context is not None:
        values["citation_context"] = PublicCitationContext.model_construct(
            current_pdf_document_id=(metadata.citation_context.current_pdf_document_id)
        )
    if not values:
        return None
    return PublicChatMessageMetadata.model_construct(**cast(dict[str, Any], values))


def _project_selection(selection: ChatSelection) -> PublicChatSelection:
    values: dict[str, object] = {
        "document_id": str(selection.document_id),
        "pages": [
            PublicChatSelectionPage.model_construct(
                page_index=page.page_index,
                rects=[
                    PublicChatSelectionRect.model_construct(
                        x0=rect.x0,
                        y0=rect.y0,
                        x1=rect.x1,
                        y1=rect.y1,
                    )
                    for rect in page.rects
                ],
            )
            for page in selection.pages
        ],
        "text": selection.text,
    }
    if selection.document_title is not None:
        values["document_title"] = selection.document_title
    return PublicChatSelection.model_construct(**cast(dict[str, Any], values))


def _project_ui_part(part: assistant.AssistantUiPartV2) -> object:
    if isinstance(part, assistant.AssistantStepStartPart):
        return PublicStepStartPart.model_construct(type=part.type)
    if isinstance(part, assistant.AssistantTextPart):
        return PublicTextPart.model_construct(
            type=part.type, text=part.text, state=part.state
        )
    if isinstance(part, assistant.AssistantReasoningPart):
        return PublicReasoningPart.model_construct(
            type=part.type, text=part.text, state=part.state
        )
    if isinstance(part, assistant.AssistantListProjectDocumentsInputPart):
        return PublicListProjectDocumentsInputPart.model_construct(
            **_tool_common(part), input=PublicNoToolInput.model_construct()
        )
    if isinstance(part, assistant.AssistantListProjectDocumentsOutputPart):
        return PublicListProjectDocumentsOutputPart.model_construct(
            **_tool_common(part),
            input=PublicNoToolInput.model_construct(),
            output=[
                PublicProjectDocumentSummary.model_construct(
                    id=item.id, title=item.title, status=item.status
                )
                for item in part.output
            ],
        )
    if isinstance(part, assistant.AssistantListProjectDocumentsErrorPart):
        return PublicListProjectDocumentsErrorPart.model_construct(
            **_tool_common(part),
            input=PublicNoToolInput.model_construct(),
            errorText=part.error_text,
        )
    if isinstance(part, assistant.AssistantRetrieveProjectContextInputPart):
        return PublicRetrieveProjectContextInputPart.model_construct(
            **_tool_common(part), input=_project_retrieve_input(part.input)
        )
    if isinstance(part, assistant.AssistantRetrieveProjectContextOutputPart):
        return PublicRetrieveProjectContextOutputPart.model_construct(
            **_tool_common(part),
            input=_project_retrieve_input(part.input),
            output=[_project_retrieval_result(item) for item in part.output],
        )
    if isinstance(part, assistant.AssistantRetrieveProjectContextErrorPart):
        return PublicRetrieveProjectContextErrorPart.model_construct(
            **_tool_common(part),
            input=_project_retrieve_input(part.input),
            errorText=part.error_text,
        )
    if isinstance(part, assistant.AssistantReadFileInputPart):
        return PublicReadFileInputPart.model_construct(
            **_tool_common(part), input=_project_read_input(part.input)
        )
    if isinstance(part, assistant.AssistantReadFileOutputPart):
        return PublicReadFileOutputPart.model_construct(
            **_tool_common(part),
            input=_project_read_input(part.input),
            output=_project_read_output(part.output),
        )
    if isinstance(part, assistant.AssistantReadFileErrorPart):
        return PublicReadFileErrorPart.model_construct(
            **_tool_common(part),
            input=_project_read_input(part.input),
            errorText=part.error_text,
        )
    if isinstance(part, assistant.AssistantStatementSearchInputPart):
        return PublicStatementSearchInputPart.model_construct(
            **_tool_common(part), input=_project_statement_input(part.input)
        )
    if isinstance(part, assistant.AssistantStatementSearchOutputPart):
        return PublicStatementSearchOutputPart.model_construct(
            **_tool_common(part),
            input=_project_statement_input(part.input),
            output=(
                None if part.output is None else _project_statement_result(part.output)
            ),
        )
    if isinstance(part, assistant.AssistantStatementSearchErrorPart):
        return PublicStatementSearchErrorPart.model_construct(
            **_tool_common(part),
            input=_project_statement_input(part.input),
            errorText=part.error_text,
        )
    if isinstance(part, assistant.AssistantStatementSearchSourcePart):
        values: dict[str, Any] = {
            "type": part.type,
            "data": _project_statement_source_data(part.data),
        }
        if part.id is not None:
            values["id"] = part.id
        return PublicStatementSearchSourcePart.model_construct(**values)
    if isinstance(part, assistant.AssistantStatementMentionAnnotationsPart):
        return PublicStatementMentionAnnotationsPart.model_construct(
            type=part.type,
            data=PublicStatementMentionAnnotationsData.model_construct(
                occurrences=[
                    _project_statement_mention_occurrence(occurrence)
                    for occurrence in part.data.occurrences
                ]
            ),
        )
    values = {
        "type": part.type,
        "data": _project_rag_data(part.data),
    }
    if part.id is not None:
        values["id"] = part.id
    return PublicRagSourcesPart.model_construct(**values)


def _project_statement_mention_occurrence(
    occurrence: AssistantStatementMentionOccurrence,
) -> PublicStatementMentionOccurrence:
    resolution = occurrence.resolution
    return PublicStatementMentionOccurrence.model_construct(
        text_part_index=occurrence.text_part_index,
        start_utf16=occurrence.start_utf16,
        end_utf16=occurrence.end_utf16,
        overlap_group=occurrence.overlap_group,
        statement_index=occurrence.statement_index,
        statement_name=occurrence.statement_name,
        resolution=PublicStatementMentionResolution.model_construct(
            method=resolution.method,
            matched_label_kind=resolution.matched_label_kind,
            label_normalization_tier=resolution.label_normalization_tier,
            canonical_type=resolution.canonical_type,
            matched_alias=resolution.matched_alias,
            type_edit_distance=resolution.type_edit_distance,
            type_match_method=resolution.type_match_method,
            candidate_count=resolution.candidate_count,
            tied_candidate_count=resolution.tied_candidate_count,
            ambiguous=resolution.ambiguous,
            tie_breaker=resolution.tie_breaker,
            alternatives=list(resolution.alternatives),
        ),
    )


def _tool_common(part: assistant.AssistantToolPart) -> dict[str, Any]:
    return {
        "type": part.type,
        "toolCallId": part.tool_call_id,
        "state": part.state,
        "title": part.title,
    }


def _project_retrieve_input(
    value: assistant.AssistantRetrieveProjectContextInput,
) -> PublicRetrieveProjectContextInput:
    fields = value.model_fields_set
    values: dict[str, Any] = {"query": value.query}
    for name in ("scope", "document_id", "limit"):
        if name in fields:
            values[name] = getattr(value, name)
    return PublicRetrieveProjectContextInput.model_construct(**values)


def _project_read_input(
    value: assistant.AssistantReadFileInput,
) -> PublicReadFileInput:
    values = {
        name: getattr(value, name)
        for name in ("document_id", "offset", "limit")
        if name in value.model_fields_set
    }
    return PublicReadFileInput.model_construct(**cast(dict[str, Any], values))


def _project_statement_input(
    value: assistant.AssistantStatementSearchInput,
) -> PublicStatementSearchInput:
    values: dict[str, Any] = {"query": value.query}
    if "document_id" in value.model_fields_set:
        values["document_id"] = value.document_id
    return PublicStatementSearchInput.model_construct(**values)


def _project_location(
    value: assistant.AssistantMarkdownLocation,
) -> PublicStatementMarkdownLocation:
    return PublicStatementMarkdownLocation.model_construct(
        start_line=value.start_line,
        end_line=value.end_line,
        start_offset=value.start_offset,
        end_offset=value.end_offset,
    )


def _project_retrieval_statement(
    value: (
        assistant.AssistantRetrievalStatementContext
        | assistant.AssistantHistoricalRetrievalStatementContext
    ),
) -> PublicRetrievalStatementResult:
    if isinstance(value, assistant.AssistantHistoricalRetrievalStatementContext):
        references = value.reference_names
        used_by = value.used_by_names
    else:
        references = value.references
        used_by = value.used_by
    return PublicRetrievalStatementResult.model_construct(
        name=value.name,
        references=list(references),
        used_by=list(used_by),
    )


def _project_retrieval_result(
    value: assistant.AssistantRetrievalResult,
) -> PublicRetrievalResult:
    return PublicRetrievalResult.model_construct(
        document_id=value.document_id,
        document_title=value.document_title,
        document_ref=value.document_ref,
        chunk_id=value.chunk_id,
        source_ref=value.source_ref,
        citation_id=value.citation_id,
        score=value.score,
        text=value.text,
        markdown_location=_project_location(value.markdown_location),
        statements=[_project_retrieval_statement(item) for item in value.statements],
    )


def _project_read_output(
    value: assistant.AssistantDocumentMarkdownRead,
) -> PublicDocumentMarkdownRead:
    return PublicDocumentMarkdownRead.model_construct(
        document_id=value.document_id,
        title=value.title,
        content_type=value.content_type,
        line_numbering=value.line_numbering,
        offset=value.offset,
        limit=value.limit,
        total_lines=value.total_lines,
        start_line=value.start_line,
        end_line=value.end_line,
        has_more=value.has_more,
        next_offset=value.next_offset,
        truncated_by=value.truncated_by,
        text=value.text,
    )


def _project_statement_result(
    value: assistant.AssistantStatementSearchResult,
) -> PublicStatementSearchResult:
    return PublicStatementSearchResult.model_construct(
        document_id=value.document_id,
        document_title=value.document_title,
        name=value.name,
        statement=value.statement,
        proof=value.proof,
        markdown_location=_project_location(value.markdown_location),
        proof_markdown_location=_project_location(value.proof_markdown_location),
        equations=list(value.equations),
        references=list(value.references),
        used_by=list(value.used_by),
    )


def _project_line_region(value: assistant.AssistantLineRegion) -> dict[str, object]:
    result: dict[str, object] = {
        "page_index": value.page_index,
        "bbox_2d": None if value.bbox_2d is None else list(value.bbox_2d),
    }
    for name in ("global_line_index", "block_index", "line_index"):
        if name in value.model_fields_set:
            result[name] = getattr(value, name)
    return result


def _project_pdf_region(value: assistant.AssistantPdfRegion) -> dict[str, object]:
    return {"page_index": value.page_index, "bbox_2d": list(value.bbox_2d)}


def _project_identifier(
    value: assistant.AssistantStatementSearchSourceIdentifier,
) -> PublicStatementSearchSourceIdentifier:
    values: dict[str, Any] = {
        "kind": value.kind,
        "normalized_label": value.normalized_label,
        "display_value": value.display_value,
    }
    if "normalized_type" in value.model_fields_set:
        values["normalized_type"] = value.normalized_type
    return PublicStatementSearchSourceIdentifier.model_construct(**values)


def _project_statement_source_data(
    value: assistant.AssistantStatementSearchSourceData,
) -> PublicStatementSearchSourceData:
    values: dict[str, Any] = {
        "tool_call_id": value.tool_call_id,
        "document_id": value.document_id,
        "document_title": value.document_title,
        "statement_index": value.statement_index,
        "name": value.name,
        "targets": [
            PublicStatementSearchSourceTarget.model_construct(
                kind=target.kind,
                label=target.label,
                page_indices=list(target.page_indices),
                line_regions=[
                    _project_line_region(item) for item in target.line_regions
                ],
                pdf_regions=[_project_pdf_region(item) for item in target.pdf_regions],
            )
            for target in value.targets
        ],
    }
    for name in ("statement_type", "author_label", "system_number"):
        if name in value.model_fields_set:
            values[name] = getattr(value, name)
    if "identifiers" in value.model_fields_set:
        values["identifiers"] = [
            _project_identifier(item) for item in value.identifiers
        ]
    if "aliases" in value.model_fields_set:
        values["aliases"] = list(value.aliases)
    return PublicStatementSearchSourceData.model_construct(**values)


def _project_rag_source(
    value: assistant.AssistantRagCitationSource,
) -> PublicRagCitationSource:
    values: dict[str, Any] = {
        "source_id": value.source_id,
        "source_ref": value.source_ref,
        "document_id": value.document_id,
        "document_ref": value.document_ref,
        "document_title": value.document_title,
        "chunk_id": value.chunk_id,
        "citation_id": value.citation_id,
        "title": value.title,
        "page_indices": list(value.page_indices),
        "markdown_start_line": value.markdown_start_line,
        "markdown_end_line": value.markdown_end_line,
        "line_regions": [_project_line_region(item) for item in value.line_regions],
        "pdf_regions": [_project_pdf_region(item) for item in value.pdf_regions],
    }
    if "snippet" in value.model_fields_set:
        values["snippet"] = value.snippet
    return PublicRagCitationSource.model_construct(**values)


def _project_rag_data(
    value: assistant.AssistantRagSourcesData,
) -> PublicRagSourcesData:
    return PublicRagSourcesData.model_construct(
        tool_call_id=value.tool_call_id,
        sources=[_project_rag_source(source) for source in value.sources],
    )


__all__ = [
    "PublicChatMessageMetadata",
    "PublicChatSelection",
    "PublicCitationContext",
    "PublicStatementMentionAnnotationsData",
    "PublicStatementMentionAnnotationsPart",
    "PublicStatementMentionOccurrence",
    "PublicStatementMentionResolution",
    "PublicUiPart",
    "project_public_assistant_metadata",
    "project_public_chat_message_metadata",
]
