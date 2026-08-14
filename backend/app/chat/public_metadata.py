"""Closed public metadata contracts for persisted chat-history responses."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Annotated, Any, Literal, cast
from uuid import UUID

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SerializeAsAny,
    StrictInt,
    StrictStr,
    field_serializer,
    field_validator,
    model_validator,
)
from pydantic.experimental.missing_sentinel import MISSING

from app.chat.assistant_payloads import (
    AssistantStatementMentionOccurrence,
    REFERENCE_ARTIFACT_MAX_ENTRIES,
    REFERENCE_SEARCH_MAX_SOURCES,
    RAG_SOURCE_PREVIEW_MAX_CHARS,
    TOOL_ERROR_TEXT_MAX_CHARS,
    TOOL_DOCUMENT_DISPLAY_MAX_COUNT,
    TOOL_DOCUMENT_TITLE_MAX_CHARS,
    TOOL_INPUT_SUMMARY_MAX_CHARS,
    TOOL_RESULT_PREVIEW_MAX_CHARS,
)
from app.chat.context.model_document_status import ModelDocumentStatus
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
from app.llm_registry.schemas import LlmRouteRefSchema
from app.llm_registry.provenance import ModelExecutionRef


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


class PublicToolInputSummary(_PublicMetadataModel):
    summary: StrictStr = Field(
        min_length=1,
        max_length=TOOL_INPUT_SUMMARY_MAX_CHARS,
    )


class _PublicToolPart(_PublicMetadataModel):
    toolCallId: StrictStr = Field(min_length=1)
    title: StrictStr = Field(max_length=TOOL_DOCUMENT_TITLE_MAX_CHARS)


class PublicListProjectDocumentsInputPart(_PublicToolPart):
    type: Literal["tool-list_project_documents"]
    state: Literal["input-available"]
    input: PublicToolInputSummary


class PublicListProjectDocumentsOutputPart(_PublicToolPart):
    type: Literal["tool-list_project_documents"]
    state: Literal["output-available"]
    input: PublicToolInputSummary


class PublicListProjectDocumentsErrorPart(_PublicToolPart):
    type: Literal["tool-list_project_documents"]
    state: Literal["output-error"]
    errorText: StrictStr = Field(
        min_length=1,
        max_length=TOOL_ERROR_TEXT_MAX_CHARS,
    )
    input: PublicToolInputSummary


type PublicListProjectDocumentsPart = Annotated[
    PublicListProjectDocumentsInputPart
    | PublicListProjectDocumentsOutputPart
    | PublicListProjectDocumentsErrorPart,
    Field(discriminator="state"),
]


class PublicRetrieveProjectContextInputPart(_PublicToolPart):
    type: Literal["tool-retrieve_project_context"]
    state: Literal["input-available"]
    input: PublicToolInputSummary


class PublicRetrieveProjectContextOutputPart(_PublicToolPart):
    type: Literal["tool-retrieve_project_context"]
    state: Literal["output-available"]
    input: PublicToolInputSummary


class PublicRetrieveProjectContextErrorPart(_PublicToolPart):
    type: Literal["tool-retrieve_project_context"]
    state: Literal["output-error"]
    errorText: StrictStr = Field(
        min_length=1,
        max_length=TOOL_ERROR_TEXT_MAX_CHARS,
    )
    input: PublicToolInputSummary


type PublicRetrieveProjectContextPart = Annotated[
    PublicRetrieveProjectContextInputPart
    | PublicRetrieveProjectContextOutputPart
    | PublicRetrieveProjectContextErrorPart,
    Field(discriminator="state"),
]


class PublicReadFileInputPart(_PublicToolPart):
    type: Literal["tool-read_file"]
    state: Literal["input-available"]
    input: PublicToolInputSummary


class PublicReadFileOutputPart(_PublicToolPart):
    type: Literal["tool-read_file"]
    state: Literal["output-available"]
    input: PublicToolInputSummary


class PublicReadFileErrorPart(_PublicToolPart):
    type: Literal["tool-read_file"]
    state: Literal["output-error"]
    errorText: StrictStr = Field(
        min_length=1,
        max_length=TOOL_ERROR_TEXT_MAX_CHARS,
    )
    input: PublicToolInputSummary


type PublicReadFilePart = Annotated[
    PublicReadFileInputPart | PublicReadFileOutputPart | PublicReadFileErrorPart,
    Field(discriminator="state"),
]


class PublicStatementSearchInputPart(_PublicToolPart):
    type: Literal["tool-statement_search"]
    state: Literal["input-available"]
    input: PublicToolInputSummary


class PublicStatementSearchOutputPart(_PublicToolPart):
    type: Literal["tool-statement_search"]
    state: Literal["output-available"]
    input: PublicToolInputSummary


class PublicStatementSearchErrorPart(_PublicToolPart):
    type: Literal["tool-statement_search"]
    state: Literal["output-error"]
    errorText: StrictStr = Field(
        min_length=1,
        max_length=TOOL_ERROR_TEXT_MAX_CHARS,
    )
    input: PublicToolInputSummary


type PublicStatementSearchPart = Annotated[
    PublicStatementSearchInputPart
    | PublicStatementSearchOutputPart
    | PublicStatementSearchErrorPart,
    Field(discriminator="state"),
]


class PublicReferenceSearchInputPart(_PublicToolPart):
    type: Literal["tool-reference_search"]
    state: Literal["input-available"]
    input: PublicToolInputSummary


class PublicReferenceSearchOutputPart(_PublicToolPart):
    type: Literal["tool-reference_search"]
    state: Literal["output-available"]
    input: PublicToolInputSummary


class PublicReferenceSearchErrorPart(_PublicToolPart):
    type: Literal["tool-reference_search"]
    state: Literal["output-error"]
    errorText: StrictStr = Field(min_length=1, max_length=TOOL_ERROR_TEXT_MAX_CHARS)
    input: PublicToolInputSummary


type PublicReferenceSearchPart = Annotated[
    PublicReferenceSearchInputPart
    | PublicReferenceSearchOutputPart
    | PublicReferenceSearchErrorPart,
    Field(discriminator="state"),
]


class PublicReferenceFetchInputPart(_PublicToolPart):
    type: Literal["tool-reference_fetch"]
    state: Literal["input-available"]
    input: PublicToolInputSummary


class PublicReferenceFetchOutputPart(_PublicToolPart):
    type: Literal["tool-reference_fetch"]
    state: Literal["output-available"]
    input: PublicToolInputSummary


class PublicReferenceFetchErrorPart(_PublicToolPart):
    type: Literal["tool-reference_fetch"]
    state: Literal["output-error"]
    errorText: StrictStr = Field(min_length=1, max_length=TOOL_ERROR_TEXT_MAX_CHARS)
    input: PublicToolInputSummary


type PublicReferenceFetchPart = Annotated[
    PublicReferenceFetchInputPart
    | PublicReferenceFetchOutputPart
    | PublicReferenceFetchErrorPart,
    Field(discriminator="state"),
]


class PublicArxivSearchInputPart(_PublicToolPart):
    type: Literal["tool-arxiv_search"]
    state: Literal["input-available"]
    input: PublicToolInputSummary


class PublicArxivSearchOutputPart(_PublicToolPart):
    type: Literal["tool-arxiv_search"]
    state: Literal["output-available"]
    input: PublicToolInputSummary


class PublicArxivSearchErrorPart(_PublicToolPart):
    type: Literal["tool-arxiv_search"]
    state: Literal["output-error"]
    errorText: StrictStr = Field(min_length=1, max_length=TOOL_ERROR_TEXT_MAX_CHARS)
    input: PublicToolInputSummary


type PublicArxivSearchPart = Annotated[
    PublicArxivSearchInputPart
    | PublicArxivSearchOutputPart
    | PublicArxivSearchErrorPart,
    Field(discriminator="state"),
]


class PublicArxivReadInputPart(_PublicToolPart):
    type: Literal["tool-arxiv_read"]
    state: Literal["input-available"]
    input: PublicToolInputSummary


class PublicArxivReadOutputPart(_PublicToolPart):
    type: Literal["tool-arxiv_read"]
    state: Literal["output-available"]
    input: PublicToolInputSummary


class PublicArxivReadErrorPart(_PublicToolPart):
    type: Literal["tool-arxiv_read"]
    state: Literal["output-error"]
    errorText: StrictStr = Field(min_length=1, max_length=TOOL_ERROR_TEXT_MAX_CHARS)
    input: PublicToolInputSummary


type PublicArxivReadPart = Annotated[
    PublicArxivReadInputPart | PublicArxivReadOutputPart | PublicArxivReadErrorPart,
    Field(discriminator="state"),
]


class PublicCitationLineTarget(_PublicMetadataModel):
    kind: Literal["lines"]
    regions: list[AppLineRegionPayload]


class PublicCitationPdfTarget(_PublicMetadataModel):
    kind: Literal["pdf"]
    page_indices: list[NonNegativeInt] = Field(alias="pageIndices")
    regions: list[AppPdfRegionPayload]


PublicCitationPreferredTarget = Annotated[
    PublicCitationLineTarget | PublicCitationPdfTarget,
    Field(discriminator="kind"),
]


class PublicStatementSearchNameResolution(_PublicMetadataModel):
    method: StrictStr
    type_match_method: StrictStr | None
    ambiguous: bool
    candidate_count: NonNegativeInt


class PublicStatementSearchSourceData(_PublicMetadataModel):
    citation_id: NonBlankStr = Field(alias="citationId")
    document_id: NonBlankStr = Field(alias="documentId")
    title: StrictStr = Field(max_length=TOOL_DOCUMENT_TITLE_MAX_CHARS)
    statement_index: NonNegativeInt = Field(alias="statementIndex")
    name: StrictStr = Field(max_length=TOOL_DOCUMENT_TITLE_MAX_CHARS)
    target: PublicCitationPreferredTarget | None
    snippet: StrictStr | None | MISSING = Field(
        default=MISSING,
        max_length=TOOL_RESULT_PREVIEW_MAX_CHARS,
    )
    name_resolution: PublicStatementSearchNameResolution | MISSING = MISSING


class PublicRagCitationSource(_PublicMetadataModel):
    model_config = ConfigDict(json_schema_serialization_defaults_required=True)

    citation_id: NonBlankStr = Field(alias="citationId")
    source_ref: NonBlankStr = Field(alias="sourceRef")
    document_id: NonBlankStr = Field(alias="documentId")
    chunk_id: NonBlankStr = Field(alias="chunkId")
    title: StrictStr = Field(max_length=TOOL_DOCUMENT_TITLE_MAX_CHARS)
    target: PublicCitationPreferredTarget | None
    snippet: StrictStr | None | MISSING = Field(
        default=MISSING,
        max_length=RAG_SOURCE_PREVIEW_MAX_CHARS,
    )


class PublicRagSourcesData(_PublicMetadataModel):
    sources: list[PublicRagCitationSource]


class PublicReadFileDisplayData(_PublicMetadataModel):
    document_title: StrictStr = Field(max_length=TOOL_DOCUMENT_TITLE_MAX_CHARS)
    show_document_label: bool
    requested_offset: PositiveInt
    requested_limit: PositiveInt
    start_line: PositiveInt
    end_line: PositiveInt
    total_lines: PositiveInt
    preview: StrictStr = Field(max_length=TOOL_RESULT_PREVIEW_MAX_CHARS)


class PublicProjectDocumentDisplay(_PublicMetadataModel):
    title: StrictStr = Field(max_length=TOOL_DOCUMENT_TITLE_MAX_CHARS)
    status: ModelDocumentStatus


class PublicProjectDocumentsDisplayData(_PublicMetadataModel):
    document_count: NonNegativeInt
    documents: list[PublicProjectDocumentDisplay] = Field(
        max_length=TOOL_DOCUMENT_DISPLAY_MAX_COUNT
    )
    omitted_count: NonNegativeInt
    truncated: bool


class PublicReferenceArtifactEntry(_PublicMetadataModel):
    source: Literal["nlab", "stacks", "wikipedia", "arxiv"]
    article_id: NonBlankStr
    upstream_source_key: NonBlankStr
    title: StrictStr
    canonical_url: NonBlankStr
    section_label_or_tag: StrictStr | None
    exact_model_visible_text: StrictStr
    result_kind: Literal["search", "fetch"]
    renderer: Literal["official", "ar5iv"] | None = None


class PublicReferenceSourceStatus(_PublicMetadataModel):
    source: Literal["nlab", "stacks", "wikipedia"]
    status: Literal["success", "no_results", "error"]


class PublicReferenceToolDisplayData(_PublicMetadataModel):
    result_kind: Literal["search", "fetch"]
    entries: list[PublicReferenceArtifactEntry] = Field(
        max_length=REFERENCE_ARTIFACT_MAX_ENTRIES
    )
    source_statuses: list[PublicReferenceSourceStatus] = Field(
        max_length=REFERENCE_SEARCH_MAX_SOURCES
    )


class PublicStatementMentionOccurrence(_PublicMetadataModel):
    text_part_index: NonNegativeInt
    start_utf16: NonNegativeInt
    end_utf16: PositiveInt
    overlap_group: StrictStr | None
    statement_index: NonNegativeInt
    statement_name: NonBlankStr


class PublicStatementMentionAnnotationsData(_PublicMetadataModel):
    occurrences: list[PublicStatementMentionOccurrence]


class PublicStatementSearchSourcePart(_PublicMetadataModel):
    type: Literal["data-statement-search-source"]
    id: NonBlankStr
    data: PublicStatementSearchSourceData


class PublicRagSourcesPart(_PublicMetadataModel):
    type: Literal["data-rag-sources"]
    id: NonBlankStr
    data: PublicRagSourcesData


class PublicReadFileResultPart(_PublicMetadataModel):
    type: Literal["data-read-file-result"]
    id: NonBlankStr
    data: PublicReadFileDisplayData


class PublicProjectDocumentsResultPart(_PublicMetadataModel):
    type: Literal["data-project-documents-result"]
    id: NonBlankStr
    data: PublicProjectDocumentsDisplayData


class PublicReferenceToolResultPart(_PublicMetadataModel):
    type: Literal["data-reference-tool-result"]
    id: NonBlankStr
    data: PublicReferenceToolDisplayData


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
    | PublicReferenceSearchPart
    | PublicReferenceFetchPart
    | PublicArxivSearchPart
    | PublicArxivReadPart
    | PublicStatementSearchSourcePart
    | PublicRagSourcesPart
    | PublicReadFileResultPart
    | PublicProjectDocumentsResultPart
    | PublicReferenceToolResultPart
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
    model_route: LlmRouteRefSchema | MISSING = MISSING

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

    @field_serializer("model_route")
    def _serialize_projected_model_route(
        self, value: object
    ) -> SerializeAsAny[LlmRouteRefSchema]:
        return cast(SerializeAsAny[LlmRouteRefSchema], value)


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
) -> PublicChatMessageMetadata | None:
    """Project trusted typed assistant metadata without reparsing its structure."""

    values: dict[str, object] = {}
    if metadata.ui_parts:
        values["ui_parts"] = [_project_ui_part(part) for part in metadata.ui_parts]
    if metadata.citation_context is not None:
        values["citation_context"] = PublicCitationContext.model_construct(
            current_pdf_document_id=(metadata.citation_context.current_pdf_document_id)
        )
    route_summary = metadata.model_route
    if route_summary is not None:
        route = project_public_model_route_ref(route_summary.requested)
        if route is not None:
            values["model_route"] = route
    if not values:
        return None
    return PublicChatMessageMetadata.model_construct(**cast(dict[str, Any], values))


def project_public_model_route_ref(
    route: ModelExecutionRef | None,
) -> LlmRouteRefSchema | None:
    """Project one admitted execution snapshot to its registry-owned identity."""

    if route is None:
        return None
    return LlmRouteRefSchema(
        providerId=route.provider_id,
        modelId=route.model_id,
    )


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


def _project_ui_part(part: assistant.AssistantUiPartV3) -> object:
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
            **_tool_common(part),
            input=PublicToolInputSummary.model_construct(summary=part.input.summary),
        )
    if isinstance(part, assistant.AssistantListProjectDocumentsOutputPart):
        return PublicListProjectDocumentsOutputPart.model_construct(
            **_completed_tool_common(part),
        )
    if isinstance(part, assistant.AssistantListProjectDocumentsErrorPart):
        return PublicListProjectDocumentsErrorPart.model_construct(
            **_completed_tool_common(part),
            errorText=part.error_text,
        )
    if isinstance(part, assistant.AssistantRetrieveProjectContextInputPart):
        return PublicRetrieveProjectContextInputPart.model_construct(
            **_tool_common(part),
            input=PublicToolInputSummary.model_construct(summary=part.input.summary),
        )
    if isinstance(part, assistant.AssistantRetrieveProjectContextOutputPart):
        return PublicRetrieveProjectContextOutputPart.model_construct(
            **_completed_tool_common(part),
        )
    if isinstance(part, assistant.AssistantRetrieveProjectContextErrorPart):
        return PublicRetrieveProjectContextErrorPart.model_construct(
            **_completed_tool_common(part),
            errorText=part.error_text,
        )
    if isinstance(part, assistant.AssistantReadFileInputPart):
        return PublicReadFileInputPart.model_construct(
            **_tool_common(part),
            input=PublicToolInputSummary.model_construct(summary=part.input.summary),
        )
    if isinstance(part, assistant.AssistantReadFileOutputPart):
        return PublicReadFileOutputPart.model_construct(
            **_completed_tool_common(part),
        )
    if isinstance(part, assistant.AssistantReadFileErrorPart):
        return PublicReadFileErrorPart.model_construct(
            **_completed_tool_common(part),
            errorText=part.error_text,
        )
    if isinstance(part, assistant.AssistantStatementSearchInputPart):
        return PublicStatementSearchInputPart.model_construct(
            **_tool_common(part),
            input=PublicToolInputSummary.model_construct(summary=part.input.summary),
        )
    if isinstance(part, assistant.AssistantStatementSearchOutputPart):
        return PublicStatementSearchOutputPart.model_construct(
            **_completed_tool_common(part),
        )
    if isinstance(part, assistant.AssistantStatementSearchErrorPart):
        return PublicStatementSearchErrorPart.model_construct(
            **_completed_tool_common(part),
            errorText=part.error_text,
        )
    if isinstance(part, assistant.AssistantReferenceSearchInputPart):
        return PublicReferenceSearchInputPart.model_construct(
            **_tool_common(part),
            input=PublicToolInputSummary.model_construct(summary=part.input.summary),
        )
    if isinstance(part, assistant.AssistantReferenceSearchOutputPart):
        return PublicReferenceSearchOutputPart.model_construct(
            **_completed_tool_common(part),
        )
    if isinstance(part, assistant.AssistantReferenceSearchErrorPart):
        return PublicReferenceSearchErrorPart.model_construct(
            **_completed_tool_common(part),
            errorText=part.error_text,
        )
    if isinstance(part, assistant.AssistantReferenceFetchInputPart):
        return PublicReferenceFetchInputPart.model_construct(
            **_tool_common(part),
            input=PublicToolInputSummary.model_construct(summary=part.input.summary),
        )
    if isinstance(part, assistant.AssistantReferenceFetchOutputPart):
        return PublicReferenceFetchOutputPart.model_construct(
            **_completed_tool_common(part),
        )
    if isinstance(part, assistant.AssistantReferenceFetchErrorPart):
        return PublicReferenceFetchErrorPart.model_construct(
            **_completed_tool_common(part),
            errorText=part.error_text,
        )
    if isinstance(part, assistant.AssistantArxivSearchInputPart):
        return PublicArxivSearchInputPart.model_construct(
            **_tool_common(part),
            input=PublicToolInputSummary.model_construct(summary=part.input.summary),
        )
    if isinstance(part, assistant.AssistantArxivSearchOutputPart):
        return PublicArxivSearchOutputPart.model_construct(
            **_completed_tool_common(part),
        )
    if isinstance(part, assistant.AssistantArxivSearchErrorPart):
        return PublicArxivSearchErrorPart.model_construct(
            **_completed_tool_common(part),
            errorText=part.error_text,
        )
    if isinstance(part, assistant.AssistantArxivReadInputPart):
        return PublicArxivReadInputPart.model_construct(
            **_tool_common(part),
            input=PublicToolInputSummary.model_construct(summary=part.input.summary),
        )
    if isinstance(part, assistant.AssistantArxivReadOutputPart):
        return PublicArxivReadOutputPart.model_construct(
            **_completed_tool_common(part),
        )
    if isinstance(part, assistant.AssistantArxivReadErrorPart):
        return PublicArxivReadErrorPart.model_construct(
            **_completed_tool_common(part),
            errorText=part.error_text,
        )
    if isinstance(part, assistant.AssistantStatementSearchSourcePart):
        return PublicStatementSearchSourcePart.model_construct(
            type=part.type,
            id=part.id,
            data=_project_statement_source_data(part.data),
        )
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
    if isinstance(part, assistant.AssistantReadFileResultPart):
        return PublicReadFileResultPart.model_construct(
            type=part.type,
            id=part.id,
            data=PublicReadFileDisplayData.model_construct(
                **part.data.model_dump(mode="python")
            ),
        )
    if isinstance(part, assistant.AssistantProjectDocumentsResultPart):
        return PublicProjectDocumentsResultPart.model_construct(
            type=part.type,
            id=part.id,
            data=PublicProjectDocumentsDisplayData.model_construct(
                document_count=part.data.document_count,
                documents=[
                    PublicProjectDocumentDisplay.model_construct(
                        title=document.title,
                        status=document.status,
                    )
                    for document in part.data.documents
                ],
                omitted_count=part.data.omitted_count,
                truncated=part.data.truncated,
            ),
        )
    if isinstance(part, assistant.AssistantReferenceToolResultPart):
        return PublicReferenceToolResultPart.model_construct(
            type=part.type,
            id=part.id,
            data=PublicReferenceToolDisplayData.model_construct(
                result_kind=part.data.result_kind,
                entries=[
                    PublicReferenceArtifactEntry.model_construct(
                        **entry.model_dump(mode="python")
                    )
                    for entry in part.data.entries
                ],
                source_statuses=[
                    PublicReferenceSourceStatus.model_construct(
                        **status.model_dump(mode="python")
                    )
                    for status in part.data.source_statuses
                ],
            ),
        )
    return PublicRagSourcesPart.model_construct(
        type=part.type,
        id=part.id,
        data=_project_rag_data(part.data),
    )


def _project_statement_mention_occurrence(
    occurrence: AssistantStatementMentionOccurrence,
) -> PublicStatementMentionOccurrence:
    return PublicStatementMentionOccurrence.model_construct(
        text_part_index=occurrence.text_part_index,
        start_utf16=occurrence.start_utf16,
        end_utf16=occurrence.end_utf16,
        overlap_group=occurrence.overlap_group,
        statement_index=occurrence.statement_index,
        statement_name=occurrence.statement_name,
    )


def _tool_common(part: assistant.AssistantToolPart) -> dict[str, Any]:
    return {
        "type": part.type,
        "toolCallId": part.tool_call_id,
        "state": part.state,
        "title": part.title,
    }


def _completed_tool_common(part: assistant.AssistantToolPart) -> dict[str, Any]:
    return {
        **_tool_common(part),
        "input": PublicToolInputSummary.model_construct(summary=part.input.summary),
    }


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


def _project_preferred_target(
    value: assistant.AssistantCitationLineTarget | assistant.AssistantCitationPdfTarget,
) -> PublicCitationLineTarget | PublicCitationPdfTarget:
    if isinstance(value, assistant.AssistantCitationLineTarget):
        return PublicCitationLineTarget.model_construct(
            kind=value.kind,
            regions=[_project_line_region(item) for item in value.regions],
        )
    return PublicCitationPdfTarget.model_construct(
        kind=value.kind,
        page_indices=list(value.page_indices),
        regions=[_project_pdf_region(item) for item in value.regions],
    )


def _project_statement_source_data(
    value: assistant.AssistantStatementSearchSourceData,
) -> PublicStatementSearchSourceData:
    values: dict[str, Any] = {
        "citation_id": value.citation_id,
        "document_id": value.document_id,
        "title": _bounded_public_text(
            value.title,
            max_chars=TOOL_DOCUMENT_TITLE_MAX_CHARS,
            normalize_whitespace=True,
        ),
        "statement_index": value.statement_index,
        "name": _bounded_public_text(
            value.name,
            max_chars=TOOL_DOCUMENT_TITLE_MAX_CHARS,
            normalize_whitespace=True,
        ),
        "target": (
            None if value.target is None else _project_preferred_target(value.target)
        ),
    }
    if "snippet" in value.model_fields_set:
        values["snippet"] = (
            None
            if value.snippet is None
            else _bounded_public_text(
                value.snippet,
                max_chars=TOOL_RESULT_PREVIEW_MAX_CHARS,
            )
        )
    if (
        "name_resolution" in value.model_fields_set
        and value.name_resolution is not None
    ):
        values["name_resolution"] = PublicStatementSearchNameResolution.model_construct(
            method=value.name_resolution.method,
            type_match_method=value.name_resolution.type_match_method,
            ambiguous=value.name_resolution.ambiguous,
            candidate_count=value.name_resolution.candidate_count,
        )
    return PublicStatementSearchSourceData.model_construct(
        **values,
    )


def _project_rag_source(
    value: assistant.AssistantRagCitationSource,
) -> PublicRagCitationSource:
    values: dict[str, Any] = {
        "citation_id": value.citation_id,
        "source_ref": value.source_ref,
        "document_id": value.document_id,
        "chunk_id": value.chunk_id,
        "title": _bounded_public_text(
            value.title,
            max_chars=TOOL_DOCUMENT_TITLE_MAX_CHARS,
            normalize_whitespace=True,
        ),
        "target": (
            None if value.target is None else _project_preferred_target(value.target)
        ),
    }
    if "snippet" in value.model_fields_set:
        values["snippet"] = (
            None
            if value.snippet is None
            else _bounded_public_text(
                value.snippet,
                max_chars=RAG_SOURCE_PREVIEW_MAX_CHARS,
            )
        )
    return PublicRagCitationSource.model_construct(**values)


def _project_rag_data(
    value: assistant.AssistantRagSourcesData,
) -> PublicRagSourcesData:
    return PublicRagSourcesData.model_construct(
        sources=[_project_rag_source(source) for source in value.sources],
    )


def _bounded_public_text(
    value: str,
    *,
    max_chars: int,
    normalize_whitespace: bool = False,
) -> str:
    projected = " ".join(value.split()) if normalize_whitespace else value
    if len(projected) <= max_chars:
        return projected
    return projected[: max_chars - 1].rstrip() + "…"


__all__ = [
    "PublicChatMessageMetadata",
    "PublicChatSelection",
    "PublicCitationContext",
    "PublicStatementMentionAnnotationsData",
    "PublicStatementMentionAnnotationsPart",
    "PublicStatementMentionOccurrence",
    "PublicUiPart",
    "project_public_assistant_metadata",
    "project_public_chat_message_metadata",
]
