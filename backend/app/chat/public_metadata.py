"""Closed public metadata contracts for persisted chat-history responses."""

from __future__ import annotations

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
    EXTERNAL_SOURCE_ARTIFACT_MAX_ENTRIES,
    EXTERNAL_SOURCE_SEARCH_MAX_SOURCES,
    RAG_SOURCE_PREVIEW_MAX_CHARS,
    TOOL_ERROR_TEXT_MAX_CHARS,
    TOOL_DOCUMENT_DISPLAY_MAX_COUNT,
    TOOL_DOCUMENT_TITLE_MAX_CHARS,
    TOOL_INPUT_SUMMARY_MAX_CHARS,
    TOOL_RESULT_PREVIEW_MAX_CHARS,
)
from app.chat.context.model_document_status import ModelDocumentStatus
from app.chat.context.snapshot import ChatContextSnapshot
from app.chat.context import assistant_metadata as assistant
from app.chat.context.selection_types import (
    ChatSelection,
)
from app.chat.context.message_metadata_types import (
    HumanChatMessageMetadataDecodeError,
    human_metadata_from_storage,
)
from app.chat.enums import ChatMessageRole
from app.chat.message_parts import (
    DecodedMessagePartsDocument,
    assistant_ui_parts_from_message_parts,
)
from app.documents.schemas import CitationRegionRead
from app.external_sources.citations import (
    validate_local_external_source_canonical_url,
    validate_local_external_source_locator,
)
from app.external_sources.contracts import (
    EXTERNAL_SOURCE_PREVIEW_MARKDOWN_MAX_CODE_POINTS,
)


NonNegativeInt = Annotated[StrictInt, Field(ge=0)]
BoundedAssistantDurationMs = Annotated[
    StrictInt,
    Field(ge=0, le=assistant.MAX_ASSISTANT_ACTIVITY_DURATION_MS),
]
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
    document_title: StrictStr | None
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


class PublicTextPart(_PublicMetadataModel):
    model_config = ConfigDict(json_schema_serialization_defaults_required=True)

    type: Literal["text"]
    id: NonBlankStr
    text: StrictStr
    state: Literal["done"] = "done"


class PublicReasoningPart(_PublicMetadataModel):
    type: Literal["reasoning"]
    id: NonBlankStr
    text: StrictStr
    state: Literal["done"]
    duration_ms: BoundedAssistantDurationMs | MISSING = MISSING


class PublicToolInputSummary(_PublicMetadataModel):
    summary: StrictStr = Field(
        min_length=1,
        max_length=TOOL_INPUT_SUMMARY_MAX_CHARS,
    )


class _PublicToolPart(_PublicMetadataModel):
    id: NonBlankStr
    type: assistant.AssistantToolPartType
    toolCallId: StrictStr = Field(min_length=1)
    title: StrictStr = Field(max_length=TOOL_DOCUMENT_TITLE_MAX_CHARS)


class PublicToolInputPart(_PublicToolPart):
    state: Literal["input-available"]
    input: PublicToolInputSummary


class PublicToolOutputPart(_PublicToolPart):
    state: Literal["output-available"]
    input: PublicToolInputSummary


class PublicToolErrorPart(_PublicToolPart):
    state: Literal["output-error"]
    errorText: StrictStr = Field(min_length=1, max_length=TOOL_ERROR_TEXT_MAX_CHARS)
    input: PublicToolInputSummary


type PublicToolPart = Annotated[
    PublicToolInputPart | PublicToolOutputPart | PublicToolErrorPart,
    Field(discriminator="state"),
]


class PublicStatementSearchSourceData(_PublicMetadataModel):
    tool_call_id: NonBlankStr | MISSING = Field(default=MISSING, alias="toolCallId")
    citation_id: NonBlankStr = Field(alias="citationId")
    document_id: NonBlankStr = Field(alias="documentId")
    title: StrictStr = Field(max_length=TOOL_DOCUMENT_TITLE_MAX_CHARS)
    statement_index: NonNegativeInt = Field(alias="statementIndex")
    name: StrictStr = Field(max_length=TOOL_DOCUMENT_TITLE_MAX_CHARS)
    regions: list[CitationRegionRead]
    snippet: StrictStr | None | MISSING = Field(
        default=MISSING,
        max_length=TOOL_RESULT_PREVIEW_MAX_CHARS,
    )


class PublicRagCompanionTarget(_PublicMetadataModel):
    statement_index: NonNegativeInt = Field(alias="statementIndex")
    name: StrictStr = Field(max_length=TOOL_DOCUMENT_TITLE_MAX_CHARS)
    part_kind: Literal["statement", "proof"] = Field(alias="partKind")
    regions: list[CitationRegionRead]


class PublicRagCitationSource(_PublicMetadataModel):
    model_config = ConfigDict(json_schema_serialization_defaults_required=True)

    citation_id: NonBlankStr = Field(alias="citationId")
    source_ref: NonBlankStr = Field(alias="sourceRef")
    document_id: NonBlankStr = Field(alias="documentId")
    chunk_id: NonBlankStr = Field(alias="chunkId")
    title: StrictStr = Field(max_length=TOOL_DOCUMENT_TITLE_MAX_CHARS)
    regions: list[CitationRegionRead]
    companions: list[PublicRagCompanionTarget] = Field(default_factory=list)
    snippet: StrictStr | None = Field(max_length=RAG_SOURCE_PREVIEW_MAX_CHARS)


class PublicRagSourcesData(_PublicMetadataModel):
    tool_call_id: NonBlankStr | MISSING = Field(default=MISSING, alias="toolCallId")
    sources: list[PublicRagCitationSource]


class PublicReadFileCitationSource(_PublicMetadataModel):
    citation_id: NonBlankStr = Field(alias="citationId")
    document_id: NonBlankStr = Field(alias="documentId")
    title: StrictStr = Field(max_length=TOOL_DOCUMENT_TITLE_MAX_CHARS)
    start_line: PositiveInt = Field(alias="startLine")
    end_line: PositiveInt = Field(alias="endLine")
    regions: list[CitationRegionRead] = Field(min_length=1)


class PublicReadFileDisplayData(_PublicMetadataModel):
    tool_call_id: NonBlankStr | MISSING = Field(default=MISSING, alias="toolCallId")
    document_title: StrictStr = Field(max_length=TOOL_DOCUMENT_TITLE_MAX_CHARS)
    show_document_label: bool
    requested_offset: PositiveInt
    requested_limit: PositiveInt
    start_line: PositiveInt
    end_line: PositiveInt
    total_lines: PositiveInt
    preview: StrictStr = Field(max_length=TOOL_RESULT_PREVIEW_MAX_CHARS)
    source: PublicReadFileCitationSource | None = None


class PublicProjectDocumentDisplay(_PublicMetadataModel):
    title: StrictStr = Field(max_length=TOOL_DOCUMENT_TITLE_MAX_CHARS)
    status: ModelDocumentStatus


class PublicProjectDocumentsDisplayData(_PublicMetadataModel):
    tool_call_id: NonBlankStr | MISSING = Field(default=MISSING, alias="toolCallId")
    document_count: NonNegativeInt
    documents: list[PublicProjectDocumentDisplay] = Field(
        max_length=TOOL_DOCUMENT_DISPLAY_MAX_COUNT
    )
    omitted_count: NonNegativeInt
    truncated: bool


class PublicExternalSourceArtifactEntry(_PublicMetadataModel):
    source: Literal["nlab", "stacks", "wikipedia", "arxiv"]
    source_key: NonBlankStr
    title: StrictStr
    canonical_url: NonBlankStr
    section: StrictStr | MISSING = MISSING
    content: StrictStr
    preview_markdown: StrictStr = Field(
        alias="previewMarkdown",
        min_length=1,
        max_length=EXTERNAL_SOURCE_PREVIEW_MARKDOWN_MAX_CODE_POINTS,
    )
    source_ref: NonBlankStr | MISSING = Field(default=MISSING, alias="sourceRef")

    @field_validator("preview_markdown")
    @classmethod
    def require_nonblank_preview_markdown(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("external-source preview Markdown must not be blank")
        return value

    @model_validator(mode="after")
    def require_valid_local_locator(self) -> PublicExternalSourceArtifactEntry:
        located = self.source_ref is not MISSING
        if self.source not in {"nlab", "stacks"} and located:
            raise ValueError("unlocated external source cannot publish a locator")
        return self


class PublicExternalSourceStatus(_PublicMetadataModel):
    source: Literal["nlab", "stacks", "wikipedia"]
    status: Literal["success", "no_results", "error"]


class PublicExternalSourceToolDisplayData(_PublicMetadataModel):
    tool_call_id: NonBlankStr | MISSING = Field(default=MISSING, alias="toolCallId")
    entries: list[PublicExternalSourceArtifactEntry] = Field(
        max_length=EXTERNAL_SOURCE_ARTIFACT_MAX_ENTRIES
    )
    source_statuses: list[PublicExternalSourceStatus] = Field(
        max_length=EXTERNAL_SOURCE_SEARCH_MAX_SOURCES
    )


class PublicStatementMentionOccurrence(_PublicMetadataModel):
    text_part_id: NonBlankStr
    start_utf16: NonNegativeInt
    end_utf16: PositiveInt
    overlap_group: StrictStr | None
    statement_index: NonNegativeInt
    statement_name: NonBlankStr
    snippet: Annotated[StrictStr, Field(min_length=1)] | None = None


class PublicStatementMentionAnnotationsData(_PublicMetadataModel):
    occurrences: list[PublicStatementMentionOccurrence]


class _PublicToolDataPart(_PublicMetadataModel):
    id: NonBlankStr


class PublicStatementSearchSourcePart(_PublicToolDataPart):
    type: Literal["data-statement-search-source"]
    data: PublicStatementSearchSourceData


class PublicRagSourcesPart(_PublicToolDataPart):
    type: Literal["data-rag-sources"]
    data: PublicRagSourcesData


class PublicReadFileResultPart(_PublicToolDataPart):
    type: Literal["data-read-file-result"]
    data: PublicReadFileDisplayData


class PublicProjectDocumentsResultPart(_PublicToolDataPart):
    type: Literal["data-project-documents-result"]
    data: PublicProjectDocumentsDisplayData


class PublicExternalSourceToolResultPart(_PublicToolDataPart):
    type: Literal["data-external-source-tool-result"]
    data: PublicExternalSourceToolDisplayData


class PublicStatementMentionAnnotationsPart(_PublicMetadataModel):
    type: Literal["data-statement-mention-annotations"]
    id: NonBlankStr
    data: PublicStatementMentionAnnotationsData


PublicUiPart = Annotated[
    PublicTextPart
    | PublicReasoningPart
    | PublicToolPart
    | PublicStatementSearchSourcePart
    | PublicRagSourcesPart
    | PublicReadFileResultPart
    | PublicProjectDocumentsResultPart
    | PublicExternalSourceToolResultPart
    | PublicStatementMentionAnnotationsPart,
    Field(union_mode="left_to_right"),
]


class CurrentChatMessageMetadataInvalidError(RuntimeError):
    """Raised when versioned app-written metadata is mechanically malformed."""


class PublicCitationGeometryError(ValueError):
    """Raised when trusted internal citation geometry is not publicly drawable."""


class PublicChatMessageMetadata(_PublicMetadataModel):
    """Consumer-shaped metadata emitted by the public history endpoint."""

    selections: list[PublicChatSelection] | MISSING = Field(
        default=MISSING,
        min_length=1,
    )
    citation_context: PublicCitationContext | MISSING = MISSING
    activity_duration_ms: BoundedAssistantDurationMs | MISSING = MISSING
    context_snapshot: ChatContextSnapshot | MISSING = MISSING

    @field_serializer("selections")
    def _serialize_projected_selections(
        self, value: object
    ) -> SerializeAsAny[list[PublicChatSelection]]:
        return cast(SerializeAsAny[list[PublicChatSelection]], value)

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

    if role == ChatMessageRole.human:
        try:
            canonical = human_metadata_from_storage(metadata)
        except HumanChatMessageMetadataDecodeError as exc:
            raise CurrentChatMessageMetadataInvalidError(str(exc)) from exc
        if canonical is None:
            return None
        return PublicChatMessageMetadata.model_construct(
            selections=[
                _project_selection(selection) for selection in canonical.selections
            ]
        )
    if metadata is None:
        return None
    if not isinstance(metadata, dict):
        raise CurrentChatMessageMetadataInvalidError(
            "Current chat message metadata must be an object or null."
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
    try:
        return project_public_assistant_metadata(canonical)
    except PublicCitationGeometryError as exc:
        raise CurrentChatMessageMetadataInvalidError(
            f"Stored assistant message {message_id} has malformed citation geometry."
        ) from exc


def project_public_assistant_metadata(
    metadata: assistant.AssistantMessageMetadata,
) -> PublicChatMessageMetadata | None:
    """Project trusted typed assistant metadata without reparsing its structure."""

    values: dict[str, object] = {}
    if metadata.citation_context is not None:
        values["citation_context"] = PublicCitationContext.model_construct(
            current_pdf_document_id=(metadata.citation_context.current_pdf_document_id)
        )
    if metadata.activity_duration_ms is not None:
        values["activity_duration_ms"] = metadata.activity_duration_ms
    if metadata.context_snapshot is not None:
        values["context_snapshot"] = metadata.context_snapshot
    if not values:
        return None
    return PublicChatMessageMetadata.model_construct(**cast(dict[str, Any], values))


def _project_selection(selection: ChatSelection) -> PublicChatSelection:
    values: dict[str, object] = {
        "document_id": str(selection.document_id),
        "document_title": selection.document_title,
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
    return PublicChatSelection.model_construct(**cast(dict[str, Any], values))


def project_public_message_parts(
    document: DecodedMessagePartsDocument,
) -> list[PublicUiPart]:
    """Project the stable storage contract through the public allowlist."""

    ui_parts = assistant_ui_parts_from_message_parts(document)
    text_part_ids = {
        index: stored.id
        for index, (stored, ui_part) in enumerate(zip(document.parts, ui_parts))
        if isinstance(ui_part, assistant.AssistantTextPart)
    }
    return cast(
        list[PublicUiPart],
        [
            _project_ui_part(
                ui_part,
                part_id=stored.id,
                text_part_ids=text_part_ids,
            )
            for stored, ui_part in zip(document.parts, ui_parts)
        ],
    )


def _project_ui_part(
    part: assistant.AssistantUiPart,
    *,
    part_id: str | None = None,
    text_part_ids: dict[int, str] | None = None,
) -> object:
    public_part_id = part_id or getattr(part, "id", None)
    if not isinstance(public_part_id, str) or not public_part_id:
        # Direct metadata projection remains a test/helper seam. SQL history always
        # supplies the durable ID through ``project_public_message_parts``.
        public_part_id = f"transient-{part.type}"
    if isinstance(part, assistant.AssistantTextPart):
        return PublicTextPart.model_construct(
            id=public_part_id, type=part.type, text=part.text, state=part.state
        )
    if isinstance(part, assistant.AssistantReasoningPart):
        if part.duration_ms is None:
            return PublicReasoningPart.model_construct(
                type=part.type,
                id=public_part_id,
                text=part.text,
                state=part.state,
            )
        return PublicReasoningPart.model_construct(
            type=part.type,
            id=public_part_id,
            text=part.text,
            state=part.state,
            duration_ms=part.duration_ms,
        )
    if isinstance(part, assistant.AssistantToolInputPart):
        return PublicToolInputPart.model_construct(
            id=public_part_id, **_completed_tool_common(part)
        )
    if isinstance(part, assistant.AssistantToolOutputPart):
        return PublicToolOutputPart.model_construct(
            id=public_part_id, **_completed_tool_common(part)
        )
    if isinstance(part, assistant.AssistantToolErrorPart):
        return PublicToolErrorPart.model_construct(
            id=public_part_id,
            **_completed_tool_common(part),
            errorText=part.error_text,
        )
    if isinstance(part, assistant.AssistantStatementSearchSourcePart):
        return PublicStatementSearchSourcePart.model_construct(
            type=part.type,
            id=public_part_id,
            data=_project_statement_source_data(part.data),
        )
    if isinstance(part, assistant.AssistantStatementMentionAnnotationsPart):
        return PublicStatementMentionAnnotationsPart.model_construct(
            type=part.type,
            id=public_part_id,
            data=PublicStatementMentionAnnotationsData.model_construct(
                occurrences=[
                    _project_statement_mention_occurrence(
                        occurrence,
                        text_part_id=(text_part_ids or {}).get(
                            occurrence.text_part_index
                        ),
                    )
                    for occurrence in part.data.occurrences
                ]
            ),
        )
    if isinstance(part, assistant.AssistantReadFileResultPart):
        return PublicReadFileResultPart.model_construct(
            type=part.type,
            id=public_part_id,
            data=project_public_read_file_data(part.data),
        )
    if isinstance(part, assistant.AssistantProjectDocumentsResultPart):
        data_values: dict[str, Any] = {
            **_tool_correlation(part.data),
            "document_count": part.data.document_count,
            "documents": [
                PublicProjectDocumentDisplay.model_construct(
                    title=document.title,
                    status=document.status,
                )
                for document in part.data.documents
            ],
            "omitted_count": part.data.omitted_count,
            "truncated": part.data.truncated,
        }
        return PublicProjectDocumentsResultPart.model_construct(
            type=part.type,
            id=public_part_id,
            data=PublicProjectDocumentsDisplayData.model_construct(**data_values),
        )
    if isinstance(part, assistant.AssistantExternalSourceToolResultPart):
        return PublicExternalSourceToolResultPart.model_construct(
            type=part.type,
            id=public_part_id,
            data=project_public_external_source_data(part.data),
        )
    return PublicRagSourcesPart.model_construct(
        type=part.type,
        id=public_part_id,
        data=_project_rag_data(part.data),
    )


def _tool_correlation(
    data: assistant.AssistantStatementSearchSourceData
    | assistant.AssistantRagSourcesData
    | assistant.AssistantReadFileDisplayData
    | assistant.AssistantProjectDocumentsDisplayData
    | assistant.AssistantExternalSourceToolDisplayData,
) -> dict[str, object]:
    values: dict[str, object] = {}
    if data.tool_call_id is not None:
        values["tool_call_id"] = data.tool_call_id
    return values


def _project_statement_mention_occurrence(
    occurrence: AssistantStatementMentionOccurrence,
    *,
    text_part_id: str | None = None,
) -> PublicStatementMentionOccurrence:
    if text_part_id is None:
        text_part_id = f"transient-text-{occurrence.text_part_index}"
    values: dict[str, Any] = {
        "text_part_id": text_part_id,
        "start_utf16": occurrence.start_utf16,
        "end_utf16": occurrence.end_utf16,
        "overlap_group": occurrence.overlap_group,
        "statement_index": occurrence.statement_index,
        "statement_name": occurrence.statement_name,
    }
    if occurrence.snippet is not None:
        values["snippet"] = occurrence.snippet
    return PublicStatementMentionOccurrence.model_construct(
        _fields_set=set(values),
        **values,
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


def _project_citation_regions(
    value: assistant.AssistantCitationLineTarget | assistant.AssistantCitationPdfTarget,
) -> list[CitationRegionRead]:
    if isinstance(value, assistant.AssistantCitationLineTarget):
        source = [item for item in value.regions if item.bbox_2d is not None]
    else:
        source = list(value.regions)
    regions: list[CitationRegionRead] = []
    for item in source:
        if item.bbox_2d is None:
            continue
        try:
            regions.append(
                CitationRegionRead.model_validate(
                    {
                        "page_index": item.page_index,
                        "rect": {
                            "x0": item.bbox_2d[0],
                            "y0": item.bbox_2d[1],
                            "x1": item.bbox_2d[2],
                            "y1": item.bbox_2d[3],
                        },
                    }
                )
            )
        except ValueError as exc:
            raise PublicCitationGeometryError(
                "Internal citation rectangles must have finite positive area."
            ) from exc
    return regions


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
        "regions": []
        if value.target is None
        else _project_citation_regions(value.target),
    }
    values.update(_tool_correlation(value))
    if "snippet" in value.model_fields_set:
        values["snippet"] = (
            None
            if value.snippet is None
            else _bounded_public_text(
                value.snippet,
                max_chars=TOOL_RESULT_PREVIEW_MAX_CHARS,
            )
        )
    return PublicStatementSearchSourceData.model_construct(
        **values,
    )


def project_public_statement_source_data(
    value: assistant.AssistantStatementSearchSourceData,
) -> PublicStatementSearchSourceData:
    """Project one trusted internal statement artifact to the public DTO."""

    return _project_statement_source_data(value)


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
        "regions": []
        if value.target is None
        else _project_citation_regions(value.target),
        "companions": [
            PublicRagCompanionTarget.model_construct(
                statement_index=companion.statement_index,
                name=_bounded_public_text(
                    companion.name,
                    max_chars=TOOL_DOCUMENT_TITLE_MAX_CHARS,
                    normalize_whitespace=True,
                ),
                part_kind=companion.part_kind,
                regions=(
                    []
                    if companion.target is None
                    else _project_citation_regions(companion.target)
                ),
            )
            for companion in value.companions
        ],
        "snippet": (
            None
            if value.snippet is None
            else _bounded_public_text(
                value.snippet,
                max_chars=RAG_SOURCE_PREVIEW_MAX_CHARS,
            )
        ),
    }
    return PublicRagCitationSource.model_construct(**values)


def _project_rag_data(
    value: assistant.AssistantRagSourcesData,
) -> PublicRagSourcesData:
    values: dict[str, Any] = {
        "sources": [_project_rag_source(source) for source in value.sources]
    }
    values.update(_tool_correlation(value))
    return PublicRagSourcesData.model_construct(**values)


def project_public_rag_data(
    value: assistant.AssistantRagSourcesData,
) -> PublicRagSourcesData:
    """Project trusted internal retrieval artifacts to the public DTO."""

    return _project_rag_data(value)


def project_public_read_file_data(
    value: assistant.AssistantReadFileDisplayData,
) -> PublicReadFileDisplayData:
    """Project one exact read result and its optional navigation range."""

    source = value.source
    public_source = None
    if source is not None:
        public_source = PublicReadFileCitationSource.model_construct(
            citation_id=source.citation_id,
            document_id=source.document_id,
            title=_bounded_public_text(
                source.title,
                max_chars=TOOL_DOCUMENT_TITLE_MAX_CHARS,
                normalize_whitespace=True,
            ),
            start_line=source.start_line,
            end_line=source.end_line,
            regions=_project_citation_regions(source.target),
        )
    values: dict[str, Any] = {
        "document_title": value.document_title,
        "show_document_label": value.show_document_label,
        "requested_offset": value.requested_offset,
        "requested_limit": value.requested_limit,
        "start_line": value.start_line,
        "end_line": value.end_line,
        "total_lines": value.total_lines,
        "preview": value.preview,
        "source": public_source,
    }
    values.update(_tool_correlation(value))
    return PublicReadFileDisplayData.model_construct(**values)


def project_public_external_source_data(
    value: assistant.AssistantExternalSourceToolDisplayData,
) -> PublicExternalSourceToolDisplayData:
    """Project trusted source artifacts to the renderer's exact allowlist."""

    entries = []
    for entry in value.entries:
        if entry.source in {"nlab", "stacks"}:
            validate_local_external_source_canonical_url(
                source=entry.source,
                canonical_url=entry.canonical_url,
            )
        fields: dict[str, object] = {
            "source": entry.source,
            "source_key": entry.upstream_source_key,
            "title": entry.title,
            "canonical_url": entry.canonical_url,
            "content": entry.exact_model_visible_text,
        }
        fields["previewMarkdown"] = entry.display_markdown
        if entry.source_ref is not None:
            assert entry.start_offset is not None
            assert entry.end_offset is not None
            assert entry.canonical_source_length is not None
            validate_local_external_source_locator(
                source=entry.source,
                canonical_url=entry.canonical_url,
                start_offset=entry.start_offset,
                end_offset=entry.end_offset,
                canonical_source_length=entry.canonical_source_length,
            )
            fields["sourceRef"] = entry.source_ref
        if entry.section_label_or_tag is not None:
            fields["section"] = entry.section_label_or_tag
        entries.append(PublicExternalSourceArtifactEntry.model_validate(fields))
    values: dict[str, Any] = {
        "entries": entries,
        "source_statuses": [
            PublicExternalSourceStatus.model_construct(
                **status.model_dump(mode="python")
            )
            for status in value.source_statuses
        ],
    }
    values.update(_tool_correlation(value))
    return PublicExternalSourceToolDisplayData.model_construct(**values)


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
    "PublicCitationGeometryError",
    "PublicChatSelection",
    "PublicCitationContext",
    "PublicStatementMentionAnnotationsData",
    "PublicStatementMentionAnnotationsPart",
    "PublicStatementMentionOccurrence",
    "PublicUiPart",
    "project_public_assistant_metadata",
    "project_public_message_parts",
    "project_public_chat_message_metadata",
    "project_public_external_source_data",
    "project_public_rag_data",
    "project_public_statement_source_data",
]
