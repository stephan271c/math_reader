"""Closed public metadata contracts for persisted chat-history responses."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Annotated, Literal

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
    """Project the privacy allowlist and omit malformed members from legacy rows.

    This is the sole compatibility boundary for pre-contract stored metadata.
    Current writers construct canonical parts at tool and stream boundaries;
    repository persistence only detaches those values for ORM ownership. This
    projector remains closed so canonical internal fields are never exposed by
    default.
    """

    if not isinstance(metadata, Mapping):
        return None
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
