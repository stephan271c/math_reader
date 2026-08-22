"""Canonical version-four assistant metadata and its strict SQL JSON codec."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Annotated, Literal, cast
from uuid import UUID

from pydantic import Field, StrictInt, StrictStr, ValidationError, model_validator

from app.chat.assistant_payloads import (
    AssistantCitationLineTarget,
    AssistantCitationPdfTarget,
    AssistantLineRegion,
    AssistantMarkdownLocation,
    AssistantPayload,
    AssistantProjectDocumentsDisplayData,
    AssistantPdfRegion,
    AssistantRagCitationSource,
    AssistantRagSourcesData,
    AssistantExternalSourceToolDisplayData,
    AssistantReadFileDisplayData,
    AssistantRetrievalStatementContext,
    AssistantStatementSearchNameResolution,
    AssistantStatementSearchSourceData,
    AssistantStatementMentionAnnotationsData,
    AssistantToolInput,
    AssistantToolInputSummary,
    TOOL_ERROR_TEXT_MAX_CHARS,
    PDF_CHAT_TOOL_INPUT_TYPES,
    compact_tool_input_summary,
)
from app.chat.checkpoints import CanonicalCheckpointRef
from app.chat.context.message_metadata_types import (
    CHAT_MESSAGE_METADATA_SCHEMA_VERSION_KEY,
    CURRENT_ASSISTANT_MESSAGE_METADATA_SCHEMA_VERSION,
)
from app.llm_registry.provenance import ModelRouteSummary

__all__ = [
    "AssistantCitationLineTarget",
    "AssistantCitationPdfTarget",
    "AssistantLineRegion",
    "AssistantMarkdownLocation",
    "AssistantPdfRegion",
    "AssistantRagCitationSource",
    "AssistantRetrievalStatementContext",
    "AssistantStatementSearchNameResolution",
    "AssistantStatementMentionAnnotationsPart",
]


class _CanonicalAssistantValue(AssistantPayload):
    """Immutable assistant-owned value embedding shared application payloads."""


class AssistantCitationContext(_CanonicalAssistantValue):
    current_pdf_document_id: StrictStr | None


class AssistantStepStartPart(_CanonicalAssistantValue):
    type: Literal["step-start"]


class AssistantTextPart(_CanonicalAssistantValue):
    type: Literal["text"]
    text: StrictStr
    state: Literal["done"]


class AssistantReasoningPart(_CanonicalAssistantValue):
    type: Literal["reasoning"]
    text: StrictStr
    state: Literal["done"]


type AssistantToolPartType = Literal[
    "tool-list_project_documents",
    "tool-retrieve_project_context",
    "tool-read_file",
    "tool-statement_search",
    "tool-external_source_search",
    "tool-external_source_fetch",
    "tool-arxiv_search",
    "tool-arxiv_read",
]


class _AssistantToolPart(_CanonicalAssistantValue):
    type: AssistantToolPartType
    tool_call_id: StrictStr = Field(alias="toolCallId")
    title: StrictStr


class AssistantToolInputPart(_AssistantToolPart):
    state: Literal["input-available"]
    input: AssistantToolInputSummary


class AssistantToolOutputPart(_AssistantToolPart):
    state: Literal["output-available"]
    input: AssistantToolInputSummary


class AssistantToolErrorPart(_AssistantToolPart):
    state: Literal["output-error"]
    error_text: Annotated[
        StrictStr,
        Field(alias="errorText", min_length=1, max_length=TOOL_ERROR_TEXT_MAX_CHARS),
    ]
    input: AssistantToolInputSummary


type AssistantToolPart = Annotated[
    AssistantToolInputPart | AssistantToolOutputPart | AssistantToolErrorPart,
    Field(discriminator="state"),
]


class _AssistantDataPart(_CanonicalAssistantValue):
    id: StrictStr


class AssistantStatementSearchSourcePart(_AssistantDataPart):
    type: Literal["data-statement-search-source"]
    data: AssistantStatementSearchSourceData


class AssistantRagSourcesPart(_AssistantDataPart):
    type: Literal["data-rag-sources"]
    data: AssistantRagSourcesData


class AssistantReadFileResultPart(_AssistantDataPart):
    type: Literal["data-read-file-result"]
    data: AssistantReadFileDisplayData


class AssistantProjectDocumentsResultPart(_AssistantDataPart):
    type: Literal["data-project-documents-result"]
    data: AssistantProjectDocumentsDisplayData


class AssistantExternalSourceToolResultPart(_AssistantDataPart):
    type: Literal["data-external-source-tool-result"]
    data: AssistantExternalSourceToolDisplayData


class AssistantStatementMentionAnnotationsPart(_CanonicalAssistantValue):
    """Application-owned finalization data, independent of tool call state."""

    type: Literal["data-statement-mention-annotations"]
    data: AssistantStatementMentionAnnotationsData


type AssistantUiPartV4 = Annotated[
    AssistantStepStartPart
    | AssistantTextPart
    | AssistantReasoningPart
    | AssistantToolPart
    | AssistantStatementSearchSourcePart
    | AssistantRagSourcesPart
    | AssistantReadFileResultPart
    | AssistantProjectDocumentsResultPart
    | AssistantExternalSourceToolResultPart
    | AssistantStatementMentionAnnotationsPart,
    Field(union_mode="left_to_right"),
]


AssistantCheckpointRef = CanonicalCheckpointRef


class AssistantMessageMetadataV4(_CanonicalAssistantValue):
    message_schema_version: Literal[4]
    ui_parts: tuple[AssistantUiPartV4, ...] = Field(default=(), min_length=1)
    empty_response: Literal[True] | None = None
    citation_context: AssistantCitationContext | None = None
    canonical_checkpoint: AssistantCheckpointRef | None = None
    model_route: ModelRouteSummary | None = None
    duration_seconds: Annotated[StrictInt, Field(ge=0)] | None = None

    @model_validator(mode="before")
    @classmethod
    def reject_explicit_null_optional_members(cls, value: object) -> object:
        if isinstance(value, Mapping):
            for name in (
                "empty_response",
                "citation_context",
                "canonical_checkpoint",
                "model_route",
                "duration_seconds",
            ):
                if name in value and value[name] is None:
                    raise ValueError(f"{name} must be omitted rather than null")
        return value

    @model_validator(mode="after")
    def validate_statement_mention_part_references(self) -> AssistantMessageMetadataV4:
        annotation_indexes = [
            index
            for index, part in enumerate(self.ui_parts)
            if isinstance(part, AssistantStatementMentionAnnotationsPart)
        ]
        current_pdf_document_id = (
            self.citation_context.current_pdf_document_id
            if self.citation_context is not None
            else None
        )
        if not annotation_indexes and current_pdf_document_id is not None:
            raise ValueError(
                "current PDF assistant metadata requires statement mention annotations"
            )
        if not annotation_indexes:
            return self
        if current_pdf_document_id is None:
            raise ValueError(
                "statement mention annotations require a current PDF document"
            )
        if annotation_indexes != [len(self.ui_parts) - 1]:
            raise ValueError(
                "statement mention annotations must be the final unique UI part"
            )
        annotation_part = self.ui_parts[annotation_indexes[0]]
        if not isinstance(annotation_part, AssistantStatementMentionAnnotationsPart):
            raise RuntimeError("statement mention annotation dispatch is inconsistent")
        text_utf16_lengths = {
            index: len(part.text.encode("utf-16-le")) // 2
            for index, part in enumerate(self.ui_parts[: annotation_indexes[0]])
            if isinstance(part, AssistantTextPart)
        }
        for occurrence in annotation_part.data.occurrences:
            text_utf16_length = text_utf16_lengths.get(occurrence.text_part_index)
            if text_utf16_length is None:
                raise ValueError("statement mention references a non-text UI part")
            if occurrence.end_utf16 > text_utf16_length:
                raise ValueError("statement mention interval exceeds its text part")
        return self


type AssistantMessageMetadata = AssistantMessageMetadataV4
type AssistantMetadataStorage = dict[str, object]


class AssistantMetadataDecodeError(ValueError):
    """Raised when present versioned assistant SQL metadata cannot hydrate."""


def assistant_metadata_to_storage(
    metadata: AssistantMessageMetadata,
) -> AssistantMetadataStorage:
    """Serialize one canonical assistant value to its existing SQL spelling."""

    return cast(
        AssistantMetadataStorage,
        metadata.model_dump(
            mode="json",
            by_alias=True,
            exclude_unset=True,
        ),
    )


def assistant_metadata_from_storage(
    raw: object,
    *,
    message_id: UUID,
) -> AssistantMessageMetadata:
    """Strictly hydrate one current application-written SQL JSON value."""

    try:
        if not isinstance(raw, Mapping) or not all(isinstance(key, str) for key in raw):
            raise ValueError("expected a JSON object")
        version = raw.get(CHAT_MESSAGE_METADATA_SCHEMA_VERSION_KEY)
        if (
            type(version) is not int
            or version != CURRENT_ASSISTANT_MESSAGE_METADATA_SCHEMA_VERSION
        ):
            raise ValueError(
                "message_schema_version must be the current assistant version"
            )
        if "empty_response" in raw and raw["empty_response"] is not True:
            raise ValueError("empty_response must be the boolean true")
        return AssistantMessageMetadataV4.model_validate(raw)
    except (TypeError, ValueError, ValidationError) as exc:
        raise AssistantMetadataDecodeError(
            f"Stored assistant message {message_id} metadata is undecodable."
        ) from exc


def assistant_tool_input_part(
    *,
    tool_name: str,
    tool_call_id: str,
    tool_input: AssistantToolInput,
    title: str,
) -> AssistantToolInputPart:
    """Embed one already admitted application tool input without reparsing it."""

    if tool_name not in PDF_CHAT_TOOL_INPUT_TYPES:
        raise ValueError(f"Unsupported canonical assistant tool {tool_name!r}.")
    values: dict[str, object] = {
        "type": cast(AssistantToolPartType, f"tool-{tool_name}"),
        "tool_call_id": tool_call_id,
        "state": "input-available",
        "input": compact_tool_input_summary(tool_input),
        "title": title,
    }
    return AssistantToolInputPart.model_construct(_fields_set=set(values), **values)


def assistant_tool_output_part(
    part: AssistantToolInputPart,
    *,
    error_text: str | None,
) -> AssistantToolPart:
    """Finalize one compact tool state without retaining model input or output."""

    values: dict[str, object] = {
        "type": part.type,
        "tool_call_id": part.tool_call_id,
        "state": "output-error" if error_text is not None else "output-available",
        "title": part.title,
        "input": part.input,
    }
    if error_text is not None:
        values["error_text"] = error_text
        return AssistantToolErrorPart.model_construct(_fields_set=set(values), **values)
    return AssistantToolOutputPart.model_construct(_fields_set=set(values), **values)


def assistant_data_part(
    *,
    part_type: Literal[
        "data-statement-search-source",
        "data-rag-sources",
        "data-read-file-result",
        "data-project-documents-result",
        "data-external-source-tool-result",
    ],
    part_id: str,
    data: AssistantStatementSearchSourceData
    | AssistantRagSourcesData
    | AssistantReadFileDisplayData
    | AssistantProjectDocumentsDisplayData
    | AssistantExternalSourceToolDisplayData,
) -> (
    AssistantStatementSearchSourcePart
    | AssistantRagSourcesPart
    | AssistantReadFileResultPart
    | AssistantProjectDocumentsResultPart
    | AssistantExternalSourceToolResultPart
):
    """Embed one admitted source value directly in its durable UI part."""

    values: dict[str, object] = {"type": part_type, "id": part_id, "data": data}
    fields = set(values)
    if part_type == "data-statement-search-source" and isinstance(
        data, AssistantStatementSearchSourceData
    ):
        return AssistantStatementSearchSourcePart.model_construct(
            _fields_set=fields, **values
        )
    if part_type == "data-rag-sources" and isinstance(data, AssistantRagSourcesData):
        return AssistantRagSourcesPart.model_construct(_fields_set=fields, **values)
    if part_type == "data-read-file-result" and isinstance(
        data, AssistantReadFileDisplayData
    ):
        return AssistantReadFileResultPart.model_construct(_fields_set=fields, **values)
    if part_type == "data-project-documents-result" and isinstance(
        data, AssistantProjectDocumentsDisplayData
    ):
        return AssistantProjectDocumentsResultPart.model_construct(
            _fields_set=fields, **values
        )
    if part_type == "data-external-source-tool-result" and isinstance(
        data, AssistantExternalSourceToolDisplayData
    ):
        return AssistantExternalSourceToolResultPart.model_construct(
            _fields_set=fields, **values
        )
    raise ValueError(f"Source data does not match assistant part {part_type!r}.")


def assistant_metadata_v4(
    *,
    ui_parts: Sequence[AssistantUiPartV4],
    citation_context: AssistantCitationContext | None,
    empty_response: bool,
    canonical_checkpoint: AssistantCheckpointRef,
    model_route: ModelRouteSummary | None = None,
    duration_seconds: int | None = None,
) -> AssistantMessageMetadataV4:
    """Construct current canonical assistant metadata once before persistence."""

    has_current_pdf = (
        citation_context is not None
        and citation_context.current_pdf_document_id is not None
    )
    annotation_indexes = [
        index
        for index, part in enumerate(ui_parts)
        if isinstance(part, AssistantStatementMentionAnnotationsPart)
    ]
    if bool(annotation_indexes) != has_current_pdf or (
        annotation_indexes and annotation_indexes != [len(ui_parts) - 1]
    ):
        raise ValueError(
            "current PDF metadata and final statement annotations must be paired"
        )

    fields_set = {"message_schema_version", "canonical_checkpoint"}
    if ui_parts:
        fields_set.add("ui_parts")
    if citation_context is not None:
        fields_set.add("citation_context")
    if empty_response:
        fields_set.add("empty_response")
    if model_route is not None:
        fields_set.add("model_route")
    if duration_seconds is not None:
        fields_set.add("duration_seconds")
    return AssistantMessageMetadataV4.model_construct(
        _fields_set=fields_set,
        message_schema_version=CURRENT_ASSISTANT_MESSAGE_METADATA_SCHEMA_VERSION,
        ui_parts=tuple(ui_parts),
        citation_context=citation_context,
        empty_response=True if empty_response else None,
        canonical_checkpoint=canonical_checkpoint,
        model_route=model_route,
        duration_seconds=duration_seconds,
    )
