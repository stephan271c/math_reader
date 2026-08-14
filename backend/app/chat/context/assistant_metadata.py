"""Canonical version-three assistant metadata and its strict SQL JSON codec."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Annotated, Literal, cast
from uuid import UUID

from pydantic import Field, StrictStr, ValidationError, model_validator

from app.chat.assistant_payloads import (
    AssistantArxivReadInput,
    AssistantArxivSearchInput,
    AssistantCitationLineTarget,
    AssistantCitationPdfTarget,
    AssistantLineRegion,
    AssistantMarkdownLocation,
    AssistantNoToolInput,
    AssistantPayload,
    AssistantProjectDocumentsDisplayData,
    AssistantPdfRegion,
    AssistantRagCitationSource,
    AssistantRagSourcesData,
    AssistantReferenceFetchInput,
    AssistantReferenceSearchInput,
    AssistantReferenceToolDisplayData,
    AssistantReadFileDisplayData,
    AssistantReadFileInput,
    AssistantRetrievalStatementContext,
    AssistantRetrieveProjectContextInput,
    AssistantStatementSearchInput,
    AssistantStatementSearchNameResolution,
    AssistantStatementSearchSourceData,
    AssistantStatementMentionAnnotationsData,
    AssistantToolInput,
    AssistantToolInputSummary,
    TOOL_ERROR_TEXT_MAX_CHARS,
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


class _AssistantToolPart(_CanonicalAssistantValue):
    tool_call_id: StrictStr = Field(alias="toolCallId")
    title: StrictStr


class AssistantListProjectDocumentsInputPart(_AssistantToolPart):
    type: Literal["tool-list_project_documents"]
    state: Literal["input-available"]
    input: AssistantToolInputSummary


class AssistantListProjectDocumentsOutputPart(_AssistantToolPart):
    type: Literal["tool-list_project_documents"]
    state: Literal["output-available"]
    input: AssistantToolInputSummary


class AssistantListProjectDocumentsErrorPart(_AssistantToolPart):
    type: Literal["tool-list_project_documents"]
    state: Literal["output-error"]
    error_text: Annotated[
        StrictStr,
        Field(alias="errorText", min_length=1, max_length=TOOL_ERROR_TEXT_MAX_CHARS),
    ]
    input: AssistantToolInputSummary


type AssistantListProjectDocumentsPart = Annotated[
    AssistantListProjectDocumentsInputPart
    | AssistantListProjectDocumentsOutputPart
    | AssistantListProjectDocumentsErrorPart,
    Field(discriminator="state"),
]


class AssistantRetrieveProjectContextInputPart(_AssistantToolPart):
    type: Literal["tool-retrieve_project_context"]
    state: Literal["input-available"]
    input: AssistantToolInputSummary


class AssistantRetrieveProjectContextOutputPart(_AssistantToolPart):
    type: Literal["tool-retrieve_project_context"]
    state: Literal["output-available"]
    input: AssistantToolInputSummary


class AssistantRetrieveProjectContextErrorPart(_AssistantToolPart):
    type: Literal["tool-retrieve_project_context"]
    state: Literal["output-error"]
    error_text: Annotated[
        StrictStr,
        Field(alias="errorText", min_length=1, max_length=TOOL_ERROR_TEXT_MAX_CHARS),
    ]
    input: AssistantToolInputSummary


type AssistantRetrieveProjectContextPart = Annotated[
    AssistantRetrieveProjectContextInputPart
    | AssistantRetrieveProjectContextOutputPart
    | AssistantRetrieveProjectContextErrorPart,
    Field(discriminator="state"),
]


class AssistantReadFileInputPart(_AssistantToolPart):
    type: Literal["tool-read_file"]
    state: Literal["input-available"]
    input: AssistantToolInputSummary


class AssistantReadFileOutputPart(_AssistantToolPart):
    type: Literal["tool-read_file"]
    state: Literal["output-available"]
    input: AssistantToolInputSummary


class AssistantReadFileErrorPart(_AssistantToolPart):
    type: Literal["tool-read_file"]
    state: Literal["output-error"]
    error_text: Annotated[
        StrictStr,
        Field(alias="errorText", min_length=1, max_length=TOOL_ERROR_TEXT_MAX_CHARS),
    ]
    input: AssistantToolInputSummary


type AssistantReadFilePart = Annotated[
    AssistantReadFileInputPart
    | AssistantReadFileOutputPart
    | AssistantReadFileErrorPart,
    Field(discriminator="state"),
]


class AssistantStatementSearchInputPart(_AssistantToolPart):
    type: Literal["tool-statement_search"]
    state: Literal["input-available"]
    input: AssistantToolInputSummary


class AssistantStatementSearchOutputPart(_AssistantToolPart):
    type: Literal["tool-statement_search"]
    state: Literal["output-available"]
    input: AssistantToolInputSummary


class AssistantStatementSearchErrorPart(_AssistantToolPart):
    type: Literal["tool-statement_search"]
    state: Literal["output-error"]
    error_text: Annotated[
        StrictStr,
        Field(alias="errorText", min_length=1, max_length=TOOL_ERROR_TEXT_MAX_CHARS),
    ]
    input: AssistantToolInputSummary


type AssistantStatementSearchPart = Annotated[
    AssistantStatementSearchInputPart
    | AssistantStatementSearchOutputPart
    | AssistantStatementSearchErrorPart,
    Field(discriminator="state"),
]


class AssistantReferenceSearchInputPart(_AssistantToolPart):
    type: Literal["tool-reference_search"]
    state: Literal["input-available"]
    input: AssistantToolInputSummary


class AssistantReferenceSearchOutputPart(_AssistantToolPart):
    type: Literal["tool-reference_search"]
    state: Literal["output-available"]
    input: AssistantToolInputSummary


class AssistantReferenceSearchErrorPart(_AssistantToolPart):
    type: Literal["tool-reference_search"]
    state: Literal["output-error"]
    error_text: Annotated[
        StrictStr,
        Field(alias="errorText", min_length=1, max_length=TOOL_ERROR_TEXT_MAX_CHARS),
    ]
    input: AssistantToolInputSummary


type AssistantReferenceSearchPart = Annotated[
    AssistantReferenceSearchInputPart
    | AssistantReferenceSearchOutputPart
    | AssistantReferenceSearchErrorPart,
    Field(discriminator="state"),
]


class AssistantReferenceFetchInputPart(_AssistantToolPart):
    type: Literal["tool-reference_fetch"]
    state: Literal["input-available"]
    input: AssistantToolInputSummary


class AssistantReferenceFetchOutputPart(_AssistantToolPart):
    type: Literal["tool-reference_fetch"]
    state: Literal["output-available"]
    input: AssistantToolInputSummary


class AssistantReferenceFetchErrorPart(_AssistantToolPart):
    type: Literal["tool-reference_fetch"]
    state: Literal["output-error"]
    error_text: Annotated[
        StrictStr,
        Field(alias="errorText", min_length=1, max_length=TOOL_ERROR_TEXT_MAX_CHARS),
    ]
    input: AssistantToolInputSummary


type AssistantReferenceFetchPart = Annotated[
    AssistantReferenceFetchInputPart
    | AssistantReferenceFetchOutputPart
    | AssistantReferenceFetchErrorPart,
    Field(discriminator="state"),
]


class AssistantArxivSearchInputPart(_AssistantToolPart):
    type: Literal["tool-arxiv_search"]
    state: Literal["input-available"]
    input: AssistantToolInputSummary


class AssistantArxivSearchOutputPart(_AssistantToolPart):
    type: Literal["tool-arxiv_search"]
    state: Literal["output-available"]
    input: AssistantToolInputSummary


class AssistantArxivSearchErrorPart(_AssistantToolPart):
    type: Literal["tool-arxiv_search"]
    state: Literal["output-error"]
    error_text: Annotated[
        StrictStr,
        Field(alias="errorText", min_length=1, max_length=TOOL_ERROR_TEXT_MAX_CHARS),
    ]
    input: AssistantToolInputSummary


type AssistantArxivSearchPart = Annotated[
    AssistantArxivSearchInputPart
    | AssistantArxivSearchOutputPart
    | AssistantArxivSearchErrorPart,
    Field(discriminator="state"),
]


class AssistantArxivReadInputPart(_AssistantToolPart):
    type: Literal["tool-arxiv_read"]
    state: Literal["input-available"]
    input: AssistantToolInputSummary


class AssistantArxivReadOutputPart(_AssistantToolPart):
    type: Literal["tool-arxiv_read"]
    state: Literal["output-available"]
    input: AssistantToolInputSummary


class AssistantArxivReadErrorPart(_AssistantToolPart):
    type: Literal["tool-arxiv_read"]
    state: Literal["output-error"]
    error_text: Annotated[
        StrictStr,
        Field(alias="errorText", min_length=1, max_length=TOOL_ERROR_TEXT_MAX_CHARS),
    ]
    input: AssistantToolInputSummary


type AssistantArxivReadPart = Annotated[
    AssistantArxivReadInputPart
    | AssistantArxivReadOutputPart
    | AssistantArxivReadErrorPart,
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


class AssistantReferenceToolResultPart(_AssistantDataPart):
    type: Literal["data-reference-tool-result"]
    data: AssistantReferenceToolDisplayData


class AssistantStatementMentionAnnotationsPart(_CanonicalAssistantValue):
    """Application-owned finalization data, independent of tool call state."""

    type: Literal["data-statement-mention-annotations"]
    data: AssistantStatementMentionAnnotationsData


type AssistantUiPartV3 = Annotated[
    AssistantStepStartPart
    | AssistantTextPart
    | AssistantReasoningPart
    | AssistantListProjectDocumentsPart
    | AssistantRetrieveProjectContextPart
    | AssistantReadFilePart
    | AssistantStatementSearchPart
    | AssistantReferenceSearchPart
    | AssistantReferenceFetchPart
    | AssistantArxivSearchPart
    | AssistantArxivReadPart
    | AssistantStatementSearchSourcePart
    | AssistantRagSourcesPart
    | AssistantReadFileResultPart
    | AssistantProjectDocumentsResultPart
    | AssistantReferenceToolResultPart
    | AssistantStatementMentionAnnotationsPart,
    Field(discriminator="type"),
]


AssistantCheckpointRef = CanonicalCheckpointRef


class AssistantMessageMetadataV3(_CanonicalAssistantValue):
    message_schema_version: Literal[3]
    ui_parts: tuple[AssistantUiPartV3, ...] = Field(default=(), min_length=1)
    empty_response: Literal[True] | None = None
    citation_context: AssistantCitationContext | None = None
    canonical_checkpoint: AssistantCheckpointRef | None = None
    model_route: ModelRouteSummary | None = None

    @model_validator(mode="before")
    @classmethod
    def reject_explicit_null_optional_members(cls, value: object) -> object:
        if isinstance(value, Mapping):
            for name in (
                "empty_response",
                "citation_context",
                "canonical_checkpoint",
                "model_route",
            ):
                if name in value and value[name] is None:
                    raise ValueError(f"{name} must be omitted rather than null")
        return value

    @model_validator(mode="after")
    def validate_statement_mention_part_references(self) -> AssistantMessageMetadataV3:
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


type AssistantMessageMetadata = AssistantMessageMetadataV3
type AssistantMetadataStorage = dict[str, object]
type AssistantToolInputPart = (
    AssistantListProjectDocumentsInputPart
    | AssistantRetrieveProjectContextInputPart
    | AssistantReadFileInputPart
    | AssistantStatementSearchInputPart
    | AssistantReferenceSearchInputPart
    | AssistantReferenceFetchInputPart
    | AssistantArxivSearchInputPart
    | AssistantArxivReadInputPart
)
type AssistantToolPart = (
    AssistantListProjectDocumentsPart
    | AssistantRetrieveProjectContextPart
    | AssistantReadFilePart
    | AssistantStatementSearchPart
    | AssistantReferenceSearchPart
    | AssistantReferenceFetchPart
    | AssistantArxivSearchPart
    | AssistantArxivReadPart
)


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
        return AssistantMessageMetadataV3.model_validate(raw)
    except (TypeError, ValueError, ValidationError) as exc:
        raise AssistantMetadataDecodeError(
            f"Stored assistant message {message_id} metadata is undecodable."
        ) from exc


def _input_part_values(
    *,
    part_type: str,
    tool_call_id: str,
    input_summary: AssistantToolInputSummary,
    title: str,
) -> dict[str, object]:
    return {
        "type": part_type,
        "tool_call_id": tool_call_id,
        "state": "input-available",
        "input": input_summary,
        "title": title,
    }


def assistant_tool_input_part(
    *,
    tool_name: str,
    tool_call_id: str,
    tool_input: AssistantToolInput,
    title: str,
) -> AssistantToolInputPart:
    """Embed one already admitted application tool input without reparsing it."""

    common = _input_part_values(
        part_type=f"tool-{tool_name}",
        tool_call_id=tool_call_id,
        input_summary=compact_tool_input_summary(tool_input),
        title=title,
    )
    fields = set(common)
    if tool_name == "list_project_documents" and isinstance(
        tool_input, AssistantNoToolInput
    ):
        return AssistantListProjectDocumentsInputPart.model_construct(
            _fields_set=fields, **common
        )
    if tool_name == "retrieve_project_context" and isinstance(
        tool_input, AssistantRetrieveProjectContextInput
    ):
        return AssistantRetrieveProjectContextInputPart.model_construct(
            _fields_set=fields, **common
        )
    if tool_name == "read_file" and isinstance(tool_input, AssistantReadFileInput):
        return AssistantReadFileInputPart.model_construct(_fields_set=fields, **common)
    if tool_name == "statement_search" and isinstance(
        tool_input, AssistantStatementSearchInput
    ):
        return AssistantStatementSearchInputPart.model_construct(
            _fields_set=fields, **common
        )
    if tool_name == "reference_search" and isinstance(
        tool_input, AssistantReferenceSearchInput
    ):
        return AssistantReferenceSearchInputPart.model_construct(
            _fields_set=fields, **common
        )
    if tool_name == "reference_fetch" and isinstance(
        tool_input, AssistantReferenceFetchInput
    ):
        return AssistantReferenceFetchInputPart.model_construct(
            _fields_set=fields, **common
        )
    if tool_name == "arxiv_search" and isinstance(
        tool_input, AssistantArxivSearchInput
    ):
        return AssistantArxivSearchInputPart.model_construct(
            _fields_set=fields, **common
        )
    if tool_name == "arxiv_read" and isinstance(tool_input, AssistantArxivReadInput):
        return AssistantArxivReadInputPart.model_construct(_fields_set=fields, **common)
    raise ValueError(f"Unsupported canonical assistant tool {tool_name!r}.")


def _tool_common(part: AssistantToolInputPart, *, state: str) -> dict[str, object]:
    return {
        "type": part.type,
        "tool_call_id": part.tool_call_id,
        "state": state,
        "title": part.title,
        "input": part.input,
    }


def assistant_tool_output_part(
    part: AssistantToolInputPart,
    *,
    error_text: str | None,
) -> AssistantToolPart:
    """Finalize one compact tool state without retaining model input or output."""

    if error_text is not None:
        common = _tool_common(part, state="output-error")
        values = {**common, "error_text": error_text}
        fields = set(values)
        if isinstance(part, AssistantListProjectDocumentsInputPart):
            return AssistantListProjectDocumentsErrorPart.model_construct(
                _fields_set=fields, **values
            )
        if isinstance(part, AssistantRetrieveProjectContextInputPart):
            return AssistantRetrieveProjectContextErrorPart.model_construct(
                _fields_set=fields, **values
            )
        if isinstance(part, AssistantReadFileInputPart):
            return AssistantReadFileErrorPart.model_construct(
                _fields_set=fields, **values
            )
        if isinstance(part, AssistantStatementSearchInputPart):
            return AssistantStatementSearchErrorPart.model_construct(
                _fields_set=fields, **values
            )
        if isinstance(part, AssistantReferenceSearchInputPart):
            return AssistantReferenceSearchErrorPart.model_construct(
                _fields_set=fields, **values
            )
        if isinstance(part, AssistantReferenceFetchInputPart):
            return AssistantReferenceFetchErrorPart.model_construct(
                _fields_set=fields, **values
            )
        if isinstance(part, AssistantArxivSearchInputPart):
            return AssistantArxivSearchErrorPart.model_construct(
                _fields_set=fields, **values
            )
        return AssistantArxivReadErrorPart.model_construct(_fields_set=fields, **values)

    common = _tool_common(part, state="output-available")
    fields = set(common)
    if isinstance(part, AssistantListProjectDocumentsInputPart):
        return AssistantListProjectDocumentsOutputPart.model_construct(
            _fields_set=fields, **common
        )
    if isinstance(part, AssistantRetrieveProjectContextInputPart):
        return AssistantRetrieveProjectContextOutputPart.model_construct(
            _fields_set=fields, **common
        )
    if isinstance(part, AssistantReadFileInputPart):
        return AssistantReadFileOutputPart.model_construct(_fields_set=fields, **common)
    if isinstance(part, AssistantStatementSearchInputPart):
        return AssistantStatementSearchOutputPart.model_construct(
            _fields_set=fields, **common
        )
    if isinstance(part, AssistantReferenceSearchInputPart):
        return AssistantReferenceSearchOutputPart.model_construct(
            _fields_set=fields, **common
        )
    if isinstance(part, AssistantReferenceFetchInputPart):
        return AssistantReferenceFetchOutputPart.model_construct(
            _fields_set=fields, **common
        )
    if isinstance(part, AssistantArxivSearchInputPart):
        return AssistantArxivSearchOutputPart.model_construct(
            _fields_set=fields, **common
        )
    return AssistantArxivReadOutputPart.model_construct(_fields_set=fields, **common)


def assistant_data_part(
    *,
    part_type: Literal[
        "data-statement-search-source",
        "data-rag-sources",
        "data-read-file-result",
        "data-project-documents-result",
        "data-reference-tool-result",
    ],
    part_id: str,
    data: AssistantStatementSearchSourceData
    | AssistantRagSourcesData
    | AssistantReadFileDisplayData
    | AssistantProjectDocumentsDisplayData
    | AssistantReferenceToolDisplayData,
) -> (
    AssistantStatementSearchSourcePart
    | AssistantRagSourcesPart
    | AssistantReadFileResultPart
    | AssistantProjectDocumentsResultPart
    | AssistantReferenceToolResultPart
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
    if part_type == "data-reference-tool-result" and isinstance(
        data, AssistantReferenceToolDisplayData
    ):
        return AssistantReferenceToolResultPart.model_construct(
            _fields_set=fields, **values
        )
    raise ValueError(f"Source data does not match assistant part {part_type!r}.")


def assistant_metadata_v3(
    *,
    ui_parts: Sequence[AssistantUiPartV3],
    citation_context: AssistantCitationContext | None,
    empty_response: bool,
    canonical_checkpoint: AssistantCheckpointRef,
    model_route: ModelRouteSummary | None = None,
) -> AssistantMessageMetadataV3:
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
    return AssistantMessageMetadataV3.model_construct(
        _fields_set=fields_set,
        message_schema_version=CURRENT_ASSISTANT_MESSAGE_METADATA_SCHEMA_VERSION,
        ui_parts=tuple(ui_parts),
        citation_context=citation_context,
        empty_response=True if empty_response else None,
        canonical_checkpoint=canonical_checkpoint,
        model_route=model_route,
    )
