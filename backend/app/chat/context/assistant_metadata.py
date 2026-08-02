"""Canonical version-two assistant metadata and its strict SQL JSON codec."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from math import isfinite
from types import MappingProxyType
from typing import Annotated, Literal, cast
from uuid import UUID

from pydantic import Field, StrictStr, ValidationError, model_validator

from app.chat.assistant_payloads import (
    AssistantDocumentMarkdownRead,
    AssistantLineRegion,
    AssistantMarkdownLocation,
    AssistantNoToolInput,
    AssistantPayload,
    AssistantPdfRegion,
    AssistantProjectDocumentSummary,
    AssistantRagCitationSource,
    AssistantRagSourcesData,
    AssistantReadFileInput,
    AssistantHistoricalRetrievalStatementContext,
    AssistantRetrievalResult,
    AssistantRetrievalStatementContext,
    AssistantRetrieveProjectContextInput,
    AssistantStatementSearchInput,
    AssistantStatementSearchNameResolution,
    AssistantStatementSearchResult,
    AssistantStatementSearchSourceData,
    AssistantStatementSearchSourceIdentifier,
    AssistantStatementSearchSourceTarget,
    AssistantStatementMentionAnnotationsData,
    AssistantToolInput,
)
from app.chat.checkpoints import CanonicalCheckpointRef

__all__ = [
    "AssistantLineRegion",
    "AssistantMarkdownLocation",
    "AssistantPdfRegion",
    "AssistantRagCitationSource",
    "AssistantHistoricalRetrievalStatementContext",
    "AssistantRetrievalStatementContext",
    "AssistantStatementSearchNameResolution",
    "AssistantStatementSearchSourceIdentifier",
    "AssistantStatementSearchSourceTarget",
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
    input: AssistantNoToolInput


class AssistantListProjectDocumentsOutputPart(_AssistantToolPart):
    type: Literal["tool-list_project_documents"]
    state: Literal["output-available"]
    input: AssistantNoToolInput
    output: tuple[AssistantProjectDocumentSummary, ...]


class AssistantListProjectDocumentsErrorPart(_AssistantToolPart):
    type: Literal["tool-list_project_documents"]
    state: Literal["output-error"]
    input: AssistantNoToolInput
    error_text: StrictStr = Field(alias="errorText")


type AssistantListProjectDocumentsPart = Annotated[
    AssistantListProjectDocumentsInputPart
    | AssistantListProjectDocumentsOutputPart
    | AssistantListProjectDocumentsErrorPart,
    Field(discriminator="state"),
]


class AssistantRetrieveProjectContextInputPart(_AssistantToolPart):
    type: Literal["tool-retrieve_project_context"]
    state: Literal["input-available"]
    input: AssistantRetrieveProjectContextInput


class AssistantRetrieveProjectContextOutputPart(_AssistantToolPart):
    type: Literal["tool-retrieve_project_context"]
    state: Literal["output-available"]
    input: AssistantRetrieveProjectContextInput
    output: tuple[AssistantRetrievalResult, ...]


class AssistantRetrieveProjectContextErrorPart(_AssistantToolPart):
    type: Literal["tool-retrieve_project_context"]
    state: Literal["output-error"]
    input: AssistantRetrieveProjectContextInput
    error_text: StrictStr = Field(alias="errorText")


type AssistantRetrieveProjectContextPart = Annotated[
    AssistantRetrieveProjectContextInputPart
    | AssistantRetrieveProjectContextOutputPart
    | AssistantRetrieveProjectContextErrorPart,
    Field(discriminator="state"),
]


class AssistantReadFileInputPart(_AssistantToolPart):
    type: Literal["tool-read_file"]
    state: Literal["input-available"]
    input: AssistantReadFileInput


class AssistantReadFileOutputPart(_AssistantToolPart):
    type: Literal["tool-read_file"]
    state: Literal["output-available"]
    input: AssistantReadFileInput
    output: AssistantDocumentMarkdownRead


class AssistantReadFileErrorPart(_AssistantToolPart):
    type: Literal["tool-read_file"]
    state: Literal["output-error"]
    input: AssistantReadFileInput
    error_text: StrictStr = Field(alias="errorText")


type AssistantReadFilePart = Annotated[
    AssistantReadFileInputPart
    | AssistantReadFileOutputPart
    | AssistantReadFileErrorPart,
    Field(discriminator="state"),
]


class AssistantStatementSearchInputPart(_AssistantToolPart):
    type: Literal["tool-statement_search"]
    state: Literal["input-available"]
    input: AssistantStatementSearchInput


class AssistantStatementSearchOutputPart(_AssistantToolPart):
    type: Literal["tool-statement_search"]
    state: Literal["output-available"]
    input: AssistantStatementSearchInput
    output: AssistantStatementSearchResult | None


class AssistantStatementSearchErrorPart(_AssistantToolPart):
    type: Literal["tool-statement_search"]
    state: Literal["output-error"]
    input: AssistantStatementSearchInput
    error_text: StrictStr = Field(alias="errorText")


type AssistantStatementSearchPart = Annotated[
    AssistantStatementSearchInputPart
    | AssistantStatementSearchOutputPart
    | AssistantStatementSearchErrorPart,
    Field(discriminator="state"),
]


class _AssistantDataPart(_CanonicalAssistantValue):
    id: StrictStr | None = None

    @model_validator(mode="before")
    @classmethod
    def reject_explicit_null_id(cls, value: object) -> object:
        if isinstance(value, Mapping) and "id" in value and value["id"] is None:
            raise ValueError("data part id must be omitted or a string")
        return value


class AssistantStatementSearchSourcePart(_AssistantDataPart):
    type: Literal["data-statement-search-source"]
    data: AssistantStatementSearchSourceData


class AssistantRagSourcesPart(_AssistantDataPart):
    type: Literal["data-rag-sources"]
    data: AssistantRagSourcesData


class AssistantStatementMentionAnnotationsPart(_CanonicalAssistantValue):
    """Application-owned finalization data, independent of tool call state."""

    type: Literal["data-statement-mention-annotations"]
    data: AssistantStatementMentionAnnotationsData


type AssistantUiPartV2 = Annotated[
    AssistantStepStartPart
    | AssistantTextPart
    | AssistantReasoningPart
    | AssistantListProjectDocumentsPart
    | AssistantRetrieveProjectContextPart
    | AssistantReadFilePart
    | AssistantStatementSearchPart
    | AssistantStatementSearchSourcePart
    | AssistantRagSourcesPart
    | AssistantStatementMentionAnnotationsPart,
    Field(discriminator="type"),
]


AssistantCheckpointRef = CanonicalCheckpointRef


class AssistantMessageMetadataV2(_CanonicalAssistantValue):
    message_schema_version: Literal[2]
    ui_parts: tuple[AssistantUiPartV2, ...] = Field(default=(), min_length=1)
    empty_response: Literal[True] | None = None
    citation_context: AssistantCitationContext | None = None
    canonical_checkpoint: AssistantCheckpointRef | None = None
    opaque_top_level_internal: tuple[tuple[StrictStr, object], ...] = Field(
        default=(),
        exclude=True,
        repr=False,
    )

    @model_validator(mode="before")
    @classmethod
    def reject_explicit_null_optional_members(cls, value: object) -> object:
        if isinstance(value, Mapping):
            for name in ("empty_response", "citation_context", "canonical_checkpoint"):
                if name in value and value[name] is None:
                    raise ValueError(f"{name} must be omitted rather than null")
        return value

    @model_validator(mode="after")
    def validate_statement_mention_part_references(self) -> AssistantMessageMetadataV2:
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


type AssistantMessageMetadata = AssistantMessageMetadataV2
type AssistantMetadataStorage = dict[str, object]
type AssistantToolInputPart = (
    AssistantListProjectDocumentsInputPart
    | AssistantRetrieveProjectContextInputPart
    | AssistantReadFileInputPart
    | AssistantStatementSearchInputPart
)
type AssistantToolPart = (
    AssistantListProjectDocumentsPart
    | AssistantRetrieveProjectContextPart
    | AssistantReadFilePart
    | AssistantStatementSearchPart
)


class AssistantMetadataDecodeError(ValueError):
    """Raised when present versioned assistant SQL metadata cannot hydrate."""


_KNOWN_STORAGE_NAMES = frozenset(
    {
        "message_schema_version",
        "ui_parts",
        "empty_response",
        "citation_context",
        "canonical_checkpoint",
    }
)


def _opaque_json_from_storage(value: object) -> object:
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    if isinstance(value, float) and isfinite(value):
        return value
    if isinstance(value, list):
        return tuple(_opaque_json_from_storage(item) for item in value)
    if isinstance(value, Mapping) and all(isinstance(key, str) for key in value):
        return MappingProxyType(
            {key: _opaque_json_from_storage(item) for key, item in value.items()}
        )
    raise ValueError("opaque assistant metadata must be finite JSON")


def _opaque_json_to_storage(value: object) -> object:
    if value is None or isinstance(value, (str, bool)):
        return value
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    if isinstance(value, float) and isfinite(value):
        return value
    if isinstance(value, tuple):
        return [_opaque_json_to_storage(item) for item in value]
    if isinstance(value, Mapping) and all(isinstance(key, str) for key in value):
        return {key: _opaque_json_to_storage(item) for key, item in value.items()}
    raise TypeError("Canonical opaque assistant metadata is not frozen JSON.")


def assistant_metadata_to_storage(
    metadata: AssistantMessageMetadata,
) -> AssistantMetadataStorage:
    """Serialize one canonical assistant value to its existing SQL spelling."""

    stored: AssistantMetadataStorage = {
        key: _opaque_json_to_storage(value)
        for key, value in metadata.opaque_top_level_internal
    }
    canonical = metadata.model_dump(
        mode="json",
        by_alias=True,
        exclude_unset=True,
    )
    stored.update(cast(dict[str, object], canonical))
    return stored


def assistant_metadata_from_storage(
    raw: object,
    *,
    message_id: UUID,
) -> AssistantMessageMetadata:
    """Strictly hydrate one version-two application-written SQL JSON value."""

    try:
        if not isinstance(raw, Mapping) or not all(isinstance(key, str) for key in raw):
            raise ValueError("expected a JSON object")
        known = {
            key: value for key, value in raw.items() if key in _KNOWN_STORAGE_NAMES
        }
        version = known.get("message_schema_version")
        if type(version) is not int or version != 2:
            raise ValueError("message_schema_version must be the integer 2")
        if "empty_response" in known and known["empty_response"] is not True:
            raise ValueError("empty_response must be the boolean true")
        opaque = tuple(
            (key, _opaque_json_from_storage(value))
            for key, value in raw.items()
            if key not in _KNOWN_STORAGE_NAMES
        )
        if opaque:
            known["opaque_top_level_internal"] = opaque
        return AssistantMessageMetadataV2.model_validate(known)
    except (TypeError, ValueError, ValidationError) as exc:
        raise AssistantMetadataDecodeError(
            f"Stored assistant message {message_id} metadata is undecodable."
        ) from exc


def _input_part_values(
    *,
    part_type: str,
    tool_call_id: str,
    tool_input: AssistantToolInput,
    title: str,
) -> dict[str, object]:
    return {
        "type": part_type,
        "tool_call_id": tool_call_id,
        "state": "input-available",
        "input": tool_input,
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
        tool_input=tool_input,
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
    raise ValueError(f"Unsupported canonical assistant tool {tool_name!r}.")


def _tool_common(part: AssistantToolInputPart, *, state: str) -> dict[str, object]:
    return {
        "type": part.type,
        "tool_call_id": part.tool_call_id,
        "state": state,
        "input": part.input,
        "title": part.title,
    }


def assistant_tool_output_part(
    part: AssistantToolInputPart,
    *,
    output: object,
    error_text: str | None,
) -> AssistantToolPart:
    """Finalize one canonical tool state while retaining its admitted values."""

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
        return AssistantStatementSearchErrorPart.model_construct(
            _fields_set=fields, **values
        )

    common = _tool_common(part, state="output-available")
    values = {**common, "output": output}
    fields = set(values)
    if isinstance(part, AssistantListProjectDocumentsInputPart):
        return AssistantListProjectDocumentsOutputPart.model_construct(
            _fields_set=fields, **values
        )
    if isinstance(part, AssistantRetrieveProjectContextInputPart):
        return AssistantRetrieveProjectContextOutputPart.model_construct(
            _fields_set=fields, **values
        )
    if isinstance(part, AssistantReadFileInputPart):
        return AssistantReadFileOutputPart.model_construct(_fields_set=fields, **values)
    return AssistantStatementSearchOutputPart.model_construct(
        _fields_set=fields, **values
    )


def assistant_data_part(
    *,
    part_type: Literal["data-statement-search-source", "data-rag-sources"],
    part_id: str | None,
    data: AssistantStatementSearchSourceData | AssistantRagSourcesData,
) -> AssistantStatementSearchSourcePart | AssistantRagSourcesPart:
    """Embed one admitted source value directly in its durable UI part."""

    values: dict[str, object] = {"type": part_type, "data": data}
    if part_id is not None:
        values["id"] = part_id
    fields = set(values)
    if part_type == "data-statement-search-source" and isinstance(
        data, AssistantStatementSearchSourceData
    ):
        return AssistantStatementSearchSourcePart.model_construct(
            _fields_set=fields, **values
        )
    if part_type == "data-rag-sources" and isinstance(data, AssistantRagSourcesData):
        return AssistantRagSourcesPart.model_construct(_fields_set=fields, **values)
    raise ValueError(f"Source data does not match assistant part {part_type!r}.")


def assistant_metadata_v2(
    *,
    ui_parts: Sequence[AssistantUiPartV2],
    citation_context: AssistantCitationContext | None,
    empty_response: bool,
    canonical_checkpoint: AssistantCheckpointRef,
) -> AssistantMessageMetadataV2:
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
    return AssistantMessageMetadataV2.model_construct(
        _fields_set=fields_set,
        message_schema_version=2,
        ui_parts=tuple(ui_parts),
        citation_context=citation_context,
        empty_response=True if empty_response else None,
        canonical_checkpoint=canonical_checkpoint,
    )
