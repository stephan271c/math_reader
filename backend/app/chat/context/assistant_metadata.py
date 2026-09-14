"""Canonical assistant metadata and its strict SQL JSON codec."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Annotated, Literal, cast
from uuid import UUID

from pydantic import (
    Field,
    StrictInt,
    StrictStr,
    ValidationError,
    model_validator,
)

from app.chat.assistant_payloads import (
    AssistantCitationExclusionsData,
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
    AssistantSavedArtifactDisplayData,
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
from app.chat.context.snapshot import ChatContextSnapshot

__all__ = [
    "AssistantCitationExclusionsData",
    "AssistantCitationExclusionsPart",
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


MAX_ASSISTANT_ACTIVITY_DURATION_MS = 7 * 24 * 60 * 60 * 1000
AssistantDurationMs = Annotated[
    StrictInt,
    Field(ge=0, le=MAX_ASSISTANT_ACTIVITY_DURATION_MS),
]


class AssistantCitationContext(_CanonicalAssistantValue):
    current_pdf_document_id: StrictStr | None


class AssistantTextPart(_CanonicalAssistantValue):
    id: StrictStr | None = None
    type: Literal["text"]
    text: StrictStr
    state: Literal["done"]


class AssistantReasoningPart(_CanonicalAssistantValue):
    id: StrictStr | None = None
    type: Literal["reasoning"]
    text: StrictStr
    state: Literal["done"]
    duration_ms: AssistantDurationMs


type AssistantToolPartType = Literal[
    "tool-ls",
    "tool-read_file",
    "tool-write_file",
    "tool-edit_file",
    "tool-grep",
    "tool-task",
    "tool-write_todos",
    "tool-list_project_documents",
    "tool-search_project",
    "tool-read_source",
    "tool-search_statements",
    "tool-search_external_sources",
    "tool-search_arxiv",
    "tool-unavailable",
]


class _AssistantToolPart(_CanonicalAssistantValue):
    id: StrictStr | None = None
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


class AssistantSavedArtifactResultPart(_AssistantDataPart):
    type: Literal["data-saved-artifact-result"]
    data: AssistantSavedArtifactDisplayData


class AssistantCitationExclusionsPart(_AssistantDataPart):
    type: Literal["data-citation-exclusions"]
    data: AssistantCitationExclusionsData


class AssistantStatementMentionAnnotationsPart(_CanonicalAssistantValue):
    """Application-owned finalization data, independent of tool call state."""

    type: Literal["data-statement-mention-annotations"]
    id: StrictStr | None = None
    data: AssistantStatementMentionAnnotationsData


type AssistantUiPart = Annotated[
    AssistantTextPart
    | AssistantReasoningPart
    | AssistantToolPart
    | AssistantStatementSearchSourcePart
    | AssistantRagSourcesPart
    | AssistantReadFileResultPart
    | AssistantProjectDocumentsResultPart
    | AssistantExternalSourceToolResultPart
    | AssistantSavedArtifactResultPart
    | AssistantCitationExclusionsPart
    | AssistantStatementMentionAnnotationsPart,
    Field(union_mode="left_to_right"),
]


def _validate_statement_mention_part_references(
    *,
    ui_parts: Sequence[AssistantUiPart],
    citation_context: AssistantCitationContext | None,
) -> None:
    annotation_indexes = [
        index
        for index, part in enumerate(ui_parts)
        if isinstance(part, AssistantStatementMentionAnnotationsPart)
    ]
    current_pdf_document_id = (
        citation_context.current_pdf_document_id
        if citation_context is not None
        else None
    )
    if not annotation_indexes and current_pdf_document_id is not None:
        raise ValueError(
            "current PDF assistant metadata requires statement mention annotations"
        )
    if not annotation_indexes:
        return
    if current_pdf_document_id is None:
        raise ValueError("statement mention annotations require a current PDF document")
    if annotation_indexes != [len(ui_parts) - 1]:
        raise ValueError(
            "statement mention annotations must be the final unique UI part"
        )
    annotation_part = ui_parts[annotation_indexes[0]]
    if not isinstance(annotation_part, AssistantStatementMentionAnnotationsPart):
        raise RuntimeError("statement mention annotation dispatch is inconsistent")
    text_utf16_lengths = {
        index: len(part.text.encode("utf-16-le")) // 2
        for index, part in enumerate(ui_parts[: annotation_indexes[0]])
        if isinstance(part, AssistantTextPart)
    }
    for occurrence in annotation_part.data.occurrences:
        text_utf16_length = text_utf16_lengths.get(occurrence.text_part_index)
        if text_utf16_length is None:
            raise ValueError("statement mention references a non-text UI part")
        if occurrence.end_utf16 > text_utf16_length:
            raise ValueError("statement mention interval exceeds its text part")


class AssistantMessageMetadata(_CanonicalAssistantValue):
    """Message-level assistant state plus one compact checkpoint identity.

    ``ui_parts`` is a transient construction field retained for the stream adapter;
    it is deliberately excluded from SQL metadata.  Durable transcript parts live
    only in ``chat_messages.parts_json``.
    """

    ui_parts: tuple[AssistantUiPart, ...] = Field(
        default=(), min_length=1, exclude=True
    )
    citation_context: AssistantCitationContext | None = None
    checkpoint_id: StrictStr | None = None
    # The initial fork owns a completed boundary, but no replayable input turn.
    fork_seed: Literal[True] | None = None
    # Text-only responses have no activity segments and omit this field.
    activity_segment_durations_ms: tuple[AssistantDurationMs, ...] | None = Field(
        default=None,
        min_length=1,
    )
    context_snapshot: ChatContextSnapshot | None = None

    @model_validator(mode="before")
    @classmethod
    def reject_explicit_null_optional_members(cls, value: object) -> object:
        if isinstance(value, Mapping):
            for name in (
                "citation_context",
                "checkpoint_id",
                "fork_seed",
                "activity_segment_durations_ms",
                "context_snapshot",
            ):
                if name in value and value[name] is None:
                    raise ValueError(f"{name} must be omitted rather than null")
        return value

    @model_validator(mode="after")
    def validate_statement_mention_part_references(self) -> AssistantMessageMetadata:
        # SQL hydration intentionally omits the transient construction parts. Their
        # own versioned document is decoded separately at the repository/history
        # boundary, so cross-part validation belongs only to ingress values that
        # explicitly carry ``ui_parts``.
        if "ui_parts" not in self.model_fields_set:
            if self.activity_segment_durations_ms is not None:
                _validate_activity_segment_durations(
                    activity_segment_durations_ms=self.activity_segment_durations_ms,
                )
            return self
        _validate_statement_mention_part_references(
            ui_parts=self.ui_parts,
            citation_context=self.citation_context,
        )
        _validate_activity_timing(
            ui_parts=self.ui_parts,
            activity_segment_durations_ms=self.activity_segment_durations_ms,
        )
        return self


def _validate_activity_timing(
    *,
    ui_parts: Sequence[AssistantUiPart],
    activity_segment_durations_ms: Sequence[int] | None = None,
) -> None:
    max_reasoning_durations_ms: list[int] = []
    segment_has_activity = False
    for part in ui_parts:
        if isinstance(part, AssistantTextPart) and part.text:
            segment_has_activity = False
            continue
        if not isinstance(
            part,
            AssistantReasoningPart
            | AssistantToolInputPart
            | AssistantToolOutputPart
            | AssistantToolErrorPart,
        ):
            continue
        if not segment_has_activity:
            max_reasoning_durations_ms.append(0)
            segment_has_activity = True
        if isinstance(part, AssistantReasoningPart):
            max_reasoning_durations_ms[-1] = max(
                max_reasoning_durations_ms[-1], part.duration_ms
            )

    if not max_reasoning_durations_ms:
        if activity_segment_durations_ms is not None:
            raise ValueError(
                "activity segment durations require reasoning or tool activity"
            )
        return
    if activity_segment_durations_ms is None:
        raise ValueError("assistant activity requires segment durations")
    if len(activity_segment_durations_ms) != len(max_reasoning_durations_ms):
        raise ValueError(
            "activity segment duration count must match activity runs separated "
            "by assistant text"
        )
    _validate_activity_segment_durations(
        activity_segment_durations_ms=activity_segment_durations_ms,
    )

    for reasoning_duration_ms, segment_duration_ms in zip(
        max_reasoning_durations_ms, activity_segment_durations_ms, strict=True
    ):
        if reasoning_duration_ms > segment_duration_ms:
            raise ValueError(
                "reasoning duration cannot exceed its activity segment duration"
            )


def _validate_activity_segment_durations(
    *,
    activity_segment_durations_ms: Sequence[int],
) -> None:
    if not activity_segment_durations_ms:
        raise ValueError("activity segment durations must not be empty")
    for duration in activity_segment_durations_ms:
        _validate_duration_value("activity_segment_durations_ms", duration)


def _validate_duration_value(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value < 0 or value > MAX_ASSISTANT_ACTIVITY_DURATION_MS:
        raise ValueError(
            f"{name} must be between 0 and "
            f"{MAX_ASSISTANT_ACTIVITY_DURATION_MS} milliseconds"
        )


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
            exclude={"ui_parts"},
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
        if "ui_parts" in raw:
            raise ValueError("transcript parts do not belong in assistant metadata")
        return AssistantMessageMetadata.model_validate(raw)
    except (TypeError, ValueError, ValidationError) as exc:
        raise AssistantMetadataDecodeError(
            f"Stored assistant message {message_id} metadata is undecodable."
        ) from exc


def assistant_tool_input_part(
    *,
    tool_name: str,
    tool_call_id: str,
    tool_input: AssistantToolInput | AssistantToolInputSummary,
    title: str,
) -> AssistantToolInputPart:
    """Embed one admitted or safely summarized tool input without retaining args."""

    known_tool = tool_name in PDF_CHAT_TOOL_INPUT_TYPES
    if not known_tool and not isinstance(tool_input, AssistantToolInputSummary):
        raise ValueError(f"Unsupported canonical assistant tool {tool_name!r}.")
    part_type = f"tool-{tool_name}" if known_tool else "tool-unavailable"
    values: dict[str, object] = {
        "type": cast(AssistantToolPartType, part_type),
        "tool_call_id": tool_call_id,
        "state": "input-available",
        "input": (
            tool_input
            if isinstance(tool_input, AssistantToolInputSummary)
            else compact_tool_input_summary(tool_input)
        ),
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
        "data-saved-artifact-result",
        "data-citation-exclusions",
    ],
    part_id: str,
    data: AssistantStatementSearchSourceData
    | AssistantRagSourcesData
    | AssistantReadFileDisplayData
    | AssistantProjectDocumentsDisplayData
    | AssistantExternalSourceToolDisplayData
    | AssistantSavedArtifactDisplayData
    | AssistantCitationExclusionsData,
) -> (
    AssistantStatementSearchSourcePart
    | AssistantRagSourcesPart
    | AssistantReadFileResultPart
    | AssistantProjectDocumentsResultPart
    | AssistantExternalSourceToolResultPart
    | AssistantSavedArtifactResultPart
    | AssistantCitationExclusionsPart
):
    """Embed one admitted source value directly in its durable UI part."""

    values: dict[str, object] = {
        "type": part_type,
        "id": part_id,
        "data": data,
    }
    fields = set(values)
    if part_type == "data-citation-exclusions" and isinstance(
        data, AssistantCitationExclusionsData
    ):
        return AssistantCitationExclusionsPart.model_construct(
            _fields_set=fields, **values
        )
    if part_type == "data-saved-artifact-result" and isinstance(
        data, AssistantSavedArtifactDisplayData
    ):
        return AssistantSavedArtifactResultPart.model_construct(
            _fields_set=fields, **values
        )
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


def assistant_message_metadata(
    *,
    ui_parts: Sequence[AssistantUiPart],
    citation_context: AssistantCitationContext | None,
    checkpoint_id: str,
    activity_segment_durations_ms: Sequence[int] | None = None,
    context_snapshot: ChatContextSnapshot | None = None,
) -> AssistantMessageMetadata:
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

    if not checkpoint_id.strip():
        raise ValueError("Assistant checkpoint id must be nonblank.")
    _validate_activity_timing(
        ui_parts=ui_parts,
        activity_segment_durations_ms=activity_segment_durations_ms,
    )
    fields_set = {"checkpoint_id"}
    if ui_parts:
        fields_set.add("ui_parts")
    if citation_context is not None:
        fields_set.add("citation_context")
    if activity_segment_durations_ms is not None:
        fields_set.add("activity_segment_durations_ms")
    if context_snapshot is not None:
        fields_set.add("context_snapshot")
    return AssistantMessageMetadata.model_construct(
        _fields_set=fields_set,
        ui_parts=tuple(ui_parts),
        citation_context=citation_context,
        checkpoint_id=checkpoint_id,
        activity_segment_durations_ms=(
            None
            if activity_segment_durations_ms is None
            else tuple(activity_segment_durations_ms)
        ),
        context_snapshot=context_snapshot,
    )
