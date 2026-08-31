"""Versioned, application-owned codec for durable product chat transcripts.

This module is deliberately independent of LangChain and frontend SDK types.  The
streaming layer may build ``AssistantUiPart`` values, but those values cross the SQL
boundary only through the explicit adapter below.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Annotated, Literal, cast
from uuid import UUID

from pydantic import Field, TypeAdapter, ValidationError, model_validator

from app.chat.assistant_payloads import (
    AssistantStatementMentionAnnotationsData,
    AssistantStatementMentionOccurrence,
)
from app.chat.context.assistant_metadata import (
    AssistantCitationContext,
    AssistantExternalSourceToolResultPart,
    AssistantProjectDocumentsResultPart,
    AssistantRagSourcesPart,
    AssistantReadFileResultPart,
    AssistantReasoningPart,
    AssistantMessageMetadata,
    AssistantStatementMentionAnnotationsPart,
    AssistantStatementSearchSourcePart,
    AssistantTextPart,
    AssistantToolErrorPart,
    AssistantToolInputPart,
    AssistantToolOutputPart,
    AssistantUiPart,
)
from app.chat.message_parts_v1 import (
    StoredExternalSourceToolResultPart,
    StoredProjectDocumentsResultPart,
    StoredRagSourcesPart,
    StoredReadFileResultPart,
    StoredReasoningPart,
    StoredStatementMentionAnnotationsPart,
    StoredStatementSearchSourcePart,
    StoredTextPart,
    StoredToolErrorPart,
    StoredToolOutputPart,
    StoredValueV1,
)

MESSAGE_PARTS_SCHEMA_VERSION = 1
StoredToolPart = Annotated[
    StoredToolOutputPart | StoredToolErrorPart,
    Field(discriminator="state"),
]


MessagePart = Annotated[
    StoredTextPart
    | StoredReasoningPart
    | StoredToolPart
    | StoredStatementSearchSourcePart
    | StoredRagSourcesPart
    | StoredReadFileResultPart
    | StoredProjectDocumentsResultPart
    | StoredExternalSourceToolResultPart
    | StoredStatementMentionAnnotationsPart,
    Field(union_mode="left_to_right"),
]


class MessagePartsDocument(StoredValueV1):
    """The sole durable product transcript representation on a message row."""

    schema_version: Literal[1]
    parts: tuple[MessagePart, ...] = Field(min_length=1)

    @model_validator(mode="before")
    @classmethod
    def require_exact_integer_version(cls, value: object) -> object:
        if isinstance(value, Mapping):
            version = value.get("schema_version")
            if isinstance(version, bool) or not isinstance(version, int):
                raise TypeError("message parts schema version must be an integer")
        return value

    @model_validator(mode="after")
    def validate_owned_references(self) -> MessagePartsDocument:
        ids = [part.id for part in self.parts]
        if len(ids) != len(set(ids)):
            raise ValueError("message part IDs must be unique within their message")
        text_lengths = {
            part.id: len(part.text.encode("utf-16-le")) // 2
            for part in self.parts
            if isinstance(part, StoredTextPart)
        }
        annotations = [
            part
            for part in self.parts
            if isinstance(part, StoredStatementMentionAnnotationsPart)
        ]
        if len(annotations) > 1 or (
            annotations and self.parts[-1] is not annotations[0]
        ):
            raise ValueError("statement annotations must be the final unique part")
        for annotation in annotations:
            for occurrence in annotation.data.occurrences:
                length = text_lengths.get(occurrence.text_part_id)
                if length is None:
                    raise ValueError(
                        "statement mention references an unknown text part"
                    )
                if occurrence.end_utf16 > length:
                    raise ValueError("statement mention interval exceeds its text part")
        return self


_PART_ADAPTER = TypeAdapter(MessagePart)


class MessagePartsDecodeError(ValueError):
    """Raised when an application-written part document cannot be decoded."""


def message_parts_to_storage(document: MessagePartsDocument) -> dict[str, object]:
    return cast(
        dict[str, object],
        document.model_dump(mode="json", by_alias=True, exclude_unset=True),
    )


def message_parts_from_storage(
    raw: object,
    *,
    message_id: UUID,
) -> MessagePartsDocument:
    try:
        if not isinstance(raw, Mapping) or not all(isinstance(k, str) for k in raw):
            raise ValueError("expected a JSON object")
        return MessagePartsDocument.model_validate(raw)
    except (TypeError, ValueError, ValidationError) as exc:
        raise MessagePartsDecodeError(
            f"Stored chat message {message_id} parts are undecodable."
        ) from exc


def human_message_parts(*, message_id: UUID, text: str) -> MessagePartsDocument:
    return MessagePartsDocument(
        schema_version=MESSAGE_PARTS_SCHEMA_VERSION,
        parts=(
            StoredTextPart(
                id=f"part-{message_id}-0",
                type="text",
                text=text,
                state="completed",
            ),
        ),
    )


def human_text_from_message_parts(document: MessagePartsDocument) -> str:
    if len(document.parts) != 1 or not isinstance(document.parts[0], StoredTextPart):
        raise MessagePartsDecodeError(
            "Stored human message must contain exactly one terminal text part."
        )
    return document.parts[0].text


def validate_human_message_parts(document: MessagePartsDocument) -> None:
    """Enforce the current exactly-one-text human transcript shape."""

    human_text_from_message_parts(document)


def validate_assistant_message_parts(
    document: MessagePartsDocument,
    *,
    current_pdf_document_id: str | None,
    activity_duration_ms: int | None,
) -> None:
    """Validate transcript parts together with their message-level metadata."""

    values: dict[str, object] = {
        "ui_parts": assistant_ui_parts_from_message_parts(document),
    }
    if current_pdf_document_id is not None:
        values["citation_context"] = AssistantCitationContext(
            current_pdf_document_id=current_pdf_document_id
        )
    if activity_duration_ms is not None:
        values["activity_duration_ms"] = activity_duration_ms
    AssistantMessageMetadata.model_validate(values)


def assistant_message_parts(
    *,
    message_id: UUID,
    ui_parts: Sequence[AssistantUiPart],
) -> MessagePartsDocument:
    """Admit completed stream parts into the stable storage contract."""

    raw_parts: list[dict[str, object]] = []
    ids_by_index: dict[int, str] = {}
    for index, part in enumerate(ui_parts):
        # Durable identity is allocated entirely from application-owned facts.
        # Provider tool IDs survive only in explicit correlation fields.
        part_id = f"part-{message_id}-{index}"
        ids_by_index[index] = part_id
        if isinstance(part, AssistantToolInputPart):
            raise ValueError("incomplete tool input cannot be persisted")
        dumped = cast(
            dict[str, object],
            part.model_dump(mode="json", by_alias=True, exclude_unset=True),
        )
        dumped["id"] = part_id
        if isinstance(part, AssistantTextPart | AssistantReasoningPart):
            dumped["state"] = "completed"
        elif isinstance(part, AssistantToolOutputPart):
            dumped["tool_call_id"] = dumped.pop("toolCallId")
            dumped["state"] = "completed"
        elif isinstance(part, AssistantToolErrorPart):
            dumped["tool_call_id"] = dumped.pop("toolCallId")
            dumped["error_text"] = dumped.pop("errorText")
            dumped["state"] = "failed"
        if isinstance(part, AssistantStatementMentionAnnotationsPart):
            occurrences: list[dict[str, object]] = []
            for occurrence in part.data.occurrences:
                text_part_id = ids_by_index.get(occurrence.text_part_index)
                if text_part_id is None:
                    raise ValueError(
                        "statement mention references a part after its annotation"
                    )
                occurrence_value = cast(
                    dict[str, object],
                    occurrence.model_dump(mode="json", exclude_unset=True),
                )
                occurrence_value.pop("text_part_index")
                occurrence_value["text_part_id"] = text_part_id
                occurrences.append(occurrence_value)
            dumped["data"] = {"occurrences": occurrences}
        raw_parts.append(dumped)
    return MessagePartsDocument(
        schema_version=MESSAGE_PARTS_SCHEMA_VERSION,
        parts=tuple(_PART_ADAPTER.validate_python(part) for part in raw_parts),
    )


def assistant_ui_parts_from_message_parts(
    document: MessagePartsDocument,
) -> tuple[AssistantUiPart, ...]:
    """Project stored parts to the existing application UI-part domain."""

    index_by_id = {part.id: index for index, part in enumerate(document.parts)}
    projected: list[AssistantUiPart] = []
    for part in document.parts:
        common = part.model_dump(mode="python", by_alias=True, exclude_unset=True)
        if isinstance(part, StoredTextPart):
            common["state"] = "done"
            projected.append(AssistantTextPart.model_validate(common))
        elif isinstance(part, StoredReasoningPart):
            common["state"] = "done"
            projected.append(AssistantReasoningPart.model_validate(common))
        elif isinstance(part, StoredToolOutputPart):
            common["state"] = "output-available"
            common["toolCallId"] = common.pop("tool_call_id")
            projected.append(AssistantToolOutputPart.model_validate(common))
        elif isinstance(part, StoredToolErrorPart):
            common["state"] = "output-error"
            common["toolCallId"] = common.pop("tool_call_id")
            common["errorText"] = common.pop("error_text")
            projected.append(AssistantToolErrorPart.model_validate(common))
        elif isinstance(part, StoredStatementSearchSourcePart):
            projected.append(AssistantStatementSearchSourcePart.model_validate(common))
        elif isinstance(part, StoredRagSourcesPart):
            projected.append(AssistantRagSourcesPart.model_validate(common))
        elif isinstance(part, StoredReadFileResultPart):
            projected.append(AssistantReadFileResultPart.model_validate(common))
        elif isinstance(part, StoredProjectDocumentsResultPart):
            projected.append(AssistantProjectDocumentsResultPart.model_validate(common))
        elif isinstance(part, StoredExternalSourceToolResultPart):
            projected.append(
                AssistantExternalSourceToolResultPart.model_validate(common)
            )
        else:
            occurrences = tuple(
                AssistantStatementMentionOccurrence(
                    text_part_index=index_by_id[occurrence.text_part_id],
                    start_utf16=occurrence.start_utf16,
                    end_utf16=occurrence.end_utf16,
                    overlap_group=occurrence.overlap_group,
                    statement_index=occurrence.statement_index,
                    statement_name=occurrence.statement_name,
                    snippet=occurrence.snippet,
                )
                for occurrence in part.data.occurrences
            )
            projected.append(
                AssistantStatementMentionAnnotationsPart(
                    type=part.type,
                    data=AssistantStatementMentionAnnotationsData(
                        occurrences=occurrences
                    ),
                )
            )
    return tuple(projected)


def clone_message_parts(raw: object, *, source_message_id: UUID) -> dict[str, object]:
    """Validate and detach a part document while preserving all stable IDs."""

    return message_parts_to_storage(
        message_parts_from_storage(raw, message_id=source_message_id)
    )


__all__ = [
    "MESSAGE_PARTS_SCHEMA_VERSION",
    "MessagePart",
    "MessagePartsDecodeError",
    "MessagePartsDocument",
    "StoredExternalSourceToolResultPart",
    "StoredProjectDocumentsResultPart",
    "StoredRagSourcesPart",
    "StoredReadFileResultPart",
    "StoredReasoningPart",
    "StoredStatementMentionAnnotationsPart",
    "StoredStatementSearchSourcePart",
    "StoredTextPart",
    "StoredToolErrorPart",
    "StoredToolOutputPart",
    "assistant_message_parts",
    "assistant_ui_parts_from_message_parts",
    "clone_message_parts",
    "human_message_parts",
    "human_text_from_message_parts",
    "validate_human_message_parts",
    "validate_assistant_message_parts",
    "message_parts_from_storage",
    "message_parts_to_storage",
]
