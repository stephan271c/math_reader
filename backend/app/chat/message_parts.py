"""Application-owned codec for durable product chat transcripts.

This module is deliberately independent of LangChain and frontend SDK types.  The
streaming layer may build ``AssistantUiPart`` values, but those values cross the SQL
boundary only through the explicit adapter below.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import cast
from uuid import UUID

from pydantic import ValidationError

from app.chat.context.assistant_metadata import (
    AssistantReasoningPart,
    AssistantStatementMentionAnnotationsPart,
    AssistantTextPart,
    AssistantToolErrorPart,
    AssistantToolInputPart,
    AssistantToolOutputPart,
    AssistantUiPart,
)
from app.chat.message_parts_v1 import (
    MESSAGE_PART_ADAPTER,
    MessagePart,
    MessagePartsDocumentV1,
    StoredCitationExclusionsData,
    StoredCitationExclusionsPart,
    StoredExternalSourceToolResultPart,
    StoredProjectDocumentsResultPart,
    StoredRagSourcesPart,
    StoredReadFileResultPart,
    StoredSavedArtifactResultPart,
    StoredReasoningPart,
    StoredStatementMentionAnnotationsPart,
    StoredStatementSearchSourcePart,
    StoredTextPart,
    StoredToolErrorPart,
    StoredToolOutputPart,
)

MESSAGE_PARTS_SCHEMA_VERSION = 1


class MessagePartsDecodeError(ValueError):
    """Raised when an application-written part document cannot be decoded."""


def message_parts_to_storage(
    document: MessagePartsDocumentV1,
) -> dict[str, object]:
    return cast(
        dict[str, object],
        document.model_dump(mode="json", by_alias=True, exclude_unset=True),
    )


def message_parts_from_storage(
    raw: object,
    *,
    message_id: UUID,
) -> MessagePartsDocumentV1:
    try:
        return MessagePartsDocumentV1.model_validate(raw)
    except (TypeError, ValueError, ValidationError) as exc:
        raise MessagePartsDecodeError(
            f"Stored chat message {message_id} parts are undecodable."
        ) from exc


def human_message_parts(*, message_id: UUID, text: str) -> MessagePartsDocumentV1:
    return MessagePartsDocumentV1(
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


def human_text_from_message_parts(document: MessagePartsDocumentV1) -> str:
    if len(document.parts) != 1 or not isinstance(document.parts[0], StoredTextPart):
        raise MessagePartsDecodeError(
            "Stored human message must contain exactly one terminal text part."
        )
    return document.parts[0].text


def validate_human_message_parts(document: MessagePartsDocumentV1) -> None:
    """Enforce the current exactly-one-text human transcript shape."""

    human_text_from_message_parts(document)


def assistant_message_parts(
    *,
    message_id: UUID,
    ui_parts: Sequence[AssistantUiPart],
) -> MessagePartsDocumentV1:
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
    document = MessagePartsDocumentV1(
        schema_version=MESSAGE_PARTS_SCHEMA_VERSION,
        parts=tuple(MESSAGE_PART_ADAPTER.validate_python(part) for part in raw_parts),
    )
    return document.validate_owned_references()


def clone_message_parts(raw: object, *, source_message_id: UUID) -> dict[str, object]:
    """Hydrate and detach a part document while preserving all stable IDs."""

    return message_parts_to_storage(
        message_parts_from_storage(raw, message_id=source_message_id)
    )


__all__ = [
    "MESSAGE_PARTS_SCHEMA_VERSION",
    "MessagePart",
    "MessagePartsDecodeError",
    "MessagePartsDocumentV1",
    "StoredCitationExclusionsData",
    "StoredCitationExclusionsPart",
    "StoredExternalSourceToolResultPart",
    "StoredProjectDocumentsResultPart",
    "StoredRagSourcesPart",
    "StoredReadFileResultPart",
    "StoredSavedArtifactResultPart",
    "StoredReasoningPart",
    "StoredStatementMentionAnnotationsPart",
    "StoredStatementSearchSourcePart",
    "StoredTextPart",
    "StoredToolErrorPart",
    "StoredToolOutputPart",
    "assistant_message_parts",
    "clone_message_parts",
    "human_message_parts",
    "human_text_from_message_parts",
    "validate_human_message_parts",
    "message_parts_from_storage",
    "message_parts_to_storage",
]
