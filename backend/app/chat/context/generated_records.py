from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast
from uuid import UUID

from app.chat.context.current_pdf import CurrentPdfContext
from app.chat.context.events.registry import (
    context_event_order,
    is_context_event,
    parse_generated_context_metadata,
)
from app.chat.context.generated_context_event_types import ContextEvent
from app.chat.context.generated_metadata import (
    ActiveSelectionContextMetadata,
    GeneratedContextMetadata,
    MentionedStatementsContextMetadata,
    ReadingPositionContextMetadata,
)
from app.chat.context.project_document_context_types import ProjectDocumentContextEvent
from app.chat.context.parse_errors import GeneratedContextMetadataParseError
from app.chat.context.selection_types import SelectionInput
from app.chat.enums import ChatMessageRole
from app.statement_index.types import MentionedStatementContext

if TYPE_CHECKING:
    from app.chat.models import ChatMessage


class GeneratedContextInvariantError(ValueError):
    """Raised when a persisted generated-context row violates runtime invariants."""


@dataclass(frozen=True, slots=True)
class GeneratedContextRecord:
    event: ContextEvent
    human_message_id: UUID
    metadata_json: GeneratedContextMetadata

    @classmethod
    def from_message(cls, message: "ChatMessage") -> "GeneratedContextRecord | None":
        if getattr(message, "is_generated_context", False) is not True:
            return None
        if message.role != ChatMessageRole.context:
            raise _invariant_error(
                message,
                "generated context rows must use context role",
            )

        event = _projected_event(message)
        human_message_id = _projected_human_message_id(message)
        payload = _message_metadata(message)
        if event in {"project_document_added", "project_document_changed"}:
            return _project_document_generated_context_record(
                message=message,
                event=event,
                human_message_id=human_message_id,
                payload=payload,
            )
        try:
            metadata = parse_generated_context_metadata(event, payload)
        except GeneratedContextMetadataParseError as exc:
            raise _invariant_error(
                message,
                f"generated context metadata is malformed for event {event!r}",
            ) from exc
        return _typed_generated_context_record(
            event=event,
            human_message_id=human_message_id,
            metadata_json=metadata,
        )

    def to_generated_context_metadata(self) -> GeneratedContextMetadata:
        return self.metadata_json

    def projected_columns(self) -> dict[str, object | None]:
        return {
            "is_generated_context": True,
            "context_event": self.event,
            "context_human_message_id": self.human_message_id,
        }

    def human_message_id_str(self) -> str:
        return str(self.human_message_id)


@dataclass(frozen=True, slots=True)
class ActiveSelectionGeneratedContext(GeneratedContextRecord):
    selection: SelectionInput


@dataclass(frozen=True, slots=True)
class ReadingPositionGeneratedContext(GeneratedContextRecord):
    current_pdf: CurrentPdfContext


@dataclass(frozen=True, slots=True)
class ProjectDocumentGeneratedContext(GeneratedContextRecord):
    project_document_events: tuple[ProjectDocumentContextEvent, ...]


@dataclass(frozen=True, slots=True)
class MentionedStatementsGeneratedContext(GeneratedContextRecord):
    mentioned_statements: tuple[MentionedStatementContext, ...]


def generated_context_records_from_messages(
    messages: Sequence["ChatMessage"],
) -> tuple[GeneratedContextRecord, ...]:
    records: list[GeneratedContextRecord] = []
    for message in messages:
        record = GeneratedContextRecord.from_message(message)
        if record is not None:
            records.append(record)
    return tuple(records)


def generated_context_record_order_key(
    record: GeneratedContextRecord,
    *,
    message_id: object,
) -> tuple[int, str]:
    return (context_event_order(record.event), str(message_id))


def is_generated_context_message(message: "ChatMessage") -> bool:
    return GeneratedContextRecord.from_message(message) is not None


def context_event(message: "ChatMessage") -> ContextEvent | None:
    record = GeneratedContextRecord.from_message(message)
    return record.event if record is not None else None


def generated_context_record_sort_key(message: "ChatMessage") -> tuple[int, str]:
    record = GeneratedContextRecord.from_message(message)
    if record is None:
        return (context_event_order(None), str(message.id))
    return generated_context_record_order_key(record, message_id=message.id)


def _message_metadata(message: "ChatMessage") -> dict[str, Any]:
    metadata = message.metadata_json
    if not isinstance(metadata, Mapping):
        raise _invariant_error(message, "generated context metadata must be an object")
    return dict(metadata)


def _projected_event(message: "ChatMessage") -> ContextEvent:
    event = getattr(message, "context_event", None)
    if not is_context_event(event):
        raise _invariant_error(
            message,
            f"unknown generated context event {event!r}",
        )
    return event


def _projected_human_message_id(message: "ChatMessage") -> UUID:
    raw_human_message_id = getattr(message, "context_human_message_id", None)
    human_message_id = _parse_uuid(raw_human_message_id)
    if human_message_id is None:
        raise _invariant_error(
            message,
            f"invalid generated context human message id {raw_human_message_id!r}",
        )
    return human_message_id


def _parse_uuid(value: object) -> UUID | None:
    if isinstance(value, UUID):
        return value
    if value is None:
        return None
    try:
        return UUID(str(value))
    except (TypeError, ValueError):
        return None


def _typed_generated_context_record(
    *,
    event: ContextEvent,
    human_message_id: UUID,
    metadata_json: GeneratedContextMetadata,
) -> GeneratedContextRecord:
    if event == "active_selection":
        metadata = cast(ActiveSelectionContextMetadata, metadata_json)
        return ActiveSelectionGeneratedContext(
            event=event,
            human_message_id=human_message_id,
            metadata_json=metadata,
            selection=metadata["selection"],
        )
    if event == "reading_position":
        metadata = cast(ReadingPositionContextMetadata, metadata_json)
        reading_position = metadata["reading_position"]
        return ReadingPositionGeneratedContext(
            event=event,
            human_message_id=human_message_id,
            metadata_json=metadata,
            current_pdf=CurrentPdfContext(
                name=reading_position["current_pdf_name"],
                document_id=reading_position["document_id"],
                page=metadata["current_pdf_page"],
            ),
        )
    if event in {"project_document_added", "project_document_changed"}:
        raise GeneratedContextInvariantError(
            "Project-document generated context must be parsed from raw payload."
        )
    if event == "mentioned_statements":
        metadata = cast(MentionedStatementsContextMetadata, metadata_json)
        return MentionedStatementsGeneratedContext(
            event=event,
            human_message_id=human_message_id,
            metadata_json=metadata,
            mentioned_statements=tuple(metadata["mentioned_statements"]),
        )
    raise GeneratedContextInvariantError(
        f"Unhandled generated context event {event!r}."
    )


def _project_document_generated_context_record(
    *,
    message: "ChatMessage",
    event: ContextEvent,
    human_message_id: UUID,
    payload: object,
) -> ProjectDocumentGeneratedContext:
    from app.chat.context.events.project_documents import (
        parse_project_document_events_context_payload_strict,
    )

    try:
        parsed = parse_project_document_events_context_payload_strict(payload)
    except GeneratedContextMetadataParseError as exc:
        raise _invariant_error(
            message,
            f"generated context metadata is malformed for event {event!r}",
        ) from exc
    return ProjectDocumentGeneratedContext(
        event=event,
        human_message_id=human_message_id,
        metadata_json=parsed.metadata,
        project_document_events=parsed.events,
    )


def _invariant_error(
    message: "ChatMessage", reason: str
) -> GeneratedContextInvariantError:
    return GeneratedContextInvariantError(
        f"Malformed generated context message {getattr(message, 'id', None)}: {reason}."
    )
