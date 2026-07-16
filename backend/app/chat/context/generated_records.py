"""Read persisted generated-context chat rows into typed records.

Generated context is stored as ordinary chat rows flagged by event and owning
human-message id. This module validates those rows before replay or rendering.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any
from uuid import UUID

from app.chat.context.current_pdf import CurrentPdfContext
from app.chat.context.events.registry import (
    context_event_order,
    is_context_event,
    parse_generated_context_record,
)
from app.chat.context.generated_context_event_types import ContextEvent
from app.chat.context.generated_metadata import GeneratedContextMetadata
from app.chat.context.project_document_context_types import ProjectDocumentContextEvent
from app.chat.context.parse_errors import GeneratedContextMetadataParseError
from app.chat.context.selection_types import SelectionInputs
from app.chat.enums import ChatMessageRole
from app.statement_index.types import MentionedStatementContext

if TYPE_CHECKING:
    from app.chat.models import ChatMessage


class GeneratedContextInvariantError(ValueError):
    """Raised when a persisted generated-context row violates runtime invariants."""


@dataclass(frozen=True, slots=True)
class GeneratedContextRecord:
    """Base projection of a generated context row attached to one human message."""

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
        try:
            return parse_generated_context_record(event, human_message_id, payload)
        except GeneratedContextMetadataParseError as exc:
            raise _invariant_error(
                message,
                f"generated context metadata is malformed for event {event!r}",
            ) from exc


@dataclass(frozen=True, slots=True)
class ActiveSelectionsGeneratedContext(GeneratedContextRecord):
    selections: SelectionInputs


@dataclass(frozen=True, slots=True)
class ReadingPositionGeneratedContext(GeneratedContextRecord):
    current_pdf: CurrentPdfContext


@dataclass(frozen=True, slots=True)
class ProjectDocumentGeneratedContext(GeneratedContextRecord):
    project_document_events: tuple[ProjectDocumentContextEvent, ...]


@dataclass(frozen=True, slots=True)
class MentionedStatementsGeneratedContext(GeneratedContextRecord):
    mentioned_statements: tuple[MentionedStatementContext, ...]


def required_generated_context_record_from_message(
    message: "ChatMessage",
) -> GeneratedContextRecord:
    record = GeneratedContextRecord.from_message(message)
    if record is None:
        raise _invariant_error(message, "expected generated context row")
    return record


def generated_context_record_order_key(
    record: GeneratedContextRecord,
    *,
    message_id: object,
) -> tuple[int, str]:
    """Order same-turn context rows by event policy, then row id for stability."""
    return (context_event_order(record.event), str(message_id))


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


def _invariant_error(
    message: "ChatMessage", reason: str
) -> GeneratedContextInvariantError:
    return GeneratedContextInvariantError(
        f"Malformed generated context message {getattr(message, 'id', None)}: {reason}."
    )
