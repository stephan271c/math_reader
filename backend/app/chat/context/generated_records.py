from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, cast
from uuid import UUID

from app.chat.context.generated_metadata import (
    coerce_current_pdf_page_context,
    coerce_project_document_context_event,
    coerce_reading_position_metadata,
    coerce_selection_input,
)
from app.chat.context.message_metadata_types import ChatMessageMetadata
from app.chat.context.project_document_context_types import (
    ProjectDocumentContextEvent,
)
from app.chat.enums import ChatMessageRole
from app.chat.context.selection_types import SelectionInput
from app.chat.context.types import CurrentPdfPageContext

if TYPE_CHECKING:
    from app.chat.models import ChatMessage

ContextEvent = Literal[
    "active_selection",
    "reading_position",
    "project_document_added",
    "project_document_changed",
    "mentioned_statements",
]

CONTEXT_EVENT_ORDER: dict[str, int] = {
    "project_document_added": 0,
    "project_document_changed": 1,
    "reading_position": 2,
    "mentioned_statements": 3,
    "active_selection": 4,
}

_CONTEXT_IDENTITY_KEYS = frozenset(
    ("generated_context", "context_event", "human_message_id")
)


@dataclass(frozen=True, slots=True)
class CurrentPdfRecordContext:
    name: str | None = None
    document_id: str | None = None
    page: CurrentPdfPageContext | None = None


@dataclass(frozen=True, slots=True)
class GeneratedContextRecord:
    event: str | None
    human_message_id: UUID | None
    payload: dict[str, Any]

    @classmethod
    def from_message(cls, message: "ChatMessage") -> "GeneratedContextRecord | None":
        if message.role != ChatMessageRole.context:
            return None
        if getattr(message, "is_generated_context", False) is not True:
            return None

        return cls(
            event=_projected_event(message),
            human_message_id=_projected_human_message_id(message),
            payload=_message_metadata(message),
        )

    def to_message_metadata(self) -> ChatMessageMetadata:
        metadata = {
            key: value
            for key, value in self.payload.items()
            if key not in _CONTEXT_IDENTITY_KEYS
        }
        return cast(ChatMessageMetadata, metadata)

    def projected_columns(self) -> dict[str, object | None]:
        return {
            "is_generated_context": True,
            "context_event": self.event,
            "context_human_message_id": self.human_message_id,
        }

    def human_message_id_str(self) -> str | None:
        if self.human_message_id is None:
            return None
        return str(self.human_message_id)

    def active_selection(self) -> SelectionInput | None:
        if self.event != "active_selection":
            return None
        return coerce_selection_input(self.payload.get("selection"))

    def current_pdf(self) -> CurrentPdfRecordContext | None:
        if self.event != "reading_position":
            return None
        reading_position = self.payload.get("reading_position")
        reading_position_metadata = coerce_reading_position_metadata(reading_position)
        if reading_position_metadata is None:
            return None
        return CurrentPdfRecordContext(
            name=reading_position_metadata["current_pdf_name"],
            document_id=reading_position_metadata["document_id"],
            page=self.current_pdf_page(),
        )

    def current_pdf_page(self) -> CurrentPdfPageContext | None:
        return coerce_current_pdf_page_context(self.payload.get("current_pdf_page"))

    def project_document_event(self) -> ProjectDocumentContextEvent | None:
        events = self.project_document_events()
        return events[0] if events else None

    def project_document_events(self) -> tuple[ProjectDocumentContextEvent, ...]:
        if self.event not in {
            "project_document_added",
            "project_document_changed",
        }:
            return ()

        raw_events = self.payload.get("project_document_events")
        if not isinstance(raw_events, list):
            return ()
        return tuple(
            event
            for raw_event in raw_events
            if (event := coerce_project_document_context_event(raw_event)) is not None
        )

    def project_document_snapshot(self) -> dict[str, Any] | None:
        snapshots = self.project_document_snapshots()
        return snapshots[0] if snapshots else None

    def project_document_snapshots(self) -> tuple[dict[str, Any], ...]:
        return tuple(
            cast(dict[str, Any], event.snapshot)
            for event in self.project_document_events()
        )


def generated_context_human_message_id(message: "ChatMessage") -> str | None:
    record = GeneratedContextRecord.from_message(message)
    return record.human_message_id_str() if record is not None else None


def is_generated_context_message(message: "ChatMessage") -> bool:
    return GeneratedContextRecord.from_message(message) is not None


def context_event(message: "ChatMessage") -> str | None:
    record = GeneratedContextRecord.from_message(message)
    return record.event if record is not None else None


def current_pdf_record_from_context_message(
    message: "ChatMessage",
) -> CurrentPdfRecordContext | None:
    record = GeneratedContextRecord.from_message(message)
    return record.current_pdf() if record is not None else None


def current_pdf_page_from_context_message(
    message: "ChatMessage",
) -> CurrentPdfPageContext | None:
    record = GeneratedContextRecord.from_message(message)
    return record.current_pdf_page() if record is not None else None


def generated_context_record_sort_key(message: "ChatMessage") -> tuple[int, str]:
    event = context_event(message)
    return (CONTEXT_EVENT_ORDER.get(event or "", 100), str(message.id))


def _message_metadata(message: "ChatMessage") -> dict[str, Any]:
    metadata = message.metadata_json
    return dict(metadata) if isinstance(metadata, dict) else {}


def _projected_event(message: "ChatMessage") -> str | None:
    event = getattr(message, "context_event", None)
    return event if isinstance(event, str) else None


def _projected_human_message_id(message: "ChatMessage") -> UUID | None:
    return _parse_uuid(getattr(message, "context_human_message_id", None))


def _parse_uuid(value: object) -> UUID | None:
    if isinstance(value, UUID):
        return value
    if value is None:
        return None
    try:
        return UUID(str(value))
    except (TypeError, ValueError):
        return None
