from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast
from uuid import UUID

from app.chat.context.generated_context_events import (
    CONTEXT_EVENT_ORDER,
    ContextEvent,
)
from app.chat.context.generated_metadata import (
    GeneratedContextMetadata,
    generated_context_metadata_from_persisted,
)
from app.chat.context.project_document_context_types import (
    ProjectDocumentContextEvent,
    project_document_context_event_from_metadata,
)
from app.chat.enums import ChatMessageRole
from app.chat.context.selection_types import SelectionInput
from app.chat.context.types import CurrentPdfPageContext
from app.projects.snapshots import ProjectDocumentSnapshot

if TYPE_CHECKING:
    from app.chat.models import ChatMessage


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

    def to_generated_context_metadata(self) -> GeneratedContextMetadata | None:
        if self.event not in CONTEXT_EVENT_ORDER:
            return None
        return generated_context_metadata_from_persisted(
            cast(ContextEvent, self.event),
            self.payload,
        )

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
        metadata = self.to_generated_context_metadata()
        if metadata is None or "selection" not in metadata:
            return None
        return metadata["selection"]

    def current_pdf(self) -> CurrentPdfRecordContext | None:
        if self.event != "reading_position":
            return None
        metadata = self.to_generated_context_metadata()
        if metadata is None or "reading_position" not in metadata:
            return None
        reading_position_metadata = metadata["reading_position"]
        return CurrentPdfRecordContext(
            name=reading_position_metadata["current_pdf_name"],
            document_id=reading_position_metadata["document_id"],
            page=metadata["current_pdf_page"],
        )

    def current_pdf_page(self) -> CurrentPdfPageContext | None:
        if self.event != "reading_position":
            return None
        metadata = self.to_generated_context_metadata()
        if metadata is None or "current_pdf_page" not in metadata:
            return None
        return metadata["current_pdf_page"]

    def project_document_event(self) -> ProjectDocumentContextEvent | None:
        events = self.project_document_events()
        return events[0] if events else None

    def project_document_events(self) -> tuple[ProjectDocumentContextEvent, ...]:
        if self.event not in {
            "project_document_added",
            "project_document_changed",
        }:
            return ()

        metadata = self.to_generated_context_metadata()
        if metadata is None or "project_document_events" not in metadata:
            return ()
        events: list[ProjectDocumentContextEvent] = []
        for raw_event in metadata["project_document_events"]:
            event = project_document_context_event_from_metadata(raw_event)
            if event is not None:
                events.append(event)
        return tuple(events)

    def project_document_snapshot(self) -> ProjectDocumentSnapshot | None:
        snapshots = self.project_document_snapshots()
        return snapshots[0] if snapshots else None

    def project_document_snapshots(self) -> tuple[ProjectDocumentSnapshot, ...]:
        return tuple(event.snapshot for event in self.project_document_events())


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
