from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, cast
from uuid import UUID

from app.chat.context.types import CurrentPdfPageContext
from app.chat.context.message_metadata_types import ChatMessageMetadata
from app.chat.context.model_document_status import model_document_status
from app.chat.context.project_document_context_types import (
    ProjectDocumentContextEvent,
    ProjectDocumentContextItem,
    ProjectDocumentSnapshotContext,
)
from app.chat.enums import ChatMessageRole
from app.chat.context.selection_types import SelectionInput
from app.projects.repository import coerce_project_document_snapshot_metadata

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
        selection = self.payload.get("selection")
        return cast(SelectionInput, selection) if isinstance(selection, dict) else None

    def current_pdf(self) -> CurrentPdfRecordContext | None:
        if self.event != "reading_position":
            return None
        reading_position = self.payload.get("reading_position")
        if not isinstance(reading_position, dict):
            return None
        name = reading_position.get("current_pdf_name")
        document_id = reading_position.get("document_id")
        return CurrentPdfRecordContext(
            name=name if isinstance(name, str) else None,
            document_id=document_id if isinstance(document_id, str) else None,
            page=self.current_pdf_page(),
        )

    def current_pdf_page(self) -> CurrentPdfPageContext | None:
        page = self.payload.get("current_pdf_page")
        if not isinstance(page, dict):
            return None
        document_id = page.get("document_id")
        page_index = page.get("page_index")
        page_number = page.get("page_number")
        if (
            not isinstance(document_id, str)
            or not isinstance(page_index, int)
            or not isinstance(page_number, int)
        ):
            return None
        result: CurrentPdfPageContext = {
            "document_id": document_id,
            "page_index": page_index,
            "page_number": page_number,
        }
        for key in (
            "markdown_start_line",
            "markdown_end_line",
            "mapping_method",
            "confidence",
        ):
            value = page.get(key)
            if value is not None:
                result[key] = value
        return result

    def project_document_event(self) -> ProjectDocumentContextEvent | None:
        events = self.project_document_events()
        return events[0] if events else None

    def project_document_events(self) -> tuple[ProjectDocumentContextEvent, ...]:
        if self.event not in {
            "project_document_added",
            "project_document_changed",
        }:
            return ()

        raw_items = self.payload.get("project_documents")
        if isinstance(raw_items, list):
            raw_snapshots = self.payload.get("project_document_snapshots")
            if not isinstance(raw_snapshots, list):
                return ()
            events: list[ProjectDocumentContextEvent] = []
            for raw_item, raw_snapshot in zip(raw_items, raw_snapshots, strict=False):
                snapshot = coerce_project_document_snapshot_metadata(raw_snapshot)
                item = _coerce_project_document_context_item(
                    raw_item,
                    snapshot=snapshot,
                )
                if item is None or snapshot is None:
                    continue
                events.append(
                    {
                        "item": cast(ProjectDocumentContextItem, item),
                        "snapshot": cast(ProjectDocumentSnapshotContext, snapshot),
                    }
                )
            return tuple(events)

        snapshot = self.project_document_snapshot()
        item = _coerce_project_document_context_item(
            self.payload.get("project_document"),
            snapshot=snapshot,
        )
        if item is None or snapshot is None:
            return ()
        return (
            {
                "item": cast(ProjectDocumentContextItem, item),
                "snapshot": cast(ProjectDocumentSnapshotContext, snapshot),
            },
        )

    def project_document_snapshot(self) -> dict[str, Any] | None:
        snapshots = self.project_document_snapshots()
        return snapshots[0] if snapshots else None

    def project_document_snapshots(self) -> tuple[dict[str, Any], ...]:
        raw_snapshots = self.payload.get("project_document_snapshots")
        if isinstance(raw_snapshots, list):
            snapshots = [
                snapshot
                for raw_snapshot in raw_snapshots
                if (snapshot := coerce_project_document_snapshot_metadata(raw_snapshot))
                is not None
            ]
            return tuple(snapshots)

        snapshot = self._legacy_project_document_snapshot()
        return (snapshot,) if snapshot is not None else ()

    def _legacy_project_document_snapshot(self) -> dict[str, Any] | None:
        return coerce_project_document_snapshot_metadata(
            self.payload.get("project_document_snapshot")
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


def _coerce_project_document_context_item(
    value: object,
    *,
    snapshot: dict[str, Any] | None,
) -> dict[str, Any] | None:
    if not isinstance(value, dict) or not isinstance(value.get("id"), str):
        return None
    item: dict[str, Any] = {"id": value["id"]}
    title = value.get("title")
    if isinstance(title, str):
        item["title"] = title
    status = value.get("status")
    item["status"] = model_document_status(
        status if isinstance(status, str) else None,
        has_ocr_markdown=bool(
            snapshot and isinstance(snapshot.get("ocr_markdown_sha256"), str)
        ),
    )
    return item
