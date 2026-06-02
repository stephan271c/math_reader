from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, cast
from uuid import UUID

from app.chat.agent.model_document_status import model_document_status
from app.chat.agent.types import (
    ChatMessageMetadata,
    CurrentPdfPageContext,
    ProjectDocumentContextEvent,
    ProjectDocumentContextItem,
    ProjectDocumentSnapshotContext,
    SelectionInput,
)
from app.chat.enums import ChatMessageRole

if TYPE_CHECKING:
    from app.chat.models import ChatMessage

ContextEvent = Literal[
    "active_selection",
    "reading_position",
    "project_document_added",
    "project_document_changed",
    "mentioned_statements",
]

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
        if self.event not in {
            "project_document_added",
            "project_document_changed",
        }:
            return None
        snapshot = self.project_document_snapshot()
        item = _coerce_project_document_context_item(
            self.payload.get("project_document"),
            snapshot=snapshot,
        )
        if item is None or snapshot is None:
            return None
        return {
            "item": cast(ProjectDocumentContextItem, item),
            "snapshot": cast(ProjectDocumentSnapshotContext, snapshot),
        }

    def project_document_snapshot(self) -> dict[str, Any] | None:
        return _coerce_project_document_snapshot(
            self.payload.get("project_document_snapshot")
        )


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


def _coerce_project_document_snapshot(value: object) -> dict[str, Any] | None:
    if not isinstance(value, dict) or not isinstance(value.get("id"), str):
        return None
    snapshot: dict[str, Any] = {"id": value["id"]}
    for key in ("title", "status"):
        candidate = value.get(key)
        if isinstance(candidate, str):
            snapshot[key] = candidate
    for key in (
        "checksum_sha256",
        "source_pdf_sha256",
        "ocr_markdown_sha256",
        "ocr_blocks_sha256",
    ):
        candidate = value.get(key)
        if isinstance(candidate, str) or candidate is None:
            snapshot[key] = candidate
    return snapshot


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
