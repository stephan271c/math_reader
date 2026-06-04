from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TypedDict

from app.chat.context.model_document_status import (
    ModelDocumentStatus,
    model_document_status,
)
from app.projects.snapshots import (
    ProjectDocumentSnapshot,
    ProjectDocumentSnapshotMetadata,
)


@dataclass(slots=True)
class DocumentSummary:
    id: str
    title: str
    status: ModelDocumentStatus


class ProjectDocumentContextItem(TypedDict):
    id: str
    title: str
    status: ModelDocumentStatus
    is_current: bool


class ProjectDocumentContextEventMetadata(TypedDict):
    item: ProjectDocumentContextItem
    snapshot: ProjectDocumentSnapshotMetadata


@dataclass(frozen=True, slots=True)
class ProjectDocumentContextEvent:
    item: ProjectDocumentContextItem
    snapshot: ProjectDocumentSnapshot

    def to_metadata(self) -> ProjectDocumentContextEventMetadata:
        return {
            "item": dict(self.item),
            "snapshot": self.snapshot.to_metadata(),
        }


class ProjectDocumentsContext(TypedDict):
    total_count: int
    rendered_count: int
    truncated: bool
    items: list[ProjectDocumentContextItem]


def project_document_context_item_from_metadata(
    value: object,
    *,
    snapshot: ProjectDocumentSnapshot | None,
) -> ProjectDocumentContextItem | None:
    if not isinstance(value, Mapping):
        return None
    document_id = value.get("id")
    title = value.get("title")
    status = value.get("status")
    is_current = value.get("is_current")
    if (
        not isinstance(document_id, str)
        or not isinstance(title, str)
        or not isinstance(status, str)
        or not isinstance(is_current, bool)
    ):
        return None
    has_ocr_markdown = snapshot is not None and bool(snapshot.ocr_markdown_sha256)
    return {
        "id": document_id,
        "title": title,
        "status": model_document_status(
            status,
            has_ocr_markdown=has_ocr_markdown,
        ),
        "is_current": is_current,
    }


def project_document_snapshot_from_metadata(
    value: object,
) -> ProjectDocumentSnapshot | None:
    return ProjectDocumentSnapshot.from_metadata(value)


def project_document_context_event_from_metadata(
    value: object,
) -> ProjectDocumentContextEvent | None:
    if not isinstance(value, Mapping):
        return None
    snapshot = project_document_snapshot_from_metadata(value.get("snapshot"))
    item = project_document_context_item_from_metadata(
        value.get("item"),
        snapshot=snapshot,
    )
    if item is None or snapshot is None:
        return None
    return ProjectDocumentContextEvent(item=item, snapshot=snapshot)
