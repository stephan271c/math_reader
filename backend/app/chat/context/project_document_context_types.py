"""Typed project-document context payloads stored in chat metadata."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TypedDict

from app.chat.context.metadata_coercion import is_strict_int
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
    """Generated-context event pairing model-facing item metadata with a snapshot."""

    item: ProjectDocumentContextItem
    snapshot: ProjectDocumentSnapshot

    def to_metadata(self) -> ProjectDocumentContextEventMetadata:
        return {
            "item": _project_document_context_item_metadata(self.item),
            "snapshot": self.snapshot.to_metadata(),
        }


class ProjectDocumentsContext(TypedDict):
    """Bounded project-document list persisted in context baseline metadata."""

    total_count: int
    rendered_count: int
    truncated: bool
    items: list[ProjectDocumentContextItem]


def project_documents_context_from_metadata(
    raw_project_documents: object,
) -> ProjectDocumentsContext | None:
    """Parse the baseline document list atomically from stored metadata."""
    if not isinstance(raw_project_documents, Mapping):
        return None
    total_count = raw_project_documents.get("total_count")
    rendered_count = raw_project_documents.get("rendered_count")
    truncated = raw_project_documents.get("truncated")
    raw_items = raw_project_documents.get("items")
    if (
        not is_strict_int(total_count)
        or not is_strict_int(rendered_count)
        or not isinstance(truncated, bool)
        or not isinstance(raw_items, list)
    ):
        return None

    items: list[ProjectDocumentContextItem] = []
    for raw_item in raw_items:
        item = project_document_context_item_from_metadata(raw_item, snapshot=None)
        if item is None:
            return None
        items.append(item)

    return {
        "total_count": total_count,
        "rendered_count": rendered_count,
        "truncated": truncated,
        "items": items,
    }


def project_document_context_item_from_metadata(
    raw_item: object,
    *,
    snapshot: ProjectDocumentSnapshot | None,
) -> ProjectDocumentContextItem | None:
    if not isinstance(raw_item, Mapping):
        return None
    document_id = raw_item.get("id")
    title = raw_item.get("title")
    status = raw_item.get("status")
    is_current = raw_item.get("is_current")
    if (
        not isinstance(document_id, str)
        or not isinstance(title, str)
        or not isinstance(status, str)
        or not isinstance(is_current, bool)
    ):
        return None
    # Recalculate model-visible status from the snapshot so older simplified
    # statuses stay comparable with current pipeline statuses.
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


def project_document_context_event_from_metadata(
    raw_event: object,
) -> ProjectDocumentContextEvent | None:
    if not isinstance(raw_event, Mapping):
        return None
    snapshot = ProjectDocumentSnapshot.from_metadata(raw_event.get("snapshot"))
    if snapshot is None:
        return None
    item = project_document_context_item_from_metadata(
        raw_event.get("item"),
        snapshot=snapshot,
    )
    if item is None:
        return None
    return ProjectDocumentContextEvent(item=item, snapshot=snapshot)


def _project_document_context_item_metadata(
    item: ProjectDocumentContextItem,
) -> ProjectDocumentContextItem:
    return {
        "id": item["id"],
        "title": item["title"],
        "status": item["status"],
        "is_current": item["is_current"],
    }
