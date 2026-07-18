"""Typed project-document context payloads stored in chat metadata."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Self, TypedDict, cast

from app.chat.context.model_document_status import ModelDocumentStatus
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
class ProjectDocumentContextItemSnapshot:
    """Immutable model-facing document facts captured for one context event."""

    id: str
    title: str
    status: ModelDocumentStatus
    is_current: bool

    @classmethod
    def from_context_item(cls, item: ProjectDocumentContextItem) -> Self:
        """Take ownership of a mutable project-document item DTO."""

        return cls(
            id=item["id"],
            title=item["title"],
            status=item["status"],
            is_current=item["is_current"],
        )

    def to_metadata(self) -> ProjectDocumentContextItem:
        return {
            "id": self.id,
            "title": self.title,
            "status": self.status,
            "is_current": self.is_current,
        }


@dataclass(frozen=True, slots=True)
class ProjectDocumentContextEvent:
    """Generated-context event pairing model-facing item metadata with a snapshot."""

    item: ProjectDocumentContextItemSnapshot
    snapshot: ProjectDocumentSnapshot

    @classmethod
    def from_context_item(
        cls,
        *,
        item: ProjectDocumentContextItem,
        snapshot: ProjectDocumentSnapshot,
    ) -> Self:
        """Capture one mutable model-facing item with its immutable snapshot."""

        return cls(
            item=ProjectDocumentContextItemSnapshot.from_context_item(item),
            snapshot=snapshot,
        )

    @classmethod
    def from_metadata(cls, raw_event: object) -> Self:
        """Mechanically hydrate one canonical stored document event."""

        if not isinstance(raw_event, Mapping):
            raise TypeError("project document event metadata must be an object")
        raw_item = raw_event["item"]
        if not isinstance(raw_item, Mapping):
            raise TypeError("project document event item must be an object")
        document_id = raw_item["id"]
        title = raw_item["title"]
        status = raw_item["status"]
        is_current = raw_item["is_current"]
        if (
            not isinstance(document_id, str)
            or not isinstance(title, str)
            or status
            not in {
                "no_ocr_markdown",
                "ocr_markdown_no_rag_chunks",
                "fully_indexed",
            }
            or not isinstance(is_current, bool)
        ):
            raise TypeError("project document event item is mechanically undecodable")
        snapshot = ProjectDocumentSnapshot.from_metadata(raw_event["snapshot"])
        if snapshot is None:
            raise TypeError(
                "project document event snapshot is mechanically undecodable"
            )
        return cls(
            item=ProjectDocumentContextItemSnapshot(
                id=document_id,
                title=title,
                status=cast(ModelDocumentStatus, status),
                is_current=is_current,
            ),
            snapshot=snapshot,
        )

    def to_metadata(self) -> ProjectDocumentContextEventMetadata:
        return {
            "item": self.item.to_metadata(),
            "snapshot": self.snapshot.to_metadata(),
        }


class ProjectDocumentsContext(TypedDict):
    """Bounded project-document list persisted in context baseline metadata."""

    total_count: int
    rendered_count: int
    truncated: bool
    items: list[ProjectDocumentContextItem]
