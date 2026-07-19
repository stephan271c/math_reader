"""Typed project-document context payloads stored in chat metadata."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Self, TypedDict

from app.chat.context.model_document_status import (
    ModelDocumentStatus,
    is_model_document_status,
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
    snapshot: ProjectDocumentSnapshotMetadata
    model_status: ModelDocumentStatus


@dataclass(frozen=True, slots=True)
class ProjectDocumentContextEvent:
    """One source snapshot plus its historically captured model status."""

    snapshot: ProjectDocumentSnapshot
    model_status: ModelDocumentStatus

    @classmethod
    def from_metadata(cls, raw_event: object) -> Self:
        """Mechanically hydrate one canonical stored document event."""

        if not isinstance(raw_event, Mapping):
            raise TypeError("project document event metadata must be an object")
        if frozenset(raw_event) != {"snapshot", "model_status"}:
            raise TypeError("project document event must have exact canonical keys")
        model_status = raw_event["model_status"]
        if not is_model_document_status(model_status):
            raise TypeError("project document event model status is undecodable")
        snapshot = ProjectDocumentSnapshot.from_metadata(raw_event["snapshot"])
        if snapshot is None:
            raise TypeError(
                "project document event snapshot is mechanically undecodable"
            )
        return cls(
            snapshot=snapshot,
            model_status=model_status,
        )

    def to_metadata(self) -> ProjectDocumentContextEventMetadata:
        return {
            "snapshot": self.snapshot.to_metadata(),
            "model_status": self.model_status,
        }


class ProjectDocumentsContext(TypedDict):
    """Transient bounded project-document projection rendered into the prompt."""

    total_count: int
    rendered_count: int
    truncated: bool
    items: list[ProjectDocumentContextItem]
