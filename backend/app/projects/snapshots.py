"""Project document snapshots stored in chat context metadata.

Snapshots preserve pipeline-owned revisions rather than copying artifact
fingerprints into chat metadata.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TypedDict

OCR_READY_STATUSES = {
    "ocr_ready",
    "statements_pending",
    "statements_ready",
    "indexing_pending",
    "chunks_pending",
    "indexed",
    "indexing_failed",
    "statement_failed",
}

PROJECT_DOCUMENT_SNAPSHOT_KEYS = frozenset(
    (
        "id",
        "title",
        "original_filename",
        "status",
        "pipeline_generation_id",
        "ocr_revision",
    )
)


class ProjectDocumentSnapshotMetadata(TypedDict):
    """Stable metadata shape persisted in chat baselines and context events."""

    id: str
    title: str
    original_filename: str
    status: str
    pipeline_generation_id: str
    ocr_revision: int


@dataclass(frozen=True, slots=True)
class ProjectDocumentSnapshot:
    """Immutable app-owned projection of a project document's chat-visible state."""

    id: str
    title: str
    original_filename: str
    status: str
    pipeline_generation_id: str
    ocr_revision: int

    @property
    def has_ocr(self) -> bool:
        """Return whether chat context should treat the document as OCR-ready."""
        return self.ocr_revision > 0 or self.status in OCR_READY_STATUSES

    @classmethod
    def from_metadata(
        cls,
        raw_snapshot: object,
    ) -> "ProjectDocumentSnapshot | None":
        """Parse stored snapshot metadata, rejecting malformed required fields."""
        if (
            not isinstance(raw_snapshot, Mapping)
            or frozenset(raw_snapshot) != PROJECT_DOCUMENT_SNAPSHOT_KEYS
        ):
            return None
        document_id = raw_snapshot.get("id")
        title = raw_snapshot.get("title")
        original_filename = raw_snapshot.get("original_filename")
        status = raw_snapshot.get("status")
        if (
            not isinstance(document_id, str)
            or not isinstance(title, str)
            or not isinstance(original_filename, str)
            or not isinstance(status, str)
        ):
            return None

        pipeline_generation_id = raw_snapshot.get("pipeline_generation_id")
        ocr_revision = raw_snapshot.get("ocr_revision")
        if not isinstance(pipeline_generation_id, str) or (
            type(ocr_revision) is not int or ocr_revision < 0
        ):
            return None

        return cls(
            id=document_id,
            title=title,
            original_filename=original_filename,
            status=status,
            pipeline_generation_id=pipeline_generation_id,
            ocr_revision=ocr_revision,
        )

    def to_metadata(self) -> ProjectDocumentSnapshotMetadata:
        """Serialize only stable fields; derived OCR readiness is recalculated."""
        return {
            "id": self.id,
            "title": self.title,
            "original_filename": self.original_filename,
            "status": self.status,
            "pipeline_generation_id": self.pipeline_generation_id,
            "ocr_revision": self.ocr_revision,
        }

    def changed_from(self, previous: "ProjectDocumentSnapshot") -> bool:
        return self.to_metadata() != previous.to_metadata()
