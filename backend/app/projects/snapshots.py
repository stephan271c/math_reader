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

PROJECT_DOCUMENT_SNAPSHOT_DIGEST_KEYS = (
    "checksum_sha256",
    "source_pdf_sha256",
    "ocr_markdown_sha256",
    "ocr_blocks_sha256",
)


class ProjectDocumentSnapshotMetadata(TypedDict):
    id: str
    title: str
    status: str
    checksum_sha256: str | None
    source_pdf_sha256: str | None
    ocr_markdown_sha256: str | None
    ocr_blocks_sha256: str | None


@dataclass(frozen=True, slots=True)
class ProjectDocumentSnapshot:
    id: str
    title: str
    status: str
    checksum_sha256: str | None
    source_pdf_sha256: str | None
    ocr_markdown_sha256: str | None
    ocr_blocks_sha256: str | None

    @property
    def has_ocr(self) -> bool:
        return bool(self.ocr_markdown_sha256) or self.status in OCR_READY_STATUSES

    @classmethod
    def from_metadata(
        cls,
        raw_snapshot: object,
    ) -> "ProjectDocumentSnapshot | None":
        if not isinstance(raw_snapshot, Mapping):
            return None
        document_id = raw_snapshot.get("id")
        title = raw_snapshot.get("title")
        status = raw_snapshot.get("status")
        if (
            not isinstance(document_id, str)
            or not isinstance(title, str)
            or not isinstance(status, str)
        ):
            return None

        digests: dict[str, str | None] = {}
        for key in PROJECT_DOCUMENT_SNAPSHOT_DIGEST_KEYS:
            if key not in raw_snapshot:
                return None
            digest = raw_snapshot.get(key)
            if digest is not None and not isinstance(digest, str):
                return None
            digests[key] = digest

        return cls(
            id=document_id,
            title=title,
            status=status,
            checksum_sha256=digests["checksum_sha256"],
            source_pdf_sha256=digests["source_pdf_sha256"],
            ocr_markdown_sha256=digests["ocr_markdown_sha256"],
            ocr_blocks_sha256=digests["ocr_blocks_sha256"],
        )

    def to_metadata(self) -> ProjectDocumentSnapshotMetadata:
        return {
            "id": self.id,
            "title": self.title,
            "status": self.status,
            "checksum_sha256": self.checksum_sha256,
            "source_pdf_sha256": self.source_pdf_sha256,
            "ocr_markdown_sha256": self.ocr_markdown_sha256,
            "ocr_blocks_sha256": self.ocr_blocks_sha256,
        }

    def changed_from(self, previous: "ProjectDocumentSnapshot") -> bool:
        return self.to_metadata() != previous.to_metadata()


def project_document_snapshots_from_metadata(
    value: object,
) -> list[ProjectDocumentSnapshot] | None:
    if not isinstance(value, list):
        return None
    snapshots: list[ProjectDocumentSnapshot] = []
    for raw_snapshot in value:
        snapshot = ProjectDocumentSnapshot.from_metadata(raw_snapshot)
        if snapshot is None:
            return None
        snapshots.append(snapshot)
    return snapshots
