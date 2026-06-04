from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, TypedDict, cast

from app.chat.context.model_document_status import (
    ModelDocumentStatus,
    model_document_status,
)

PROJECT_DOCUMENT_SNAPSHOT_DIGEST_KEYS = (
    "checksum_sha256",
    "source_pdf_sha256",
    "ocr_markdown_sha256",
    "ocr_blocks_sha256",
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


class ProjectDocumentSnapshotContext(TypedDict):
    id: str
    title: str
    status: str
    checksum_sha256: str | None
    source_pdf_sha256: str | None
    ocr_markdown_sha256: str | None
    ocr_blocks_sha256: str | None


class ProjectDocumentContextEventMetadata(TypedDict):
    item: ProjectDocumentContextItem
    snapshot: ProjectDocumentSnapshotContext


@dataclass(frozen=True, slots=True)
class ProjectDocumentContextEvent:
    item: ProjectDocumentContextItem
    snapshot: ProjectDocumentSnapshotContext

    def to_metadata(self) -> ProjectDocumentContextEventMetadata:
        return {
            "item": dict(self.item),
            "snapshot": dict(self.snapshot),
        }


class ProjectDocumentsContext(TypedDict):
    total_count: int
    rendered_count: int
    truncated: bool
    items: list[ProjectDocumentContextItem]


def project_document_context_item_from_metadata(
    value: object,
    *,
    snapshot: ProjectDocumentSnapshotContext | None,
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
    has_ocr_markdown = snapshot is not None and isinstance(
        snapshot["ocr_markdown_sha256"], str
    )
    return {
        "id": document_id,
        "title": title,
        "status": model_document_status(
            status,
            has_ocr_markdown=has_ocr_markdown,
        ),
        "is_current": is_current,
    }


def project_document_snapshot_context_from_metadata(
    value: object,
) -> ProjectDocumentSnapshotContext | None:
    if not isinstance(value, Mapping):
        return None
    document_id = value.get("id")
    title = value.get("title")
    status = value.get("status")
    if (
        not isinstance(document_id, str)
        or not isinstance(title, str)
        or not isinstance(status, str)
    ):
        return None
    snapshot: dict[str, Any] = {
        "id": document_id,
        "title": title,
        "status": status,
    }
    for key in PROJECT_DOCUMENT_SNAPSHOT_DIGEST_KEYS:
        if key not in value:
            return None
        digest = value.get(key)
        if digest is not None and not isinstance(digest, str):
            return None
        snapshot[key] = digest
    return cast(ProjectDocumentSnapshotContext, snapshot)


def project_document_context_event_from_metadata(
    value: object,
) -> ProjectDocumentContextEvent | None:
    if not isinstance(value, Mapping):
        return None
    snapshot = project_document_snapshot_context_from_metadata(value.get("snapshot"))
    item = project_document_context_item_from_metadata(
        value.get("item"),
        snapshot=snapshot,
    )
    if item is None or snapshot is None:
        return None
    return ProjectDocumentContextEvent(item=item, snapshot=snapshot)
