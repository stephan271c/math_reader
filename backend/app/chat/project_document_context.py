from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol, cast
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.chat.context_types import PdfChatContextBaseline
from app.chat.generated_context_records import GeneratedContextRecord
from app.chat.model_document_status import model_document_status
from app.chat.project_document_context_types import (
    ProjectDocumentContextEvent,
    ProjectDocumentContextItem,
    ProjectDocumentSnapshotContext,
    ProjectDocumentsContext,
)
from app.chat.models import ChatMessage
from app.projects.repository import (
    PROJECT_DOCUMENT_SNAPSHOT_COMPARISON_KEYS,
    ProjectDocumentSnapshot,
    coerce_project_document_snapshot_metadata,
)

MAX_PROJECT_DOCUMENT_ENTRIES = 500
MAX_PROJECT_DOCUMENT_CONTEXT_CHARS = 4000


class ProjectDocumentLoader(Protocol):
    session: AsyncSession

    async def list(self) -> list[ProjectDocumentSnapshot]: ...


def build_project_documents_context(
    *,
    documents: list[ProjectDocumentSnapshot],
    current_document_id: str | None,
) -> ProjectDocumentsContext:
    from app.chat.context_rendering import render_project_documents_context

    items = [
        build_project_document_context_item(
            document, current_document_id=current_document_id
        )
        for document in _ordered_documents(
            documents,
            current_document_id=current_document_id,
        )
    ]

    rendered_items: list[ProjectDocumentContextItem] = []
    truncated = len(items) > MAX_PROJECT_DOCUMENT_ENTRIES
    for item in items[:MAX_PROJECT_DOCUMENT_ENTRIES]:
        candidate = {
            "total_count": len(items),
            "rendered_count": len(rendered_items) + 1,
            "truncated": truncated or len(rendered_items) + 1 < len(items),
            "items": [*rendered_items, item],
        }
        rendered = render_project_documents_context(candidate)
        if (
            rendered is not None
            and len(rendered) > MAX_PROJECT_DOCUMENT_CONTEXT_CHARS
            and rendered_items
        ):
            truncated = True
            break
        rendered_items.append(item)

    return {
        "total_count": len(items),
        "rendered_count": len(rendered_items),
        "truncated": truncated or len(rendered_items) < len(items),
        "items": rendered_items,
    }


def build_project_document_context_item(
    document: ProjectDocumentSnapshot,
    *,
    current_document_id: str | None,
) -> ProjectDocumentContextItem:
    return {
        "id": document.id,
        "title": document.title,
        "status": model_document_status(
            document.status,
            has_ocr_markdown=bool(document.ocr_markdown_sha256),
        ),
        "is_current": bool(current_document_id and document.id == current_document_id),
    }


async def project_documents_added(
    *,
    baseline: PdfChatContextBaseline,
    messages: Sequence[ChatMessage],
    human_message_id: UUID,
    document_loader: ProjectDocumentLoader,
) -> tuple[ProjectDocumentContextEvent, ...]:
    known_snapshots = _latest_project_document_snapshots(
        baseline=baseline,
        messages=messages,
        exclude_human_id=human_message_id,
    )
    documents = await document_loader.list()
    drafts: list[ProjectDocumentContextEvent] = []
    for document in documents:
        if document.id in known_snapshots:
            continue
        drafts.append(_project_document_context_event(document))
    return tuple(drafts)


async def project_documents_changed(
    *,
    baseline: PdfChatContextBaseline,
    messages: Sequence[ChatMessage],
    human_message_id: UUID,
    document_loader: ProjectDocumentLoader,
) -> tuple[ProjectDocumentContextEvent, ...]:
    known_snapshots = _latest_project_document_snapshots(
        baseline=baseline,
        messages=messages,
        exclude_human_id=human_message_id,
    )
    if not known_snapshots:
        return ()

    documents = await document_loader.list()
    drafts: list[ProjectDocumentContextEvent] = []
    for document in documents:
        known_snapshot = known_snapshots.get(document.id)
        if known_snapshot is None:
            continue
        if _project_document_snapshot_changed(known_snapshot, document):
            drafts.append(_project_document_context_event(document))
    return tuple(drafts)


def project_documents_from_turn(
    messages: Sequence[ChatMessage],
    human_message_id: UUID,
    *,
    event: str,
) -> tuple[ProjectDocumentContextEvent, ...]:
    events: list[ProjectDocumentContextEvent] = []
    for message in messages:
        record = GeneratedContextRecord.from_message(message)
        if record is None or record.event != event:
            continue
        if record.human_message_id != human_message_id:
            continue
        event_payload = record.project_document_event()
        if event_payload is not None:
            events.append(event_payload)
    return tuple(events)


def project_document_snapshot_context(
    document: ProjectDocumentSnapshot,
) -> ProjectDocumentSnapshotContext:
    return cast(ProjectDocumentSnapshotContext, document.as_metadata())


def coerce_project_document_snapshot_context(
    value: object,
) -> ProjectDocumentSnapshotContext | None:
    snapshot = coerce_project_document_snapshot_metadata(value)
    return (
        cast(ProjectDocumentSnapshotContext, snapshot) if snapshot is not None else None
    )


def _latest_project_document_snapshots(
    *,
    baseline: PdfChatContextBaseline,
    messages: Sequence[ChatMessage],
    exclude_human_id: UUID,
) -> dict[str, dict[str, Any]]:
    snapshots = dict(_baseline_project_document_snapshots(baseline))
    for message in messages:
        record = GeneratedContextRecord.from_message(message)
        if record is None or record.event not in {
            "project_document_added",
            "project_document_changed",
        }:
            continue
        if record.human_message_id == exclude_human_id:
            continue
        snapshot = record.project_document_snapshot()
        if snapshot is not None:
            snapshots[snapshot["id"]] = snapshot
    return snapshots


def _project_document_context_event(
    document: ProjectDocumentSnapshot,
) -> ProjectDocumentContextEvent:
    return {
        "item": build_project_document_context_item(
            document,
            current_document_id=None,
        ),
        "snapshot": project_document_snapshot_context(document),
    }


def _baseline_project_document_snapshots(
    baseline: PdfChatContextBaseline,
) -> dict[str, dict[str, Any]]:
    snapshots: dict[str, dict[str, Any]] = {}
    raw_snapshots = baseline.get("projectDocumentSnapshots")
    if isinstance(raw_snapshots, list):
        for raw_snapshot in raw_snapshots:
            snapshot = coerce_project_document_snapshot_metadata(raw_snapshot)
            if snapshot is not None:
                snapshots[snapshot["id"]] = snapshot
    return snapshots


def _project_document_snapshot_changed(
    baseline_snapshot: dict[str, Any],
    current_snapshot: ProjectDocumentSnapshot,
) -> bool:
    current = current_snapshot.as_metadata()
    for key in PROJECT_DOCUMENT_SNAPSHOT_COMPARISON_KEYS:
        if key in baseline_snapshot and baseline_snapshot[key] != current[key]:
            return True
    return False


def _ordered_documents(
    documents: list[ProjectDocumentSnapshot],
    *,
    current_document_id: str | None,
) -> list[ProjectDocumentSnapshot]:
    # Keep repository order within priority groups so existing project ordering
    # remains stable while making the initial current/OCR-ready docs prominent.
    return sorted(
        documents,
        key=lambda document: (
            0 if current_document_id and document.id == current_document_id else 1,
            0 if document.has_ocr else 1,
        ),
    )
