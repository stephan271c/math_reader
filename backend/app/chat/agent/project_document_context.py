from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol, cast
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.chat.agent.context_rendering import build_project_document_context_item
from app.chat.agent.model_document_status import model_document_status
from app.chat.agent.types import (
    PdfChatContextBaseline,
    ProjectDocumentContextEvent,
    ProjectDocumentSnapshotContext,
)
from app.chat.generated_context_records import GeneratedContextRecord
from app.chat.models import ChatMessage
from app.projects.repository import ProjectDocumentSnapshot


class ProjectDocumentLoader(Protocol):
    session: AsyncSession

    async def list(self) -> list[ProjectDocumentSnapshot]: ...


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
        "snapshot": cast(ProjectDocumentSnapshotContext, document.as_metadata()),
    }


def _baseline_project_document_snapshots(
    baseline: PdfChatContextBaseline,
) -> dict[str, dict[str, Any]]:
    snapshots: dict[str, dict[str, Any]] = {}
    raw_snapshots = baseline.get("projectDocumentSnapshots")
    if isinstance(raw_snapshots, list):
        for raw_snapshot in raw_snapshots:
            snapshot = _coerce_project_document_snapshot(raw_snapshot)
            if snapshot is not None:
                snapshots[snapshot["id"]] = snapshot
    return snapshots


def _coerce_project_document_snapshot(value: object) -> dict[str, Any] | None:
    if not isinstance(value, dict) or not isinstance(value.get("id"), str):
        return None
    snapshot: dict[str, Any] = {"id": value["id"]}
    for key in ("title", "status"):
        candidate = value.get(key)
        if isinstance(candidate, str):
            snapshot[key] = candidate
    has_ocr = value.get("has_ocr")
    if isinstance(has_ocr, bool):
        snapshot["has_ocr"] = has_ocr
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


def _coerce_project_document_context_item(value: object) -> dict[str, Any] | None:
    if not isinstance(value, dict) or not isinstance(value.get("id"), str):
        return None
    item: dict[str, Any] = {"id": value["id"]}
    title = value.get("title")
    if isinstance(title, str):
        item["title"] = title
    status = value.get("status")
    has_ocr = value.get("has_ocr")
    item["status"] = model_document_status(
        status if isinstance(status, str) else None,
        legacy_has_ocr=has_ocr if isinstance(has_ocr, bool) else None,
    )
    return item


def _project_document_snapshot_changed(
    baseline_snapshot: dict[str, Any],
    current_snapshot: ProjectDocumentSnapshot,
) -> bool:
    current = current_snapshot.as_metadata()
    for key in (
        "title",
        "status",
        "checksum_sha256",
        "source_pdf_sha256",
        "ocr_markdown_sha256",
        "ocr_blocks_sha256",
    ):
        if key in baseline_snapshot and baseline_snapshot[key] != current[key]:
            return True
    return False
