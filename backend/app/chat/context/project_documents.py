"""Build bounded project-document context and detect added/changed documents."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from uuid import UUID

from app.chat.context.generated_records import GeneratedContextRecord
from app.chat.context.generated_snapshots import ProjectDocumentsContextSnapshot
from app.chat.context.generated_context_event_types import ContextEvent
from app.chat.context.model_document_status import (
    ModelDocumentStatus,
    model_document_status,
)
from app.chat.context.project_document_context_types import (
    ProjectDocumentContextEvent,
    ProjectDocumentContextItem,
    ProjectDocumentsContext,
)
from app.chat.context.types import PdfChatContextBaseline
from app.projects.snapshots import (
    ProjectDocumentSnapshot,
)

# Project-document context is prompt-facing, so it is bounded independently of
# API/tool listings that can return the complete project inventory.
MAX_PROJECT_DOCUMENT_ENTRIES = 500
MAX_PROJECT_DOCUMENT_CONTEXT_CHARS = 4000
PROJECT_DOCUMENT_SNAPSHOT_LEDGER_METADATA_KEY = "project_document_snapshot_ledger"
PROJECT_DOCUMENT_SNAPSHOT_LEDGER_SCHEMA_VERSION = 1


class ProjectDocumentSnapshotLedgerInvalidError(RuntimeError):
    """Raised when the current bounded document ledger cannot be hydrated."""


@dataclass(frozen=True, slots=True)
class ProjectDocumentContextDiff:
    added: tuple[ProjectDocumentContextEvent, ...] = ()
    changed: tuple[ProjectDocumentContextEvent, ...] = ()


@dataclass(frozen=True, slots=True)
class ProjectDocumentContextRecord:
    """Narrow Edit projection for one persisted project-document context row."""

    message_id: UUID
    human_message_id: UUID
    snapshot: ProjectDocumentsContextSnapshot

    @property
    def event(self) -> ContextEvent:
        return self.snapshot.event


def project_document_snapshot_ledger_from_metadata(
    raw_ledger: object,
) -> tuple[ProjectDocumentSnapshot, ...]:
    """Hydrate the exact current bounded ledger stored with the thread."""

    if not isinstance(raw_ledger, Mapping) or frozenset(raw_ledger) != {
        "schema_version",
        "snapshots",
    }:
        raise ProjectDocumentSnapshotLedgerInvalidError(
            "Persisted project document snapshot ledger has an invalid shape."
        )
    if raw_ledger["schema_version"] != PROJECT_DOCUMENT_SNAPSHOT_LEDGER_SCHEMA_VERSION:
        raise ProjectDocumentSnapshotLedgerInvalidError(
            "Persisted project document snapshot ledger has an unsupported version."
        )
    raw_snapshots = raw_ledger["snapshots"]
    if not isinstance(raw_snapshots, list):
        raise ProjectDocumentSnapshotLedgerInvalidError(
            "Persisted project document snapshot ledger must contain an array."
        )
    snapshots: list[ProjectDocumentSnapshot] = []
    seen_ids: set[str] = set()
    for raw_snapshot in raw_snapshots:
        snapshot = ProjectDocumentSnapshot.from_metadata(raw_snapshot)
        if snapshot is None or snapshot.id in seen_ids:
            raise ProjectDocumentSnapshotLedgerInvalidError(
                "Persisted project document snapshot ledger contains an invalid entry."
            )
        snapshots.append(snapshot)
        seen_ids.add(snapshot.id)
    return tuple(snapshots)


def project_document_snapshot_ledger_to_metadata(
    snapshots: Sequence[ProjectDocumentSnapshot],
) -> dict[str, object]:
    """Serialize one latest-per-document ledger whose size is bounded by P."""

    return {
        "schema_version": PROJECT_DOCUMENT_SNAPSHOT_LEDGER_SCHEMA_VERSION,
        "snapshots": [snapshot.to_metadata() for snapshot in snapshots],
    }


def update_project_document_snapshot_ledger(
    known_snapshots: Sequence[ProjectDocumentSnapshot],
    generated_context_drafts: Sequence[object],
) -> tuple[ProjectDocumentSnapshot, ...]:
    """Apply replacement project-document rows to an existing bounded ledger."""

    snapshots_by_id = {snapshot.id: snapshot for snapshot in known_snapshots}
    ordered_ids = [snapshot.id for snapshot in known_snapshots]
    for draft in generated_context_drafts:
        snapshot = getattr(draft, "snapshot", None)
        if not isinstance(snapshot, ProjectDocumentsContextSnapshot):
            continue
        for event in snapshot.project_document_events:
            document_id = event.snapshot.id
            if document_id not in snapshots_by_id:
                ordered_ids.append(document_id)
            snapshots_by_id[document_id] = event.snapshot
    return tuple(snapshots_by_id[document_id] for document_id in ordered_ids)


def project_documents_context_from_snapshots(
    *,
    documents: Sequence[ProjectDocumentSnapshot],
    current_document_id: str | None,
) -> ProjectDocumentsContext:
    """Project immutable snapshots into one prompt-sized document list."""
    from app.chat.context.rendering import (
        project_documents_context_rendered_length,
        render_project_document_item_line,
    )

    items = [
        ProjectDocumentContextItem(
            id=document.id,
            title=document.title,
            status=_model_status_from_snapshot(document),
            is_current=bool(current_document_id and document.id == current_document_id),
        )
        for document in _ordered_documents(
            documents,
            current_document_id=current_document_id,
        )
    ]

    rendered_items: list[ProjectDocumentContextItem] = []
    rendered_item_lines_length = 0
    truncated = len(items) > MAX_PROJECT_DOCUMENT_ENTRIES
    for index, item in enumerate(
        items[:MAX_PROJECT_DOCUMENT_ENTRIES],
        start=1,
    ):
        item_line_length = len(render_project_document_item_line(index, item))
        candidate_item_lines_length = rendered_item_lines_length + item_line_length
        candidate_truncated = truncated or index < len(items)
        rendered_length = project_documents_context_rendered_length(
            total_count=len(items),
            rendered_count=index,
            truncated=candidate_truncated,
            item_lines_length=candidate_item_lines_length,
        )
        if rendered_length > MAX_PROJECT_DOCUMENT_CONTEXT_CHARS and rendered_items:
            truncated = True
            break
        rendered_items.append(item)
        rendered_item_lines_length = candidate_item_lines_length

    return {
        "total_count": len(items),
        "rendered_count": len(rendered_items),
        "truncated": truncated or len(rendered_items) < len(items),
        "items": rendered_items,
    }


def project_document_context_diff(
    *,
    known_snapshots: Sequence[ProjectDocumentSnapshot],
    documents: Sequence[ProjectDocumentSnapshot],
) -> ProjectDocumentContextDiff:
    """Compare current documents with one latest-per-document bounded ledger."""

    known_snapshots_by_id = {snapshot.id: snapshot for snapshot in known_snapshots}
    added: list[ProjectDocumentContextEvent] = []
    changed: list[ProjectDocumentContextEvent] = []
    for document in documents:
        known_snapshot = known_snapshots_by_id.get(document.id)
        if known_snapshot is None:
            events = added
        elif document.changed_from(known_snapshot):
            events = changed
        else:
            continue
        events.append(
            ProjectDocumentContextEvent(
                snapshot=document,
                model_status=_model_status_from_snapshot(document),
            )
        )
    return ProjectDocumentContextDiff(added=tuple(added), changed=tuple(changed))


def project_documents_from_turn(
    generated_context_records: Sequence[
        GeneratedContextRecord | ProjectDocumentContextRecord
    ],
    human_message_id: UUID,
    *,
    event: ContextEvent,
) -> tuple[ProjectDocumentContextEvent, ...]:
    events: list[ProjectDocumentContextEvent] = []
    for record in generated_context_records:
        if record.human_message_id != human_message_id:
            continue
        snapshot = record.snapshot
        if (
            isinstance(snapshot, ProjectDocumentsContextSnapshot)
            and snapshot.event == event
        ):
            events.extend(snapshot.project_document_events)
    return tuple(events)


def latest_project_document_snapshots(
    *,
    baseline: PdfChatContextBaseline,
    generated_context_records: Sequence[GeneratedContextRecord],
) -> dict[str, ProjectDocumentSnapshot]:
    """Build a ledger once for pre-ledger threads, then persist the result."""

    snapshots = {
        snapshot.id: snapshot for snapshot in baseline.project_document_snapshots
    }
    for record in generated_context_records:
        snapshot = record.snapshot
        if not isinstance(snapshot, ProjectDocumentsContextSnapshot):
            continue
        for event in snapshot.project_document_events:
            snapshots[event.snapshot.id] = event.snapshot
    return snapshots


def _ordered_documents(
    documents: Sequence[ProjectDocumentSnapshot],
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


def _model_status_from_snapshot(
    snapshot: ProjectDocumentSnapshot,
) -> ModelDocumentStatus:
    """Collapse the raw status together with captured OCR artifact availability."""

    return model_document_status(
        snapshot.status,
        has_ocr_markdown=bool(snapshot.ocr_markdown_sha256),
    )
