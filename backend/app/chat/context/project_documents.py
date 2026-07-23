"""Build bounded project-document context and detect added/changed documents."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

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


class _ProjectDocumentLoader(Protocol):
    session: AsyncSession

    async def list(self) -> list[ProjectDocumentSnapshot]: ...


@dataclass(frozen=True, slots=True)
class ProjectDocumentContextDiff:
    added: tuple[ProjectDocumentContextEvent, ...] = ()
    changed: tuple[ProjectDocumentContextEvent, ...] = ()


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


async def project_document_context_diff(
    *,
    baseline: PdfChatContextBaseline,
    generated_context_records: Sequence[GeneratedContextRecord],
    human_message_id: UUID,
    document_loader: _ProjectDocumentLoader,
) -> ProjectDocumentContextDiff:
    """Compare current snapshots with the baseline plus prior context events."""
    prior_generated_context_records = tuple(
        record
        for record in generated_context_records
        if record.human_message_id != human_message_id
    )
    known_snapshots = _latest_project_document_snapshots(
        baseline=baseline,
        generated_context_records=prior_generated_context_records,
    )
    documents = await document_loader.list()
    added: list[ProjectDocumentContextEvent] = []
    changed: list[ProjectDocumentContextEvent] = []
    for document in documents:
        known_snapshot = known_snapshots.get(document.id)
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
    generated_context_records: Sequence[GeneratedContextRecord],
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


def _latest_project_document_snapshots(
    *,
    baseline: PdfChatContextBaseline,
    generated_context_records: Sequence[GeneratedContextRecord],
) -> dict[str, ProjectDocumentSnapshot]:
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
