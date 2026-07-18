"""Generated-context events for project documents added or changed."""

from __future__ import annotations

from collections.abc import Sequence

from app.chat.context.generated_snapshots import (
    ProjectDocumentContextSnapshotEvent,
    ProjectDocumentsContextSnapshot,
)
from app.chat.context.generated_types import GeneratedContextMessageDraft
from app.chat.context.project_document_context_types import (
    ProjectDocumentContextEvent,
)


def project_document_added_draft(
    events: Sequence[ProjectDocumentContextEvent],
) -> GeneratedContextMessageDraft | None:
    """Build model context for PDFs that appeared after the chat baseline."""

    return _project_document_draft("project_document_added", events)


def project_document_changed_draft(
    events: Sequence[ProjectDocumentContextEvent],
) -> GeneratedContextMessageDraft | None:
    """Build model context for PDFs whose snapshots changed after baseline."""

    return _project_document_draft("project_document_changed", events)


def _project_document_draft(
    event: ProjectDocumentContextSnapshotEvent,
    events: Sequence[ProjectDocumentContextEvent],
) -> GeneratedContextMessageDraft | None:
    if not events:
        return None
    snapshot = ProjectDocumentsContextSnapshot(
        event=event,
        project_document_events=tuple(events),
    )
    return GeneratedContextMessageDraft(
        snapshot=snapshot,
        content=snapshot.render(),
    )
