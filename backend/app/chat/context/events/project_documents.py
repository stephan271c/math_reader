"""Generated-context events for project documents added or changed since baseline.

Each payload carries rendered document items plus snapshots, allowing replay to
preserve the same diff even if the project changes again later.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING
from uuid import UUID

from app.chat.context.generated_metadata import (
    ProjectDocumentEventsContextMetadata,
    project_document_events_context_metadata,
)
from app.chat.context.generated_types import GeneratedContextMessageDraft
from app.chat.context.parse_errors import GeneratedContextMetadataParseError
from app.chat.context.project_document_context_types import (
    ProjectDocumentContextEvent,
    project_document_context_event_from_metadata,
)
from app.chat.context.rendering import (
    render_project_documents_added_context,
    render_project_documents_changed_context,
)

if TYPE_CHECKING:
    from app.chat.context.generated_records import GeneratedContextRecord


@dataclass(frozen=True, slots=True)
class ProjectDocumentEventsContextParseResult:
    """Strict project-document payload parsed for both metadata and replay."""

    metadata: ProjectDocumentEventsContextMetadata
    events: tuple[ProjectDocumentContextEvent, ...]


def project_document_added_draft(
    events: Sequence[ProjectDocumentContextEvent],
) -> GeneratedContextMessageDraft | None:
    """Build model context for PDFs that appeared after the chat baseline."""

    if not events:
        return None
    return GeneratedContextMessageDraft(
        event="project_document_added",
        content=render_project_documents_added_context(
            [event.item for event in events]
        ),
        metadata_json=project_document_events_context_metadata(events),
    )


def project_document_changed_draft(
    events: Sequence[ProjectDocumentContextEvent],
) -> GeneratedContextMessageDraft | None:
    """Build model context for PDFs whose snapshots changed after baseline."""

    if not events:
        return None
    return GeneratedContextMessageDraft(
        event="project_document_changed",
        content=render_project_documents_changed_context(
            [event.item for event in events]
        ),
        metadata_json=project_document_events_context_metadata(events),
    )


def parse_project_document_events_context_metadata(
    payload: object,
) -> ProjectDocumentEventsContextMetadata:
    """Validate the shared project-document event metadata payload."""

    return parse_project_document_events_context_payload_strict(payload).metadata


def parse_project_document_events_context_payload_strict(
    payload: object,
) -> ProjectDocumentEventsContextParseResult:
    """Parse the shared payload shape used by added and changed events."""

    if not isinstance(payload, Mapping):
        raise GeneratedContextMetadataParseError(
            "project-document generated context metadata must be an object"
        )
    if "project_document_events" not in payload:
        raise GeneratedContextMetadataParseError(
            "project-document generated context metadata is missing "
            "project_document_events"
        )
    if frozenset(payload) != frozenset(("project_document_events",)):
        raise GeneratedContextMetadataParseError(
            "project-document generated context metadata has invalid keys"
        )

    events = _parse_project_document_context_events_payload_strict(
        payload["project_document_events"]
    )
    return ProjectDocumentEventsContextParseResult(
        metadata=project_document_events_context_metadata(events),
        events=events,
    )


def parse_project_document_added_generated_context_record(
    human_message_id: UUID,
    payload: object,
) -> "GeneratedContextRecord":
    """Rehydrate one persisted project-document-added context row."""

    from app.chat.context.generated_records import ProjectDocumentGeneratedContext

    parsed = parse_project_document_events_context_payload_strict(payload)
    return ProjectDocumentGeneratedContext(
        event="project_document_added",
        human_message_id=human_message_id,
        metadata_json=parsed.metadata,
        project_document_events=parsed.events,
    )


def parse_project_document_changed_generated_context_record(
    human_message_id: UUID,
    payload: object,
) -> "GeneratedContextRecord":
    """Rehydrate one persisted project-document-changed context row."""

    from app.chat.context.generated_records import ProjectDocumentGeneratedContext

    parsed = parse_project_document_events_context_payload_strict(payload)
    return ProjectDocumentGeneratedContext(
        event="project_document_changed",
        human_message_id=human_message_id,
        metadata_json=parsed.metadata,
        project_document_events=parsed.events,
    )


def _parse_project_document_context_events_payload_strict(
    raw_events: object,
) -> tuple[ProjectDocumentContextEvent, ...]:
    # Draft builders skip empty diffs, so a persisted project-document row must
    # contain at least one snapshot-backed event.
    if not isinstance(raw_events, list) or not raw_events:
        raise GeneratedContextMetadataParseError(
            "project-document generated context metadata has malformed "
            "project_document_events"
        )
    events: list[ProjectDocumentContextEvent] = []
    for raw_event in raw_events:
        context_event = project_document_context_event_from_metadata(raw_event)
        if context_event is None:
            raise GeneratedContextMetadataParseError(
                "project-document generated context metadata has malformed "
                "project_document_events"
            )
        events.append(context_event)
    return tuple(events)


def project_document_events_from_generated_context_record(
    record: "GeneratedContextRecord",
) -> tuple[ProjectDocumentContextEvent, ...]:
    """Return document events only from a project-document context record."""

    from app.chat.context.generated_records import (
        GeneratedContextInvariantError,
        ProjectDocumentGeneratedContext,
    )

    if not isinstance(record, ProjectDocumentGeneratedContext):
        raise GeneratedContextInvariantError(
            f"Expected project-document generated context, got {record.event!r}."
        )
    return record.project_document_events
