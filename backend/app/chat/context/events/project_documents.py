from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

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
from app.projects.snapshots import ProjectDocumentSnapshot

if TYPE_CHECKING:
    from app.chat.context.generated_records import GeneratedContextRecord


@dataclass(frozen=True, slots=True)
class ProjectDocumentEventsContextParseResult:
    metadata: ProjectDocumentEventsContextMetadata
    events: tuple[ProjectDocumentContextEvent, ...]


def project_document_added_draft(
    events: Sequence[ProjectDocumentContextEvent],
) -> GeneratedContextMessageDraft | None:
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
    if not events:
        return None
    return GeneratedContextMessageDraft(
        event="project_document_changed",
        content=render_project_documents_changed_context(
            [event.item for event in events]
        ),
        metadata_json=project_document_events_context_metadata(events),
    )


def coerce_project_document_events_context_metadata(
    payload: object,
) -> ProjectDocumentEventsContextMetadata | None:
    parsed = parse_project_document_events_context_payload(payload)
    return parsed.metadata if parsed is not None else None


def parse_project_document_events_context_metadata(
    payload: object,
) -> ProjectDocumentEventsContextMetadata:
    return parse_project_document_events_context_payload_strict(payload).metadata


def parse_project_document_events_context_payload(
    payload: object,
) -> ProjectDocumentEventsContextParseResult | None:
    if not isinstance(payload, dict) or frozenset(payload) != frozenset(
        ("project_document_events",)
    ):
        return None
    events = parse_project_document_context_events_payload(payload)
    if events is None:
        return None
    return ProjectDocumentEventsContextParseResult(
        metadata=project_document_events_context_metadata(events),
        events=events,
    )


def parse_project_document_events_context_payload_strict(
    payload: object,
) -> ProjectDocumentEventsContextParseResult:
    parsed = parse_project_document_events_context_payload(payload)
    if parsed is None:
        raise GeneratedContextMetadataParseError(
            "project-document generated context metadata is malformed"
        )
    return parsed


def parse_project_document_context_events_payload(
    payload: object,
) -> tuple[ProjectDocumentContextEvent, ...] | None:
    if not isinstance(payload, dict):
        return None
    raw_events = payload.get("project_document_events")
    if not isinstance(raw_events, list) or not raw_events:
        return None
    events: list[ProjectDocumentContextEvent] = []
    for raw_event in raw_events:
        context_event = project_document_context_event_from_metadata(raw_event)
        if context_event is None:
            return None
        events.append(context_event)
    return tuple(events)


def project_document_events_from_generated_context_record(
    record: "GeneratedContextRecord",
) -> tuple[ProjectDocumentContextEvent, ...]:
    from app.chat.context.generated_records import (
        GeneratedContextInvariantError,
        ProjectDocumentGeneratedContext,
    )

    if not isinstance(record, ProjectDocumentGeneratedContext):
        raise GeneratedContextInvariantError(
            f"Expected project-document generated context, got {record.event!r}."
        )
    return record.project_document_events


def project_document_event_from_generated_context_record(
    record: "GeneratedContextRecord",
) -> ProjectDocumentContextEvent:
    events = project_document_events_from_generated_context_record(record)
    return events[0]


def project_document_snapshots_from_generated_context_record(
    record: "GeneratedContextRecord",
) -> tuple[ProjectDocumentSnapshot, ...]:
    events = project_document_events_from_generated_context_record(record)
    return tuple(event.snapshot for event in events)


def project_document_snapshot_from_generated_context_record(
    record: "GeneratedContextRecord",
) -> ProjectDocumentSnapshot:
    snapshots = project_document_snapshots_from_generated_context_record(record)
    return snapshots[0]
