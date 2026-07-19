"""Canonical typed variants for persisted generated chat context."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import ClassVar, Literal, cast

from app.chat.context.current_pdf import (
    CurrentPdfContext,
    CurrentPdfStateInvariantError,
)
from app.chat.context.generated_context_event_types import ContextEvent
from app.chat.context.generated_metadata import (
    ActiveSelectionsContextMetadata,
    MentionedStatementsContextMetadata,
    ProjectDocumentEventsContextMetadata,
    ReadingPositionContextMetadata,
)
from app.chat.context.project_document_context_types import (
    ProjectDocumentContextEvent,
)
from app.chat.context.rendering import (
    render_active_selections_context,
    render_mentioned_statements_context,
    render_project_documents_added_context,
    render_project_documents_changed_context,
    render_reading_position_context,
)
from app.chat.context.selection_types import (
    ChatSelectionSnapshot,
    chat_selection_snapshots_to_metadata,
    hydrate_chat_selection_snapshots,
)
from app.statement_index.types import MentionedStatementSnapshot


class GeneratedContextSnapshotDecodeError(ValueError):
    """Raised when a present canonical generated-context DTO cannot hydrate."""


@dataclass(frozen=True, slots=True)
class ActiveSelectionsContextSnapshot:
    """Ordered immutable selections captured for one human turn."""

    event: ClassVar[Literal["active_selections"]] = "active_selections"
    selections: tuple[ChatSelectionSnapshot, ...]

    def __post_init__(self) -> None:
        if not self.selections:
            raise ValueError("active selection context must be non-empty")

    def to_metadata(self) -> ActiveSelectionsContextMetadata:
        return {"selections": chat_selection_snapshots_to_metadata(self.selections)}

    def render(self) -> str:
        return render_active_selections_context(self.selections)


@dataclass(frozen=True, slots=True)
class ReadingPositionContextSnapshot:
    """Current PDF/page facts captured for one human turn."""

    event: ClassVar[Literal["reading_position"]] = "reading_position"
    current_pdf: CurrentPdfContext

    def __post_init__(self) -> None:
        if self.current_pdf.page is None and not self.current_pdf.document_id:
            raise ValueError("reading position context must identify a document")

    def to_metadata(self) -> ReadingPositionContextMetadata:
        return {"current_pdf": self.current_pdf.to_metadata()}

    def render(self) -> str:
        content = render_reading_position_context(self.current_pdf)
        if content is None:
            raise ValueError("reading position context must be renderable")
        return content


type ProjectDocumentContextSnapshotEvent = Literal[
    "project_document_added",
    "project_document_changed",
]


@dataclass(frozen=True, slots=True)
class ProjectDocumentsContextSnapshot:
    """One ordered added/changed project-document snapshot collection."""

    event: ProjectDocumentContextSnapshotEvent
    project_document_events: tuple[ProjectDocumentContextEvent, ...]

    def __post_init__(self) -> None:
        if not self.project_document_events:
            raise ValueError("project document context must be non-empty")

    def to_metadata(self) -> ProjectDocumentEventsContextMetadata:
        return {
            "project_document_events": [
                event.to_metadata() for event in self.project_document_events
            ]
        }

    def render(self) -> str:
        if self.event == "project_document_added":
            return render_project_documents_added_context(self.project_document_events)
        if self.event == "project_document_changed":
            return render_project_documents_changed_context(
                self.project_document_events
            )
        raise RuntimeError(f"Unknown project document event {self.event!r}.")


@dataclass(frozen=True, slots=True)
class MentionedStatementsContextSnapshot:
    """Frozen model-visible statement facts captured for one human turn."""

    event: ClassVar[Literal["mentioned_statements"]] = "mentioned_statements"
    document_id: str
    document_title: str
    mentioned_statements: tuple[MentionedStatementSnapshot, ...]

    def __post_init__(self) -> None:
        if not self.mentioned_statements:
            raise ValueError("mentioned statement context must be non-empty")

    def to_metadata(self) -> MentionedStatementsContextMetadata:
        return {
            "document_id": self.document_id,
            "document_title": self.document_title,
            "mentioned_statements": [
                statement.to_metadata() for statement in self.mentioned_statements
            ],
        }

    def render(self) -> str:
        return render_mentioned_statements_context(
            document_id=self.document_id,
            document_title=self.document_title,
            statements=self.mentioned_statements,
        )


type GeneratedContextSnapshot = (
    ActiveSelectionsContextSnapshot
    | ReadingPositionContextSnapshot
    | ProjectDocumentsContextSnapshot
    | MentionedStatementsContextSnapshot
)


def hydrate_generated_context_snapshot(
    event: ContextEvent,
    payload: object,
) -> GeneratedContextSnapshot:
    """Mechanically reconstruct one canonical event variant from SQL JSON."""

    try:
        if not isinstance(payload, Mapping):
            raise TypeError("generated context metadata must be an object")
        if event == "active_selections":
            return ActiveSelectionsContextSnapshot(
                selections=tuple(
                    hydrate_chat_selection_snapshots(
                        payload["selections"],
                        require_non_empty=True,
                    )
                )
            )
        if event == "reading_position":
            return _hydrate_reading_position_snapshot(payload)
        if event in {"project_document_added", "project_document_changed"}:
            if frozenset(payload) != {"project_document_events"}:
                raise TypeError(
                    "project document context must have the exact canonical keys"
                )
            raw_events = payload["project_document_events"]
            if not isinstance(raw_events, list) or not raw_events:
                raise TypeError("project document events must be a non-empty array")
            return ProjectDocumentsContextSnapshot(
                event=cast(ProjectDocumentContextSnapshotEvent, event),
                project_document_events=tuple(
                    ProjectDocumentContextEvent.from_metadata(raw_event)
                    for raw_event in raw_events
                ),
            )
        if event == "mentioned_statements":
            if frozenset(payload) != {
                "document_id",
                "document_title",
                "mentioned_statements",
            }:
                raise TypeError(
                    "mentioned statement context must have the exact canonical keys"
                )
            document_id = payload["document_id"]
            document_title = payload["document_title"]
            if not isinstance(document_id, str) or not isinstance(document_title, str):
                raise TypeError("mentioned statement document context is undecodable")
            raw_statements = payload["mentioned_statements"]
            if not isinstance(raw_statements, list) or not raw_statements:
                raise TypeError("mentioned statements must be a non-empty array")
            return MentionedStatementsContextSnapshot(
                document_id=document_id,
                document_title=document_title,
                mentioned_statements=tuple(
                    MentionedStatementSnapshot.from_metadata(raw_statement)
                    for raw_statement in raw_statements
                ),
            )
        raise TypeError(f"Unknown generated context event {event!r}.")
    except (KeyError, TypeError, ValueError, CurrentPdfStateInvariantError) as exc:
        raise GeneratedContextSnapshotDecodeError(
            f"Stored generated context metadata for event {event!r} is "
            "mechanically undecodable."
        ) from exc


def _hydrate_reading_position_snapshot(
    payload: Mapping[object, object],
) -> ReadingPositionContextSnapshot:
    if frozenset(payload) != {"current_pdf"}:
        raise TypeError("reading position must have the exact canonical keys")
    return ReadingPositionContextSnapshot(
        current_pdf=CurrentPdfContext.from_metadata(
            payload["current_pdf"],
            context="generated reading-position event",
        )
    )
