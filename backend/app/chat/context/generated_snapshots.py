"""Canonical typed variants for persisted generated chat context."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import ClassVar, Literal, cast

from app.chat.context.current_pdf import CurrentPdfContext, CurrentPdfPageSnapshot
from app.chat.context.generated_context_event_types import ContextEvent
from app.chat.context.generated_metadata import (
    ActiveSelectionsContextMetadata,
    MentionedStatementsContextMetadata,
    ProjectDocumentEventsContextMetadata,
    ReadingPositionContextMetadata,
)
from app.chat.context.metadata_coercion import coerce_current_pdf_page_context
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
    current_pdf_name: str | None
    current_pdf_document_id: str | None
    page: CurrentPdfPageSnapshot | None

    def __post_init__(self) -> None:
        if self.page is None and not self.current_pdf_document_id:
            raise ValueError("reading position context must identify a document")

    @classmethod
    def from_current_pdf(
        cls,
        current_pdf: CurrentPdfContext,
    ) -> ReadingPositionContextSnapshot:
        """Capture live current-PDF state as immutable historical facts."""

        return cls(
            current_pdf_name=current_pdf.name,
            current_pdf_document_id=current_pdf.document_id,
            page=(
                CurrentPdfPageSnapshot.from_context(current_pdf.page)
                if current_pdf.page is not None
                else None
            ),
        )

    def to_current_pdf_context(self) -> CurrentPdfContext:
        """Materialize fresh live state for replay current-PDF resolution."""

        return CurrentPdfContext(
            name=self.current_pdf_name,
            document_id=self.current_pdf_document_id,
            page=self.page.to_metadata() if self.page is not None else None,
        )

    def to_metadata(self) -> ReadingPositionContextMetadata:
        return {
            "reading_position": {
                "current_pdf_name": self.current_pdf_name,
                "document_id": self.current_pdf_document_id,
            },
            "current_pdf_page": self.page.to_metadata() if self.page else None,
        }

    def render(self) -> str:
        content = render_reading_position_context(
            current_pdf_name=self.current_pdf_name,
            current_pdf_document_id=self.current_pdf_document_id,
            page=self.page,
        )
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
        items = [event.item for event in self.project_document_events]
        if self.event == "project_document_added":
            return render_project_documents_added_context(items)
        if self.event == "project_document_changed":
            return render_project_documents_changed_context(items)
        raise RuntimeError(f"Unknown project document event {self.event!r}.")


@dataclass(frozen=True, slots=True)
class MentionedStatementsContextSnapshot:
    """Frozen model-visible statement facts captured for one human turn."""

    event: ClassVar[Literal["mentioned_statements"]] = "mentioned_statements"
    mentioned_statements: tuple[MentionedStatementSnapshot, ...]

    def __post_init__(self) -> None:
        if not self.mentioned_statements:
            raise ValueError("mentioned statement context must be non-empty")

    def to_metadata(self) -> MentionedStatementsContextMetadata:
        return {
            "mentioned_statements": [
                statement.to_metadata() for statement in self.mentioned_statements
            ]
        }

    def render(self) -> str:
        return render_mentioned_statements_context(self.mentioned_statements)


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
            raw_statements = payload["mentioned_statements"]
            if not isinstance(raw_statements, list) or not raw_statements:
                raise TypeError("mentioned statements must be a non-empty array")
            return MentionedStatementsContextSnapshot(
                mentioned_statements=tuple(
                    MentionedStatementSnapshot.from_metadata(raw_statement)
                    for raw_statement in raw_statements
                )
            )
        raise TypeError(f"Unknown generated context event {event!r}.")
    except (KeyError, TypeError, ValueError) as exc:
        raise GeneratedContextSnapshotDecodeError(
            f"Stored generated context metadata for event {event!r} is "
            "mechanically undecodable."
        ) from exc


def _hydrate_reading_position_snapshot(
    payload: Mapping[object, object],
) -> ReadingPositionContextSnapshot:
    raw_position = payload["reading_position"]
    if not isinstance(raw_position, Mapping):
        raise TypeError("reading position must be an object")
    current_pdf_name = raw_position["current_pdf_name"]
    document_id = raw_position["document_id"]
    if current_pdf_name is not None and not isinstance(current_pdf_name, str):
        raise TypeError("current PDF name must be a string or null")
    if document_id is not None and not isinstance(document_id, str):
        raise TypeError("current PDF document ID must be a string or null")
    raw_page = payload["current_pdf_page"]
    if raw_page is None:
        page = None
    else:
        page = coerce_current_pdf_page_context(raw_page)
        if page is None:
            raise TypeError("current PDF page is mechanically undecodable")
    return ReadingPositionContextSnapshot.from_current_pdf(
        CurrentPdfContext(
            name=current_pdf_name,
            document_id=document_id,
            page=page,
        )
    )
