"""Stable SQL JSON shapes for generated context event snapshots."""

from __future__ import annotations

from typing import TypedDict

from app.chat.context.project_document_context_types import (
    ProjectDocumentContextEventMetadata,
)
from app.chat.context.selection_types import ChatSelectionSnapshotMetadata
from app.chat.context.types import CurrentPdfPageContext
from app.statement_index.types import MentionedStatementSnapshotMetadata


class ReadingPositionMetadata(TypedDict):
    current_pdf_name: str | None
    document_id: str | None


class ActiveSelectionsContextMetadata(TypedDict):
    selections: list[ChatSelectionSnapshotMetadata]


class ReadingPositionContextMetadata(TypedDict):
    reading_position: ReadingPositionMetadata
    current_pdf_page: CurrentPdfPageContext | None


class ProjectDocumentEventsContextMetadata(TypedDict):
    project_document_events: list[ProjectDocumentContextEventMetadata]


class MentionedStatementsContextMetadata(TypedDict):
    mentioned_statements: list[MentionedStatementSnapshotMetadata]


type GeneratedContextMetadata = (
    ActiveSelectionsContextMetadata
    | ReadingPositionContextMetadata
    | ProjectDocumentEventsContextMetadata
    | MentionedStatementsContextMetadata
)
