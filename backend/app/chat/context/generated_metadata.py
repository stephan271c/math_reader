"""Stable SQL JSON shapes for generated context event snapshots."""

from __future__ import annotations

from typing import TypedDict

from app.chat.context.project_document_context_types import (
    ProjectDocumentContextEventMetadata,
)
from app.chat.context.selection_types import ChatSelectionSnapshotMetadata
from app.chat.context.current_pdf import CurrentPdfContextMetadata
from app.statement_index.types import MentionedStatementSnapshotMetadata


class ActiveSelectionsContextMetadata(TypedDict):
    selections: list[ChatSelectionSnapshotMetadata]


class ReadingPositionContextMetadata(TypedDict):
    current_pdf: CurrentPdfContextMetadata


class ProjectDocumentEventsContextMetadata(TypedDict):
    project_document_events: list[ProjectDocumentContextEventMetadata]


class MentionedStatementsContextMetadata(TypedDict):
    document_id: str
    document_title: str
    mentioned_statements: list[MentionedStatementSnapshotMetadata]


type GeneratedContextMetadata = (
    ActiveSelectionsContextMetadata
    | ReadingPositionContextMetadata
    | ProjectDocumentEventsContextMetadata
    | MentionedStatementsContextMetadata
)
