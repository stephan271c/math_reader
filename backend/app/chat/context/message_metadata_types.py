"""Typed metadata shapes stored on chat messages and streamed UI parts."""

from __future__ import annotations

from typing import Any, Literal, NotRequired, TypedDict

from app.chat.context.types import CurrentPdfPageContext
from app.chat.context.project_document_context_types import (
    ProjectDocumentContextEventMetadata,
)
from app.chat.context.selection_types import ChatSelectionSnapshotMetadata
from app.statement_index.types import MentionedStatementSnapshotMetadata


class PersistedStepStartPart(TypedDict):
    type: Literal["step-start"]


class PersistedToolPart(TypedDict):
    type: str
    toolCallId: str
    state: Literal["input-available", "output-available", "output-error"]
    input: dict[str, Any]
    title: str
    output: NotRequired[Any]
    errorText: NotRequired[str]


class PersistedDataPart(TypedDict):
    type: str
    id: NotRequired[str]
    data: Any


type PersistedUiPart = PersistedStepStartPart | PersistedToolPart | PersistedDataPart


class CitationContextMetadata(TypedDict):
    current_pdf_document_id: str | None


class StreamMessageMetadata(TypedDict):
    backend_message_id: str
    citation_context: NotRequired[CitationContextMetadata]


class CanonicalCheckpointRefMetadata(TypedDict):
    """Stable identity of the LangGraph checkpoint promoted by an assistant."""

    checkpoint_id: str
    turn_id: str
    producer_assistant_run_id: str


class ChatMessageMetadata(TypedDict, total=False):
    selections: list[ChatSelectionSnapshotMetadata]
    ui_parts: list[PersistedUiPart]
    empty_response: bool
    citation_context: CitationContextMetadata
    reading_position: dict[str, Any]
    current_pdf_page: CurrentPdfPageContext | None
    project_document_events: list[ProjectDocumentContextEventMetadata]
    mentioned_statements: list[MentionedStatementSnapshotMetadata]
    canonical_checkpoint: CanonicalCheckpointRefMetadata
