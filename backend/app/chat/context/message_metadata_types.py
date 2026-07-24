"""Typed metadata shapes stored on chat messages and streamed UI parts."""

from __future__ import annotations

from typing import Any, Final, Literal, NotRequired, TypedDict

from app.chat.context.project_document_context_types import (
    ProjectDocumentContextEventMetadata,
)
from app.chat.context.selection_types import ChatSelectionSnapshotMetadata
from app.statement_index.types import MentionedStatementSnapshotMetadata


CURRENT_CHAT_MESSAGE_METADATA_SCHEMA_VERSION: Final = 1
CHAT_MESSAGE_METADATA_SCHEMA_VERSION_KEY: Final = "message_schema_version"


class PersistedStepStartPart(TypedDict):
    type: Literal["step-start"]


class PersistedContentPart(TypedDict):
    """Canonical durable text/reasoning part from completed assistant state."""

    type: Literal["text", "reasoning"]
    text: str
    state: NotRequired[Literal["streaming", "done"]]


class PersistedToolPart(TypedDict):
    """Canonical tool value owned by completed assistant stream state."""

    type: str
    toolCallId: str
    state: Literal["input-available", "output-available", "output-error"]
    input: dict[str, Any]
    title: str
    output: NotRequired[Any]
    errorText: NotRequired[str]


class PersistedDataPart(TypedDict):
    """Fresh protocol-model dump owned by completed assistant stream state."""

    type: str
    id: NotRequired[str]
    data: Any


type PersistedUiPart = (
    PersistedStepStartPart
    | PersistedContentPart
    | PersistedToolPart
    | PersistedDataPart
)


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
    message_schema_version: Literal[1]
    selections: list[ChatSelectionSnapshotMetadata]
    ui_parts: list[PersistedUiPart]
    empty_response: bool
    citation_context: CitationContextMetadata
    project_document_events: list[ProjectDocumentContextEventMetadata]
    document_id: str
    document_title: str
    mentioned_statements: list[MentionedStatementSnapshotMetadata]
    canonical_checkpoint: CanonicalCheckpointRefMetadata
