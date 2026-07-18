"""Canonical metadata builders for generated context messages.

These helpers keep stored JSON aligned with the event parsers; callers should
persist these shapes rather than hand-building generated-context payloads.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, TypedDict

from app.chat.context.project_document_context_types import (
    ProjectDocumentContextEvent,
    ProjectDocumentContextEventMetadata,
)
from app.chat.context.selection_types import (
    ChatSelectionSnapshot,
    chat_selection_snapshots_to_metadata,
)
from app.chat.context.types import CurrentPdfPageContext
from app.statement_index.types import (
    MentionedStatementContext,
    mentioned_statement_contexts_to_metadata,
)


class ReadingPositionMetadata(TypedDict):
    current_pdf_name: str | None
    document_id: str | None


class ActiveSelectionsContextMetadata(TypedDict):
    selections: list[dict[str, Any]]


class ReadingPositionContextMetadata(TypedDict):
    reading_position: ReadingPositionMetadata
    current_pdf_page: CurrentPdfPageContext | None


class ProjectDocumentEventsContextMetadata(TypedDict):
    project_document_events: list[ProjectDocumentContextEventMetadata]


class MentionedStatementsContextMetadata(TypedDict):
    mentioned_statements: list[MentionedStatementContext]


type GeneratedContextMetadata = (
    ActiveSelectionsContextMetadata
    | ReadingPositionContextMetadata
    | ProjectDocumentEventsContextMetadata
    | MentionedStatementsContextMetadata
)


def active_selections_context_metadata(
    selections: Sequence[ChatSelectionSnapshot],
) -> ActiveSelectionsContextMetadata:
    return {"selections": chat_selection_snapshots_to_metadata(selections)}


def reading_position_context_metadata(
    *,
    current_pdf_name: str | None,
    document_id: str | None,
    page: CurrentPdfPageContext | None,
) -> ReadingPositionContextMetadata:
    return {
        "reading_position": {
            "current_pdf_name": current_pdf_name,
            "document_id": document_id,
        },
        "current_pdf_page": page,
    }


def project_document_events_context_metadata(
    events: Sequence[ProjectDocumentContextEvent],
) -> ProjectDocumentEventsContextMetadata:
    return {"project_document_events": [event.to_metadata() for event in events]}


def mentioned_statements_context_metadata(
    statements: Sequence[MentionedStatementContext],
) -> MentionedStatementsContextMetadata:
    return {
        "mentioned_statements": mentioned_statement_contexts_to_metadata(statements)
    }


def coerce_reading_position_metadata(
    value: object,
) -> ReadingPositionMetadata | None:
    """Parse the nullable string pair stored under ``reading_position``."""
    if not isinstance(value, Mapping):
        return None
    current_pdf_name_valid, current_pdf_name = _required_nullable_string_field(
        value,
        "current_pdf_name",
    )
    document_id_valid, document_id = _required_nullable_string_field(
        value,
        "document_id",
    )
    if not current_pdf_name_valid or not document_id_valid:
        return None
    return {
        "current_pdf_name": current_pdf_name,
        "document_id": document_id,
    }


def _required_nullable_string_field(
    metadata: Mapping[str, object],
    key: str,
) -> tuple[bool, str | None]:
    if key not in metadata:
        return False, None
    value = metadata[key]
    if value is None or isinstance(value, str):
        return True, value
    return False, None
