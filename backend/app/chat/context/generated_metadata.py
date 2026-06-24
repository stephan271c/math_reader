from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TypedDict

from app.chat.context.generated_context_event_types import ContextEvent
from app.chat.context.metadata_coercion import (
    is_strict_int,
    string_list_from_metadata,
)
from app.chat.context.project_document_context_types import (
    ProjectDocumentContextEvent,
    ProjectDocumentContextEventMetadata,
)
from app.chat.context.selection_types import (
    SelectionInput,
    selection_input_from_metadata,
)
from app.chat.context.types import CurrentPdfPageContext
from app.statement_index.types import MentionedStatementContext


class ReadingPositionMetadata(TypedDict):
    current_pdf_name: str | None
    document_id: str | None


class ActiveSelectionContextMetadata(TypedDict):
    selection: SelectionInput


class ReadingPositionContextMetadata(TypedDict):
    reading_position: ReadingPositionMetadata
    current_pdf_page: CurrentPdfPageContext | None


class ProjectDocumentEventsContextMetadata(TypedDict):
    project_document_events: list[ProjectDocumentContextEventMetadata]


class MentionedStatementsContextMetadata(TypedDict):
    mentioned_statements: list[MentionedStatementContext]


type GeneratedContextMetadata = (
    ActiveSelectionContextMetadata
    | ReadingPositionContextMetadata
    | ProjectDocumentEventsContextMetadata
    | MentionedStatementsContextMetadata
)


def active_selection_context_metadata(
    selection: SelectionInput,
) -> ActiveSelectionContextMetadata:
    return {"selection": selection}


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
    return {"mentioned_statements": list(statements)}


def generated_context_metadata_from_persisted(
    event: ContextEvent,
    metadata: object,
) -> GeneratedContextMetadata | None:
    from app.chat.context.events.registry import coerce_generated_context_metadata

    return coerce_generated_context_metadata(event, metadata)


def coerce_selection_input(value: object) -> SelectionInput | None:
    return selection_input_from_metadata(value)


def coerce_reading_position_metadata(
    value: object,
) -> ReadingPositionMetadata | None:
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


def coerce_mentioned_statement_contexts(
    value: object,
) -> tuple[MentionedStatementContext, ...] | None:
    if not isinstance(value, list):
        return None
    statements: list[MentionedStatementContext] = []
    for item in value:
        if not isinstance(item, dict):
            return None
        statement = _coerce_mentioned_statement(item)
        if statement is None:
            return None
        statements.append(statement)
    return tuple(statements)


def _coerce_mentioned_statement(
    value: dict[str, object],
) -> MentionedStatementContext | None:
    document_id = value.get("document_id")
    document_title = value.get("document_title")
    statement_index = value.get("statement_index")
    name = value.get("name")
    if (
        not isinstance(document_id, str)
        or not isinstance(document_title, str)
        or not is_strict_int(statement_index)
        or not isinstance(name, str)
    ):
        return None
    line_fields: dict[str, int | None] = {}
    for key in (
        "markdown_start_line",
        "markdown_end_line",
        "proof_markdown_start_line",
        "proof_markdown_end_line",
    ):
        valid, line = _optional_strict_int_field(value, key)
        if not valid:
            return None
        line_fields[key] = line
    reference_names_valid, reference_names = _optional_string_list_field(
        value,
        "reference_names",
    )
    used_by_names_valid, used_by_names = _optional_string_list_field(
        value,
        "used_by_names",
    )
    if not reference_names_valid or not used_by_names_valid:
        return None
    return {
        "document_id": document_id,
        "document_title": document_title,
        "statement_index": statement_index,
        "name": name,
        "reference_names": reference_names,
        "used_by_names": used_by_names,
        "markdown_start_line": line_fields["markdown_start_line"],
        "markdown_end_line": line_fields["markdown_end_line"],
        "proof_markdown_start_line": line_fields["proof_markdown_start_line"],
        "proof_markdown_end_line": line_fields["proof_markdown_end_line"],
    }


def _optional_string_field(
    metadata: Mapping[str, object],
    key: str,
) -> tuple[bool, str | None]:
    if key not in metadata:
        return True, None
    value = metadata[key]
    if value is None or isinstance(value, str):
        return True, value
    return False, None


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


def _optional_strict_int_field(
    metadata: Mapping[str, object],
    key: str,
) -> tuple[bool, int | None]:
    if key not in metadata:
        return True, None
    value = metadata[key]
    if value is None or is_strict_int(value):
        return True, value
    return False, None


def _optional_string_list_field(
    metadata: Mapping[str, object],
    key: str,
) -> tuple[bool, list[str]]:
    if key not in metadata:
        return True, []
    strings = string_list_from_metadata(metadata[key])
    if strings is None:
        return False, []
    return True, strings
