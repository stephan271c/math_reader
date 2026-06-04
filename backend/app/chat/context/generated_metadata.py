from __future__ import annotations

from collections.abc import Sequence
from typing import Any, TypeGuard, TypedDict, cast

from app.chat.context.model_document_status import model_document_status
from app.chat.context.project_document_context_types import (
    ProjectDocumentContextEvent,
    ProjectDocumentContextEventMetadata,
    ProjectDocumentContextItem,
    ProjectDocumentSnapshotContext,
)
from app.chat.context.selection_types import SelectionInput
from app.chat.context.types import CurrentPdfPageContext
from app.statement_index.types import MentionedStatementContext

_PROJECT_DOCUMENT_SNAPSHOT_DIGEST_KEYS = (
    "checksum_sha256",
    "source_pdf_sha256",
    "ocr_markdown_sha256",
    "ocr_blocks_sha256",
)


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
    return {"selection": dict(selection)}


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
        "current_pdf_page": dict(page) if page is not None else None,
    }


def project_document_events_context_metadata(
    events: Sequence[ProjectDocumentContextEvent],
) -> ProjectDocumentEventsContextMetadata:
    return {"project_document_events": [event.to_metadata() for event in events]}


def mentioned_statements_context_metadata(
    statements: Sequence[MentionedStatementContext],
) -> MentionedStatementsContextMetadata:
    return {"mentioned_statements": [dict(statement) for statement in statements]}


def coerce_selection_input(value: object) -> SelectionInput | None:
    if not isinstance(value, dict):
        return None
    if (
        not isinstance(value.get("document_id"), str)
        or not isinstance(value.get("pages"), list)
        or not isinstance(value.get("text"), str)
    ):
        return None
    return cast(SelectionInput, dict(value))


def coerce_reading_position_metadata(
    value: object,
) -> ReadingPositionMetadata | None:
    if not isinstance(value, dict):
        return None
    current_pdf_name = value.get("current_pdf_name")
    document_id = value.get("document_id")
    return {
        "current_pdf_name": current_pdf_name
        if isinstance(current_pdf_name, str)
        else None,
        "document_id": document_id if isinstance(document_id, str) else None,
    }


def coerce_current_pdf_page_context(value: object) -> CurrentPdfPageContext | None:
    if not isinstance(value, dict):
        return None
    document_id = value.get("document_id")
    page_index = value.get("page_index")
    page_number = value.get("page_number")
    if (
        not isinstance(document_id, str)
        or not _is_strict_int(page_index)
        or not _is_strict_int(page_number)
    ):
        return None

    page: CurrentPdfPageContext = {
        "document_id": document_id,
        "page_index": page_index,
        "page_number": page_number,
    }
    _copy_optional_typed_value(
        page,
        value,
        key="markdown_start_line",
        expected_type=int,
    )
    _copy_optional_typed_value(
        page,
        value,
        key="markdown_end_line",
        expected_type=int,
    )
    _copy_optional_typed_value(page, value, key="mapping_method", expected_type=str)
    _copy_optional_typed_value(page, value, key="confidence", expected_type=str)
    return page


def coerce_project_document_context_item(
    value: object,
    *,
    snapshot: ProjectDocumentSnapshotContext | None,
) -> ProjectDocumentContextItem | None:
    if not isinstance(value, dict):
        return None
    document_id = value.get("id")
    title = value.get("title")
    status = value.get("status")
    is_current = value.get("is_current")
    if (
        not isinstance(document_id, str)
        or not isinstance(title, str)
        or not isinstance(status, str)
        or not isinstance(is_current, bool)
    ):
        return None
    item: dict[str, Any] = {
        "id": document_id,
        "title": title,
        "is_current": is_current,
    }
    item["status"] = model_document_status(
        status,
        has_ocr_markdown=bool(
            snapshot and isinstance(snapshot.get("ocr_markdown_sha256"), str)
        ),
    )
    return cast(ProjectDocumentContextItem, item)


def coerce_project_document_context_event(
    value: object,
) -> ProjectDocumentContextEvent | None:
    if not isinstance(value, dict):
        return None
    snapshot = _coerce_project_document_snapshot_context(value.get("snapshot"))
    item = coerce_project_document_context_item(value.get("item"), snapshot=snapshot)
    if item is None or snapshot is None:
        return None
    return ProjectDocumentContextEvent(
        item=item,
        snapshot=snapshot,
    )


def _coerce_project_document_snapshot_context(
    value: object,
) -> ProjectDocumentSnapshotContext | None:
    if not isinstance(value, dict):
        return None
    document_id = value.get("id")
    title = value.get("title")
    status = value.get("status")
    if (
        not isinstance(document_id, str)
        or not isinstance(title, str)
        or not isinstance(status, str)
    ):
        return None
    snapshot: dict[str, Any] = {
        "id": document_id,
        "title": title,
        "status": status,
    }
    for key in _PROJECT_DOCUMENT_SNAPSHOT_DIGEST_KEYS:
        digest = value.get(key)
        if digest is not None and not isinstance(digest, str):
            return None
        snapshot[key] = digest
    return cast(ProjectDocumentSnapshotContext, snapshot)


def coerce_mentioned_statement_contexts(
    value: object,
) -> tuple[MentionedStatementContext, ...]:
    if not isinstance(value, list):
        return ()
    statements: list[MentionedStatementContext] = []
    for item in value:
        if not isinstance(item, dict):
            continue
        statement = _coerce_mentioned_statement(item)
        if statement is not None:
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
        or not _is_strict_int(statement_index)
        or not isinstance(name, str)
    ):
        return None
    return {
        "document_id": document_id,
        "document_title": document_title,
        "statement_index": statement_index,
        "name": name,
        "reference_names": _coerce_string_list(value.get("reference_names")),
        "used_by_names": _coerce_string_list(value.get("used_by_names")),
        "markdown_start_line": _optional_int(value.get("markdown_start_line")),
        "markdown_end_line": _optional_int(value.get("markdown_end_line")),
        "proof_markdown_start_line": _optional_int(
            value.get("proof_markdown_start_line")
        ),
        "proof_markdown_end_line": _optional_int(value.get("proof_markdown_end_line")),
    }


def _copy_optional_typed_value(
    target: CurrentPdfPageContext,
    source: dict[str, Any],
    *,
    key: str,
    expected_type: type,
) -> None:
    if key not in source:
        return
    value = source.get(key)
    if expected_type is int:
        if value is None or _is_strict_int(value):
            target[key] = value
        return
    if value is None or isinstance(value, expected_type):
        target[key] = value


def _coerce_string_list(value: object) -> list[str]:
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, str)]


def _optional_int(value: object) -> int | None:
    return value if _is_strict_int(value) else None


def _is_strict_int(value: object) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)
