from __future__ import annotations

from collections.abc import Sequence
from typing import TypeGuard
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.chat.context.current_pdf import CurrentPdfContext
from app.chat.context.generated_records import GeneratedContextRecord
from app.chat.models import ChatMessage
from app.chat.runs.document_loader import ProjectDocumentLoader
from app.statement_index.mentions import resolve_mentioned_statement_context
from app.statement_index.types import MentionedStatementContext


async def mentioned_statements_for_current_pdf(
    *,
    session: AsyncSession,
    current_pdf: CurrentPdfContext,
    document_loader: ProjectDocumentLoader,
    human_content: str,
) -> tuple[MentionedStatementContext, ...]:
    document_id = await _current_project_document_id(
        current_pdf,
        document_loader=document_loader,
    )
    if document_id is None:
        return ()
    return await resolve_mentioned_statement_context(
        session=session,
        document_id=document_id,
        text=human_content,
    )


def mentioned_statements_from_turn(
    messages: Sequence[ChatMessage],
    human_message_id: UUID,
) -> tuple[MentionedStatementContext, ...]:
    for message in messages:
        record = GeneratedContextRecord.from_message(message)
        if (
            record is None
            or record.human_message_id != human_message_id
            or record.event != "mentioned_statements"
        ):
            continue
        statements = _coerce_mentioned_statements(
            record.payload.get("mentioned_statements")
        )
        if statements:
            return statements
    return ()


def _coerce_mentioned_statements(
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


async def _current_project_document_id(
    current_pdf: CurrentPdfContext,
    *,
    document_loader: ProjectDocumentLoader,
) -> UUID | None:
    raw_document_id = current_pdf.document_id
    if not raw_document_id:
        return None
    try:
        document_id = UUID(raw_document_id)
    except (TypeError, ValueError):
        return None
    documents = await document_loader.list()
    if not any(document.id == str(document_id) for document in documents):
        return None
    return document_id


def _coerce_string_list(value: object) -> list[str]:
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, str)]


def _optional_int(value: object) -> int | None:
    return value if _is_strict_int(value) else None


def _is_strict_int(value: object) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)
