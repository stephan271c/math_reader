"""Resolve statement mentions that belong to the current PDF turn context."""

from __future__ import annotations

from collections.abc import Sequence
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.chat.context.current_pdf import CurrentPdfContext
from app.chat.context.events.mentioned_statements import (
    mentioned_statements_from_generated_context_record,
)
from app.chat.context.generated_records import GeneratedContextRecord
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
    """Resolve mentions only when the current PDF maps to a project document."""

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
    generated_context_records: Sequence[GeneratedContextRecord],
    human_message_id: UUID,
) -> tuple[MentionedStatementContext, ...]:
    """Read the mentioned-statement context previously generated for a turn."""

    for record in generated_context_records:
        if (
            record.human_message_id != human_message_id
            or record.event != "mentioned_statements"
        ):
            continue
        statements = mentioned_statements_from_generated_context_record(record)
        if statements:
            return statements
    return ()


async def _current_project_document_id(
    current_pdf: CurrentPdfContext,
    *,
    document_loader: ProjectDocumentLoader,
) -> UUID | None:
    """Accept only UUID current-PDF ids that still belong to the project."""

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
