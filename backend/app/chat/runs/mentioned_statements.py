from __future__ import annotations

from collections.abc import Sequence
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.chat.context.current_pdf import CurrentPdfContext
from app.chat.context.generated_metadata import coerce_mentioned_statement_contexts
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
        statements = coerce_mentioned_statement_contexts(
            record.payload.get("mentioned_statements")
        )
        if statements:
            return statements
    return ()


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
