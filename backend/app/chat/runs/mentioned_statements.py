"""Resolve statement mentions that belong to the current PDF turn context."""

from __future__ import annotations

from sqlalchemy.ext.asyncio import AsyncSession

from app.chat.context.mentioned_statements_context import MentionedStatementsContext
from app.chat.runs.current_pdf import ResolvedCurrentPdf
from app.statement_index.mentions import resolve_mentioned_statement_context


async def mentioned_statements_for_current_pdf(
    *,
    session: AsyncSession,
    current_pdf: ResolvedCurrentPdf,
    human_content: str,
) -> MentionedStatementsContext | None:
    """Resolve mentions only when the current PDF maps to a project document."""

    document = current_pdf.document
    document_id = current_pdf.active_document_id
    if document is None or document_id is None:
        return None
    statements = await resolve_mentioned_statement_context(
        session=session,
        document_id=document_id,
        text=human_content,
    )
    if not statements:
        return None
    return MentionedStatementsContext(
        document_id=document.id,
        document_title=document.title,
        document_reference=document.original_filename,
        mentioned_statements=statements,
    )
