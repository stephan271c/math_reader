"""Resolve statement mentions that belong to the current PDF turn context."""

from __future__ import annotations

from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.chat.context.current_pdf import CurrentPdfContext
from app.chat.context.generated_snapshots import MentionedStatementsContextSnapshot
from app.chat.runs.document_loader import ProjectDocumentLoader
from app.projects.snapshots import ProjectDocumentSnapshot
from app.statement_index.mentions import resolve_mentioned_statement_context


async def mentioned_statements_for_current_pdf(
    *,
    session: AsyncSession,
    current_pdf: CurrentPdfContext,
    document_loader: ProjectDocumentLoader,
    human_content: str,
) -> MentionedStatementsContextSnapshot | None:
    """Resolve mentions only when the current PDF maps to a project document."""

    document = await _current_project_document(
        current_pdf,
        document_loader=document_loader,
    )
    if document is None:
        return None
    statements = await resolve_mentioned_statement_context(
        session=session,
        document_id=UUID(document.id),
        text=human_content,
    )
    if not statements:
        return None
    return MentionedStatementsContextSnapshot(
        document_id=document.id,
        document_title=document.title,
        mentioned_statements=statements,
    )


async def _current_project_document(
    current_pdf: CurrentPdfContext,
    *,
    document_loader: ProjectDocumentLoader,
) -> ProjectDocumentSnapshot | None:
    """Accept only UUID current-PDF ids that still belong to the project."""

    raw_document_id = current_pdf.document_id
    if not raw_document_id:
        return None
    try:
        document_id = UUID(raw_document_id)
    except (TypeError, ValueError):
        return None
    documents = await document_loader.list()
    return next(
        (document for document in documents if document.id == str(document_id)),
        None,
    )
