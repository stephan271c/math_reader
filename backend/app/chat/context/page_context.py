"""Resolve one visible PDF page into immutable chat context."""

from __future__ import annotations

from typing import cast
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.chat.context.current_pdf import (
    CurrentPdfMarkdownConfidence,
    CurrentPdfMarkdownLineWindow,
    CurrentPdfPage,
)
from app.documents.alignment.service import AlignmentIndexService
from app.documents.repositories.documents import DocumentsRepository
from app.projects.snapshots import ProjectDocumentSnapshot


async def resolve_current_page_context(
    *,
    session: AsyncSession,
    document: ProjectDocumentSnapshot,
    page_index: int,
) -> CurrentPdfPage:
    """Resolve an optional current alignment summary without building shards."""

    unmapped = CurrentPdfPage(page_index=page_index, markdown_window=None)
    if not document.has_ocr:
        return unmapped

    source = await DocumentsRepository(session).get_page_alignment_summary_read_source(
        UUID(document.id)
    )
    if source is None:
        return unmapped

    summary = await AlignmentIndexService().get_current_page_summary(
        source=source,
        page_index=page_index,
        session=session,
    )
    if summary is None:
        return unmapped

    assert summary.markdown_start_line is not None
    assert summary.markdown_end_line is not None
    assert summary.confidence is not None
    return CurrentPdfPage(
        page_index=page_index,
        markdown_window=CurrentPdfMarkdownLineWindow(
            start_line=summary.markdown_start_line,
            end_line=summary.markdown_end_line,
            confidence=cast(CurrentPdfMarkdownConfidence, summary.confidence),
        ),
    )


__all__ = ["resolve_current_page_context"]
