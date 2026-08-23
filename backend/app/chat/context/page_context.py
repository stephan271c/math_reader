"""Resolve one visible PDF page into immutable chat context."""

from __future__ import annotations

from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.chat.context.current_pdf import (
    CurrentPdfMarkdownLineWindow,
    CurrentPdfPage,
)
from app.documents.alignment.reader import (
    AlignmentIndexReader,
    AlignmentUnavailableError,
)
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

    source = await DocumentsRepository(session).get_alignment_read_source(
        UUID(document.id)
    )
    if source is None:
        return unmapped

    try:
        index = await AlignmentIndexReader().require_current_alignment_index(
            source=source,
            page_indices={page_index},
            session=session,
        )
    except AlignmentUnavailableError:
        return unmapped
    if not index.mappings:
        return unmapped

    start = min(mapping.markdown_start for mapping in index.mappings)
    end = max(mapping.markdown_end for mapping in index.mappings)
    start_line = source.ocr_markdown.count("\n", 0, start) + 1
    end_line = source.ocr_markdown.count("\n", 0, max(start, end - 1)) + 1
    return CurrentPdfPage(
        page_index=page_index,
        markdown_window=CurrentPdfMarkdownLineWindow(
            start_line=start_line,
            end_line=end_line,
            confidence="high",
        ),
    )


__all__ = ["resolve_current_page_context"]
