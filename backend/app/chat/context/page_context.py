from __future__ import annotations

from collections.abc import Sequence
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.chat.context.types import CurrentPdfPageContext
from app.chat.schemas import CurrentPdfPageInput
from app.documents.alignment.service import AlignmentIndexService
from app.documents.repositories.documents import DocumentsRepository
from app.projects.repository import ProjectsRepository
from app.projects.snapshots import ProjectDocumentSnapshot


async def resolve_current_page_context(
    *,
    session: AsyncSession,
    project_id: UUID,
    page: CurrentPdfPageInput | None,
    project_documents: Sequence[ProjectDocumentSnapshot] | None = None,
) -> CurrentPdfPageContext | None:
    if page is None:
        return None

    documents = (
        project_documents
        if project_documents is not None
        else await ProjectsRepository(session).list_document_snapshots(project_id)
    )
    document = next(
        (item for item in documents if UUID(item.id) == page.document_id),
        None,
    )
    if document is None:
        raise ValueError(
            "Current PDF page document is not linked to the thread project."
        )

    base: CurrentPdfPageContext = {
        "document_id": str(page.document_id),
        "page_index": page.page_index,
        "page_number": page.page_number,
        "markdown_start_line": None,
        "markdown_end_line": None,
        "mapping_method": None,
        "confidence": "unavailable",
    }

    if not document.has_ocr:
        return base

    source = await DocumentsRepository(session).get_page_alignment_summary_read_source(
        UUID(document.id)
    )
    if source is None:
        return base

    summary = await AlignmentIndexService().get_current_page_summary(
        source=source,
        page_index=page.page_index,
        session=session,
    )
    if summary is not None:
        return {
            **base,
            "markdown_start_line": summary["markdown_start_line"],
            "markdown_end_line": summary["markdown_end_line"],
            "mapping_method": "selection_alignment",
            "confidence": summary["confidence"],
        }
    return base


def current_page_context_key(
    page: CurrentPdfPageContext | None,
) -> tuple[str | None, int | None, int | None, int | None, str | None]:
    if page is None:
        return (None, None, None, None, None)
    return (
        page.get("document_id"),
        page.get("page_index"),
        page.get("markdown_start_line"),
        page.get("markdown_end_line"),
        page.get("mapping_method"),
    )


__all__ = [
    "current_page_context_key",
    "resolve_current_page_context",
]
