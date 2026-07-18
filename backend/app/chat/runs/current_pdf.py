"""Derive current-PDF context from one admitted workspace snapshot."""

from __future__ import annotations

from sqlalchemy.ext.asyncio import AsyncSession

from app.chat.context.current_pdf import CurrentPdfContext, CurrentPdfContextKey
from app.chat.context.page_context import resolve_current_page_context
from app.chat.context.types import PdfChatContextBaseline
from app.chat.exceptions import ChatCurrentPageInvalidError
from app.chat.runs.document_loader import ProjectDocumentLoader
from app.chat.thread_workspace_state import ThreadWorkspaceState


async def resolve_current_pdf_for_workspace(
    *,
    session: AsyncSession,
    workspace_state: ThreadWorkspaceState,
    document_loader: ProjectDocumentLoader,
) -> CurrentPdfContext:
    """Derive trusted document, page, and alignment facts from the workspace."""

    active_document_id = workspace_state.active_document_id
    if active_document_id is None:
        return CurrentPdfContext()

    active_document_id_text = str(active_document_id)
    document = next(
        (
            snapshot
            for snapshot in await document_loader.list()
            if snapshot.id == active_document_id_text
        ),
        None,
    )
    if document is None:
        raise ChatCurrentPageInvalidError(
            details={
                "reason": "Current PDF document is not linked to the thread project."
            }
        )

    page_number = workspace_state.page_by_document_id.get(active_document_id)
    page = (
        None
        if page_number is None
        else await resolve_current_page_context(
            session=session,
            document=document,
            page_index=page_number - 1,
        )
    )
    return CurrentPdfContext(
        name=document.title,
        document_id=active_document_id_text,
        page=page,
    )


def should_add_new_reading_position(
    *,
    current_pdf: CurrentPdfContext,
    baseline: PdfChatContextBaseline,
    latest_reading_position: CurrentPdfContext | None,
) -> bool:
    """Return whether a new turn needs a reading-position context message."""

    current_key = current_pdf.key()
    if current_pdf.is_empty():
        return False
    if current_key == baseline_current_pdf_context_key(baseline):
        return False
    if latest_reading_position is None:
        return True
    return current_key != latest_reading_position.key()


def should_preserve_or_add_replay_reading_position(
    *,
    current_pdf: CurrentPdfContext,
    baseline: PdfChatContextBaseline,
) -> bool:
    """Return whether replay should preserve a non-baseline reading position."""

    current_key = current_pdf.key()
    if current_pdf.is_empty():
        return False
    return current_key != baseline_current_pdf_context_key(baseline)


def baseline_current_pdf_context_key(
    baseline: PdfChatContextBaseline,
) -> CurrentPdfContextKey:
    return baseline.initial_current_pdf.key()
