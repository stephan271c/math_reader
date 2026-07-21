"""Derive current-PDF context from one admitted workspace snapshot."""

from __future__ import annotations

from dataclasses import dataclass
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.chat.context.current_pdf import CurrentPdfContext, CurrentPdfContextKey
from app.chat.context.page_context import resolve_current_page_context
from app.chat.context.types import PdfChatContextBaseline
from app.chat.exceptions import ChatCurrentPageInvalidError
from app.chat.runs.document_loader import ProjectDocumentLoader
from app.chat.thread_workspace_state import ThreadWorkspaceState
from app.projects.snapshots import ProjectDocumentSnapshot


@dataclass(frozen=True, slots=True)
class ResolvedCurrentPdf:
    """Current-PDF context together with its admitted project document facts."""

    context: CurrentPdfContext
    active_document_id: UUID | None
    document: ProjectDocumentSnapshot | None

    def __post_init__(self) -> None:
        if self.active_document_id is None or self.document is None:
            if self.active_document_id is not None or self.document is not None:
                raise ValueError(
                    "Resolved current PDF document identity must be complete."
                )
            if self.context != CurrentPdfContext():
                raise ValueError(
                    "An empty resolved current PDF cannot carry document context."
                )
            return
        document_id = str(self.active_document_id)
        if (
            self.document.id != document_id
            or self.context.document_id != document_id
            or self.context.name != self.document.title
        ):
            raise ValueError(
                "Resolved current PDF facts do not describe the same document."
            )

    @classmethod
    def empty(cls) -> "ResolvedCurrentPdf":
        return cls(
            context=CurrentPdfContext(),
            active_document_id=None,
            document=None,
        )


async def resolve_current_pdf_for_workspace(
    *,
    session: AsyncSession,
    workspace_state: ThreadWorkspaceState,
    document_loader: ProjectDocumentLoader,
) -> ResolvedCurrentPdf:
    """Derive trusted document, page, and alignment facts from the workspace."""

    active_document_id = workspace_state.active_document_id
    if active_document_id is None:
        return ResolvedCurrentPdf.empty()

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
    return ResolvedCurrentPdf(
        context=CurrentPdfContext(
            name=document.title,
            document_id=active_document_id_text,
            page=page,
        ),
        active_document_id=active_document_id,
        document=document,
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
