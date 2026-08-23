"""Build an invocation-local PDF chat baseline without SQL persistence."""

from __future__ import annotations

from app.chat.context.current_pdf import CurrentPdfContext
from app.chat.context.types import PdfChatContextBaseline
from app.chat.models import ChatThread
from app.chat.repository import ChatRepository
from app.chat.runs.document_loader import ProjectDocumentLoader


async def ensure_context_baseline(
    *,
    repository: ChatRepository,
    thread: ChatThread,
    current_pdf: CurrentPdfContext,
    document_loader: ProjectDocumentLoader,
) -> PdfChatContextBaseline:
    """Build the initial prompt projection; checkpoints own later continuity."""

    del repository, thread
    documents = await document_loader.list()
    return PdfChatContextBaseline(
        schema_version=PdfChatContextBaseline.SCHEMA_VERSION,
        project_document_snapshots=tuple(documents),
        initial_current_pdf=current_pdf,
    )
