"""Create the persisted baseline for PDF chat context.

The baseline is thread metadata: it freezes the initial project document
manifest and current-PDF state so later turns can describe only meaningful
changes from that starting point.
"""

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
    """Return the thread baseline, creating the versioned metadata if absent."""

    stored_metadata = (
        thread.metadata_json if isinstance(thread.metadata_json, dict) else {}
    )
    if "context_baseline" in stored_metadata:
        return PdfChatContextBaseline.from_metadata(stored_metadata["context_baseline"])

    documents = await document_loader.list()
    if not isinstance(thread.metadata_json, dict):
        thread.metadata_json = None
    baseline = PdfChatContextBaseline(
        schema_version=PdfChatContextBaseline.SCHEMA_VERSION,
        project_document_snapshots=tuple(documents),
        initial_current_pdf=current_pdf,
    )
    repository.set_thread_context_baseline(
        thread,
        baseline=baseline,
    )
    repository.set_thread_project_document_snapshot_ledger(
        thread,
        snapshots=documents,
    )
    return baseline
