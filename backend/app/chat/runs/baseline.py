"""Create the persisted baseline for PDF chat context.

The baseline is thread metadata: it freezes the initial project document
manifest and current-PDF state so later turns can describe only meaningful
changes from that starting point.
"""

from __future__ import annotations

from typing import cast

from app.chat.context.current_pdf import CurrentPdfContext
from app.chat.context.project_documents import build_project_documents_context
from app.chat.context.selection_types import SelectionInput, SelectionInputs
from app.chat.context.types import (
    CurrentPdfPageContext,
    PdfChatContextBaseline,
)
from app.chat.models import ChatThread
from app.chat.repository import ChatRepository
from app.chat.runs.document_loader import ProjectDocumentLoader

MAX_SELECTION_DOCUMENT_TITLE_CHARS = 255


async def ensure_context_baseline(
    *,
    repository: ChatRepository,
    thread: ChatThread,
    current_pdf: CurrentPdfContext,
    current_page: CurrentPdfPageContext | None,
    document_loader: ProjectDocumentLoader,
) -> PdfChatContextBaseline:
    """Return the thread baseline, creating the versioned metadata if absent."""

    stored_metadata = (
        thread.metadata_json if isinstance(thread.metadata_json, dict) else {}
    )
    if "context_baseline" in stored_metadata:
        return PdfChatContextBaseline.from_metadata(stored_metadata["context_baseline"])

    documents = await document_loader.list()
    baseline = PdfChatContextBaseline(
        schema_version=PdfChatContextBaseline.SCHEMA_VERSION,
        project_documents=build_project_documents_context(
            documents=documents,
            current_document_id=current_pdf.document_id,
        ),
        project_document_snapshots=tuple(documents),
        initial_current_pdf_name=current_pdf.name,
        initial_current_pdf_document_id=current_pdf.document_id,
        initial_current_pdf_page=current_page,
    )
    repository.set_thread_context_baseline(
        thread,
        baseline=baseline,
    )
    await document_loader.session.flush()
    return baseline


def selections_with_trusted_document_titles(
    selections: SelectionInputs,
    baseline: PdfChatContextBaseline,
) -> SelectionInputs:
    """Enrich every ordered member independently from baseline snapshots."""

    return [
        _selection_with_trusted_document_title(selection, baseline)
        for selection in selections
    ]


def _selection_with_trusted_document_title(
    selection: SelectionInput,
    baseline: PdfChatContextBaseline,
) -> SelectionInput:
    document_title = _trusted_selection_document_title(
        selection,
        baseline,
    ) or _normalize_selection_document_title(selection.get("document_title"))
    enriched = dict(selection)
    if document_title is None:
        enriched.pop("document_title", None)
    else:
        enriched["document_title"] = document_title
    return cast(SelectionInput, enriched)


def _normalize_selection_document_title(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    title = " ".join(value.split())
    if not title:
        return None
    return title[:MAX_SELECTION_DOCUMENT_TITLE_CHARS]


def _trusted_selection_document_title(
    selection: SelectionInput,
    baseline: PdfChatContextBaseline,
) -> str | None:
    for snapshot in baseline.project_document_snapshots:
        if snapshot.id == selection["document_id"]:
            return _normalize_selection_document_title(snapshot.title)
    return None
