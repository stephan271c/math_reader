from __future__ import annotations

from collections.abc import Mapping
from typing import cast

from app.chat.context.current_pdf import CurrentPdfContext
from app.chat.context.metadata_coercion import coerce_current_pdf_page_context
from app.chat.context.project_document_context_types import (
    project_documents_context_from_metadata,
)
from app.chat.context.project_documents import (
    build_project_documents_context,
)
from app.chat.context.selection_types import SelectionInput
from app.chat.context.types import CurrentPdfPageContext, PdfChatContextBaseline
from app.chat.models import ChatThread
from app.chat.runs.document_loader import ProjectDocumentLoader
from app.projects.snapshots import ProjectDocumentSnapshot

MAX_SELECTION_DOCUMENT_TITLE_CHARS = 255


class ChatContextBaselineInvalidError(RuntimeError):
    """Raised when persisted chat context baseline metadata is malformed."""


async def ensure_context_baseline(
    *,
    thread: ChatThread,
    current_pdf: CurrentPdfContext,
    current_page: CurrentPdfPageContext | None,
    document_loader: ProjectDocumentLoader,
) -> PdfChatContextBaseline:
    metadata = thread.metadata_json if isinstance(thread.metadata_json, dict) else {}
    if "context_baseline" in metadata:
        existing_baseline = pdf_chat_context_baseline_from_metadata(
            metadata.get("context_baseline")
        )
        if existing_baseline is None:
            raise ChatContextBaselineInvalidError(
                "Persisted chat context baseline metadata is invalid."
            )
        return existing_baseline

    documents = await document_loader.list()
    baseline: PdfChatContextBaseline = {
        "projectDocuments": build_project_documents_context(
            documents=documents,
            current_document_id=current_pdf.document_id,
        ),
        "projectDocumentSnapshots": [document.to_metadata() for document in documents],
        "initialCurrentPdfName": current_pdf.name,
        "initialCurrentPdfDocumentId": current_pdf.document_id,
        "initialCurrentPdfPage": current_page,
    }
    thread.metadata_json = {**metadata, "context_baseline": baseline}
    await document_loader.session.flush()
    return baseline


def pdf_chat_context_baseline_from_metadata(
    metadata: object,
) -> PdfChatContextBaseline | None:
    """Parse persisted baseline metadata, dropping unknown legacy keys."""
    if not isinstance(metadata, Mapping):
        return None

    baseline: PdfChatContextBaseline = {}
    if "projectDocuments" in metadata:
        project_documents = project_documents_context_from_metadata(
            metadata.get("projectDocuments")
        )
        if project_documents is None:
            return None
        baseline["projectDocuments"] = project_documents

    if "projectDocumentSnapshots" in metadata:
        raw_snapshots = metadata.get("projectDocumentSnapshots")
        if not isinstance(raw_snapshots, list):
            return None
        snapshots = []
        for raw_snapshot in raw_snapshots:
            snapshot = ProjectDocumentSnapshot.from_metadata(raw_snapshot)
            if snapshot is None:
                return None
            snapshots.append(snapshot.to_metadata())
        baseline["projectDocumentSnapshots"] = snapshots

    if "initialCurrentPdfName" in metadata:
        value = metadata.get("initialCurrentPdfName")
        if value is not None and not isinstance(value, str):
            return None
        baseline["initialCurrentPdfName"] = value

    if "initialCurrentPdfDocumentId" in metadata:
        value = metadata.get("initialCurrentPdfDocumentId")
        if value is not None and not isinstance(value, str):
            return None
        baseline["initialCurrentPdfDocumentId"] = value

    if "initialCurrentPdfPage" in metadata:
        raw_page = metadata.get("initialCurrentPdfPage")
        if raw_page is None:
            baseline["initialCurrentPdfPage"] = None
        else:
            page = coerce_current_pdf_page_context(raw_page)
            if page is None:
                return None
            baseline["initialCurrentPdfPage"] = page

    return baseline


def selection_with_trusted_document_title(
    selection: SelectionInput | None,
    baseline: PdfChatContextBaseline,
) -> SelectionInput | None:
    if selection is None:
        return None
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
    raw_snapshots = baseline.get("projectDocumentSnapshots")
    if not isinstance(raw_snapshots, list):
        return None
    for raw_snapshot in raw_snapshots:
        snapshot = ProjectDocumentSnapshot.from_metadata(raw_snapshot)
        if snapshot is None:
            continue
        if snapshot.id == selection["document_id"]:
            return _normalize_selection_document_title(snapshot.title)
    return None
