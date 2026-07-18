"""Normalize model-provided document targeting before tools touch storage.

The public tool contract accepts either project-wide retrieval, the current PDF,
or an explicit document. This module only resolves that intent; implementation
modules still enforce project membership before reading document data.
"""

from __future__ import annotations

from typing import Literal

from app.chat.context.types import PdfChatContext

RetrievalTarget = Literal["project", "current_pdf", "document"]


def resolve_retrieval_document_id(
    context: PdfChatContext,
    target: RetrievalTarget | None,
    document_id: str | None,
) -> str | None:
    """Return the optional document filter implied by the retrieval target."""

    normalized_document_id = _normalize_document_id(document_id)
    if target is None:
        return normalized_document_id

    if target == "project":
        if normalized_document_id is not None:
            raise ValueError(
                "retrieve_project_context scope='project' cannot include document_id."
            )
        return None

    if target == "current_pdf":
        if normalized_document_id is not None:
            raise ValueError(
                "retrieve_project_context scope='current_pdf' cannot include "
                "document_id."
            )
        return _resolve_current_pdf_document_id(context)

    if target == "document":
        if normalized_document_id is None:
            raise ValueError(
                "retrieve_project_context scope='document' requires document_id."
            )
        return normalized_document_id

    raise ValueError(
        "retrieve_project_context scope must be project, current_pdf, or document."
    )


def resolve_statement_search_document_id(
    context: PdfChatContext,
    document_id: str | None,
) -> str:
    """Default statement search to the current PDF because names are local."""

    normalized_document_id = _normalize_document_id(document_id)
    if normalized_document_id is not None:
        return normalized_document_id
    try:
        return _resolve_current_pdf_document_id(context)
    except ValueError as exc:
        raise ValueError(
            "statement_search requires a document_id when no current PDF is open. "
            "Provide document_id explicitly or call list_project_documents first."
        ) from exc


def resolve_read_file_document_id(
    context: PdfChatContext,
    document_id: str | None,
) -> str:
    """Default file reads to the current PDF while requiring a concrete target."""

    normalized_document_id = _normalize_document_id(document_id)
    if normalized_document_id is not None:
        return normalized_document_id
    try:
        return _resolve_current_pdf_document_id(context)
    except ValueError as exc:
        raise ValueError(
            "read_file requires a document_id when no current PDF is open. "
            "Provide document_id explicitly or call list_project_documents first."
        ) from exc


def _resolve_current_pdf_document_id(context: PdfChatContext) -> str:
    """Return the open PDF document id or raise model-actionable guidance."""

    current_document_id = _normalize_document_id(context["currentPdf"]["document_id"])
    if current_document_id is not None:
        return current_document_id
    raise ValueError(
        "No current PDF is open. Provide document_id explicitly or call "
        "list_project_documents first."
    )


def _normalize_document_id(document_id: object) -> str | None:
    if isinstance(document_id, str) and document_id.strip():
        return document_id.strip()
    return None
