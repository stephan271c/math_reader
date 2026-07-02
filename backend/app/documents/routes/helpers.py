"""Shared document route guards that translate repository misses into API errors."""

from __future__ import annotations

from uuid import UUID

from app.documents.alignment.sources import AlignmentSourceOcrNotReadyError
from app.documents.exceptions import (
    DocumentNotFoundError,
    DocumentOcrNotReadyError,
    DocumentPdfNotFoundError,
)
from app.documents.repositories.documents import DocumentsRepository
from app.documents.routes.pdf_helpers import current_pdf, source_pdf


async def require_basic_document(
    repository: DocumentsRepository,
    document_id: UUID,
):
    """Require only the document row for routes that do not read artifacts."""
    document = await repository.get_basic(document_id)
    if document is None:
        raise DocumentNotFoundError()
    return document


async def require_pdf_read_document(
    repository: DocumentsRepository,
    document_id: UUID,
):
    """Load the document with PDF artifacts for byte-serving routes."""
    document = await repository.get_for_pdf_read(document_id)
    if document is None:
        raise DocumentNotFoundError()
    return document


async def require_current_pdf(
    repository: DocumentsRepository,
    document_id: UUID,
):
    """Require a servable current PDF or raise the public PDF-not-found error."""
    document = await require_pdf_read_document(repository, document_id)
    pdf = current_pdf(document)
    if pdf is None:
        raise DocumentPdfNotFoundError()
    return pdf


async def require_source_pdf(
    repository: DocumentsRepository,
    document_id: UUID,
):
    """Require the original source PDF before annotation reads or mutations."""
    document = await require_pdf_read_document(repository, document_id)
    pdf = source_pdf(document)
    if pdf is None:
        raise DocumentPdfNotFoundError()
    return pdf


async def require_alignment_read_source(
    repository: DocumentsRepository,
    document_id: UUID,
):
    """Load alignment inputs or translate OCR-not-ready into the API error."""
    try:
        source = await repository.get_alignment_read_source(document_id)
    except AlignmentSourceOcrNotReadyError as exc:
        raise DocumentOcrNotReadyError() from exc
    if source is None:
        raise DocumentNotFoundError()
    return source
