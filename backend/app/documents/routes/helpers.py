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
    document = await repository.get_basic(document_id)
    if document is None:
        raise DocumentNotFoundError()
    return document


async def require_read_document(
    repository: DocumentsRepository,
    document_id: UUID,
):
    document = await repository.get_for_read(document_id)
    if document is None:
        raise DocumentNotFoundError()
    return document


async def require_pdf_read_document(
    repository: DocumentsRepository,
    document_id: UUID,
):
    document = await repository.get_for_pdf_read(document_id)
    if document is None:
        raise DocumentNotFoundError()
    return document


async def require_current_pdf(
    repository: DocumentsRepository,
    document_id: UUID,
):
    document = await require_pdf_read_document(repository, document_id)
    pdf = current_pdf(document)
    if pdf is None:
        raise DocumentPdfNotFoundError()
    return pdf


async def require_source_pdf(
    repository: DocumentsRepository,
    document_id: UUID,
):
    document = await require_pdf_read_document(repository, document_id)
    pdf = source_pdf(document)
    if pdf is None:
        raise DocumentPdfNotFoundError()
    return pdf


async def require_source_pdf_available(
    repository: DocumentsRepository,
    document_id: UUID,
):
    document = await require_pdf_read_document(repository, document_id)
    content = None if document.artifact is None else document.artifact.source_pdf
    if content is None:
        raise DocumentPdfNotFoundError()
    return document


async def require_alignment_read_source(
    repository: DocumentsRepository,
    document_id: UUID,
):
    try:
        source = await repository.get_alignment_read_source(document_id)
    except AlignmentSourceOcrNotReadyError as exc:
        raise DocumentOcrNotReadyError() from exc
    if source is None:
        raise DocumentNotFoundError()
    return source
