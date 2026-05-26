from __future__ import annotations

from uuid import UUID

from fastapi import HTTPException, status

from app.documents.pdf_helpers import current_pdf_content, original_pdf_content
from app.documents.repository import DocumentsRepository

DOCUMENT_NOT_FOUND = "Document not found."
DOCUMENT_PDF_NOT_FOUND = "Document PDF not found."
DOCUMENT_OCR_NOT_READY = "Document OCR artifacts are not yet available."
CHAT_ANCHOR_NOT_FOUND = "Chat anchor not found."


def _document_not_found() -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_404_NOT_FOUND,
        detail=DOCUMENT_NOT_FOUND,
    )


def _document_pdf_not_found() -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_404_NOT_FOUND,
        detail=DOCUMENT_PDF_NOT_FOUND,
    )


async def require_basic_document(
    repository: DocumentsRepository,
    document_id: UUID,
):
    document = await repository.get_basic(document_id)
    if document is None:
        raise _document_not_found()
    return document


async def require_read_document(
    repository: DocumentsRepository,
    document_id: UUID,
):
    document = await repository.get_for_read(document_id)
    if document is None:
        raise _document_not_found()
    return document


async def require_pdf_read_document(
    repository: DocumentsRepository,
    document_id: UUID,
):
    document = await repository.get_for_pdf_read(document_id)
    if document is None:
        raise _document_not_found()
    return document


async def require_current_pdf_document(
    repository: DocumentsRepository,
    document_id: UUID,
):
    document = await require_pdf_read_document(repository, document_id)
    content = current_pdf_content(document)
    if content is None:
        raise _document_pdf_not_found()
    return document, content


async def require_source_pdf_document(
    repository: DocumentsRepository,
    document_id: UUID,
):
    document = await require_pdf_read_document(repository, document_id)
    content = original_pdf_content(document)
    if content is None:
        raise _document_pdf_not_found()
    return document, content


async def require_selection_document(
    repository: DocumentsRepository,
    document_id: UUID,
):
    document = await repository.get_for_selection_resolution(document_id)
    if document is None:
        raise _document_not_found()
    if document.artifact is None or document.artifact.ocr_markdown is None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=DOCUMENT_OCR_NOT_READY,
        )
    return document


async def require_chat_anchor_for_document(
    repository: DocumentsRepository,
    *,
    document_id: UUID,
    anchor_id: UUID,
):
    await require_basic_document(repository, document_id)
    anchor = await repository.get_chat_anchor(anchor_id)
    if anchor is None or anchor.document_id != document_id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=CHAT_ANCHOR_NOT_FOUND,
        )
    return anchor
