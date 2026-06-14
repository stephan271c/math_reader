from __future__ import annotations

from uuid import UUID

from app.documents.exceptions import (
    ChatAnchorNotFoundError,
    DocumentNotFoundError,
    DocumentOcrNotReadyError,
    DocumentPdfNotFoundError,
)
from app.documents.chat_anchor_repository import DocumentChatAnchorRepository
from app.documents.pdf_helpers import current_pdf_content, original_pdf_content
from app.documents.repository import DocumentsRepository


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


async def require_current_pdf_document(
    repository: DocumentsRepository,
    document_id: UUID,
):
    document = await require_pdf_read_document(repository, document_id)
    content = current_pdf_content(document)
    if content is None:
        raise DocumentPdfNotFoundError()
    return document, content


async def require_source_pdf_document(
    repository: DocumentsRepository,
    document_id: UUID,
):
    document = await require_pdf_read_document(repository, document_id)
    content = original_pdf_content(document)
    if content is None:
        raise DocumentPdfNotFoundError()
    return document, content


async def require_selection_alignment_read_source(
    repository: DocumentsRepository,
    document_id: UUID,
):
    try:
        source = await repository.get_selection_alignment_read_source(document_id)
    except ValueError as exc:
        reason = str(exc)
        if (
            "requires a loaded document artifact" in reason
            or "requires loaded OCR markdown" in reason
        ):
            raise DocumentOcrNotReadyError() from exc
        raise
    if source is None:
        raise DocumentNotFoundError()
    return source


async def require_chat_anchor_for_document(
    repository: DocumentsRepository,
    chat_anchors: DocumentChatAnchorRepository,
    *,
    document_id: UUID,
    anchor_id: UUID,
):
    await require_basic_document(repository, document_id)
    anchor = await chat_anchors.get_chat_anchor(anchor_id)
    if anchor is None or anchor.document_id != document_id:
        raise ChatAnchorNotFoundError()
    return anchor
