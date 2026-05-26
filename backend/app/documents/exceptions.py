from __future__ import annotations

from app.core.exceptions import ConflictError, NotFoundError


class DocumentNotFoundError(NotFoundError):
    detail = "Document not found."


class DocumentPdfNotFoundError(NotFoundError):
    detail = "Document PDF not found."


class DocumentOcrNotReadyError(ConflictError):
    detail = "Document OCR artifacts are not yet available."


class ChatAnchorNotFoundError(NotFoundError):
    detail = "Chat anchor not found."
