"""Document-domain errors translated to HTTP responses at the API boundary."""

from __future__ import annotations

from http import HTTPStatus

from app.core.exceptions import (
    AppError,
    ConflictError,
    NotFoundError,
    UnprocessableEntityError,
)


class DocumentNotFoundError(NotFoundError):
    code = "document_not_found"
    message = "Document not found."


class DocumentFilenameConflictError(ConflictError):
    code = "document_filename_conflict"
    message = "A document with this filename already exists in this project."


class DocumentPdfNotFoundError(NotFoundError):
    code = "document_pdf_not_found"
    message = "Document PDF not found."


class DocumentOcrNotReadyError(ConflictError):
    code = "document_ocr_not_ready"
    message = "Document OCR artifacts are not yet available."


class DocumentAnnotationRevisionConflictError(ConflictError):
    code = "document_annotation_revision_conflict"
    message = "Document annotations changed since they were loaded."


class DocumentAnnotationPayloadTooLargeError(AppError):
    status_code = int(HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
    code = "document_annotation_payload_too_large"
    message = "Document annotation payload exceeds the maximum allowed size."


class DocumentOcrRetryNotAllowedError(ConflictError):
    code = "document_ocr_retry_not_allowed"
    message = "Document OCR cannot be retried from its current state."


class DocumentStatementExtractionNotResumableError(ConflictError):
    code = "document_statement_extraction_not_resumable"
    message = "Document statement extraction cannot be resumed from its current status."


class DocumentRagRetryNotAllowedError(ConflictError):
    code = "document_rag_retry_not_allowed"
    message = "Document indexing cannot be retried from its current state."


class DocumentMetadataRetryNotAllowedError(ConflictError):
    code = "document_metadata_retry_not_allowed"
    message = "Document search metadata requires persisted OCR and captured extraction settings."


class DocumentChatAnchorCursorInvalidError(UnprocessableEntityError):
    code = "document_chat_anchor_cursor_invalid"
    message = "Chat anchor cursor is invalid for this page range."


class DocumentChatAnchorPageRangeInvalidError(UnprocessableEntityError):
    code = "document_chat_anchor_page_range_invalid"
    message = "Chat anchor page range is invalid or exceeds the maximum size."


class ThreadSelectionHighlightCursorInvalidError(UnprocessableEntityError):
    code = "thread_selection_highlight_cursor_invalid"
    message = "Thread selection highlight cursor is invalid for this scope."


class DocumentStatementNotFoundError(NotFoundError):
    code = "document_statement_not_found"
    message = "Statement not found."


class DocumentSelectionGeometryInvalidError(UnprocessableEntityError):
    code = "document_selection_geometry_invalid"
    message = "Document selection geometry is invalid."


class DocumentSelectionInvariantError(ValueError):
    """Current app-owned document selection data is malformed."""


class DocumentAlignmentUnavailableError(ConflictError):
    code = "document_alignment_unavailable"
    message = "Document alignment is not yet available."


class InvalidPdfUploadError(AppError):
    """Raised when source PDF bytes fail upload boundary checks."""

    status_code = int(HTTPStatus.UNPROCESSABLE_ENTITY)
    code = "invalid_pdf_upload"
    message = "Source PDF upload is invalid."

    def __init__(
        self,
        message: str | None = None,
        *,
        reason: str,
        status_code: int | None = None,
    ) -> None:
        if status_code is not None:
            self.status_code = status_code
        super().__init__(message, details={"reason": reason})
