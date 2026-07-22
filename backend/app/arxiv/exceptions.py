"""Public arXiv import failures with stable machine-readable error codes."""

from __future__ import annotations

from http import HTTPStatus

from app.core.exceptions import AppError


class InvalidArxivReferenceError(AppError):
    status_code = int(HTTPStatus.UNPROCESSABLE_ENTITY)
    code = "invalid_arxiv_reference"
    message = "The arXiv reference is invalid."


class ArxivDocumentNotFoundError(AppError):
    status_code = int(HTTPStatus.NOT_FOUND)
    code = "arxiv_document_not_found"
    message = "The requested arXiv document version was not found."


class ArxivMetadataError(AppError):
    status_code = int(HTTPStatus.SERVICE_UNAVAILABLE)
    code = "arxiv_metadata_unavailable"
    message = "arXiv metadata could not be resolved."


class ArxivPdfUnavailableError(AppError):
    status_code = int(HTTPStatus.SERVICE_UNAVAILABLE)
    code = "arxiv_pdf_unavailable"
    message = "The exact-version arXiv PDF could not be downloaded."


class ArxivDownloadTooLargeError(AppError):
    status_code = int(HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
    code = "arxiv_download_too_large"
    message = "The arXiv artifact exceeds the configured download limit."
