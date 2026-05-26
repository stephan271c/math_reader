from __future__ import annotations

from http import HTTPStatus
from uuid import UUID

from fastapi import Response, UploadFile

from app.documents.exceptions import InvalidPdfUploadError
from app.documents.schemas import DocumentAnnotationMetadata


def annotation_metadata(document_id: UUID, artifact) -> DocumentAnnotationMetadata:
    return DocumentAnnotationMetadata(
        document_id=document_id,
        annotation_revision=artifact.annotation_revision,
        annotated_pdf_sha256=artifact.annotated_pdf_sha256,
        has_annotated_pdf=artifact.annotated_pdf is not None,
    )


def current_pdf_content(document) -> bytes | None:
    if document.artifact is None:
        return None
    return document.artifact.annotated_pdf or document.artifact.source_pdf


def original_pdf_content(document) -> bytes | None:
    if document.artifact is None:
        return None
    return document.artifact.source_pdf


def pdf_response(*, document, content: bytes) -> Response:
    return Response(
        content=content,
        media_type=document.content_type or "application/pdf",
        headers={
            "Content-Disposition": f'inline; filename="{document.original_filename}"',
        },
    )


def validate_pdf_upload(upload: UploadFile, payload: bytes) -> None:
    content_type = (upload.content_type or "").lower()
    filename = (upload.filename or "").lower()
    if content_type not in {"application/pdf", "application/octet-stream"} and not (
        filename.endswith(".pdf")
    ):
        raise InvalidPdfUploadError(
            "Annotated PDF upload must be a PDF file.",
            reason="unsupported_media_type",
            status_code=int(HTTPStatus.UNSUPPORTED_MEDIA_TYPE),
        )
    if not payload.startswith(b"%PDF"):
        raise InvalidPdfUploadError(
            "Annotated PDF upload does not look like a PDF.",
            reason="invalid_pdf_signature",
            status_code=int(HTTPStatus.UNPROCESSABLE_ENTITY),
        )
