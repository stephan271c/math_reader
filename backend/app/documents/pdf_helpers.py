from __future__ import annotations

from uuid import UUID

from fastapi import HTTPException, Response, UploadFile, status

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
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="Annotated PDF upload must be a PDF file.",
        )
    if not payload.startswith(b"%PDF"):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Annotated PDF upload does not look like a PDF.",
        )
