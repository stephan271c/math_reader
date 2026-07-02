"""PDF artifact routes for inline serving and annotation replacement."""

from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter, Depends, File, Response, UploadFile, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.dependencies import get_session
from app.core.config import get_settings
from app.documents.pdf_uploads import ValidatedAnnotatedPdfUpload
from app.documents.repositories.artifacts import DocumentArtifactRepository
from app.documents.routes.pdf_helpers import annotation_metadata
from app.documents.repositories.documents import DocumentsRepository
from app.documents.routes.helpers import (
    require_current_pdf,
    require_source_pdf,
)
from app.documents.schemas import DocumentAnnotationMetadata

router = APIRouter()


@router.get(
    "/documents/{document_id}/pdf",
    operation_id="getDocumentPdf",
    response_class=Response,
    responses={
        status.HTTP_200_OK: {
            "description": "Document PDF bytes.",
            "content": {
                "application/pdf": {
                    "schema": {"type": "string", "format": "binary"},
                },
            },
        },
    },
)
async def get_document_pdf(
    document_id: UUID,
    session: AsyncSession = Depends(get_session),
) -> Response:
    """Serve the current PDF, preferring annotated bytes over source bytes."""
    repository = DocumentsRepository(session)
    pdf = await require_current_pdf(repository, document_id)
    return pdf.to_response()


@router.get(
    "/documents/{document_id}/pdf/original",
    operation_id="getOriginalDocumentPdf",
    response_class=Response,
    responses={
        status.HTTP_200_OK: {
            "description": "Original uploaded PDF bytes.",
            "content": {
                "application/pdf": {
                    "schema": {"type": "string", "format": "binary"},
                },
            },
        },
    },
)
async def get_original_document_pdf(
    document_id: UUID,
    session: AsyncSession = Depends(get_session),
) -> Response:
    """Serve the original source PDF uploaded for the document."""
    repository = DocumentsRepository(session)
    pdf = await require_source_pdf(repository, document_id)
    return pdf.to_response()


@router.put(
    "/documents/{document_id}/pdf/annotated",
    response_model=DocumentAnnotationMetadata,
    operation_id="saveAnnotatedDocumentPdf",
)
async def save_annotated_document_pdf(
    document_id: UUID,
    file: UploadFile = File(...),
    session: AsyncSession = Depends(get_session),
) -> DocumentAnnotationMetadata:
    """Validate and store annotated PDF bytes without replacing the source PDF."""
    repository = DocumentsRepository(session)
    artifacts = DocumentArtifactRepository(session)
    await require_source_pdf(repository, document_id)

    validated_upload = await ValidatedAnnotatedPdfUpload.from_upload(
        file,
        max_size_bytes=get_settings().pdf_upload_max_bytes,
    )
    payload = validated_upload.payload
    artifact = await artifacts.store_annotated_pdf(
        document_id=document_id,
        annotated_pdf=payload,
    )
    await session.commit()
    return annotation_metadata(document_id, artifact)


@router.delete(
    "/documents/{document_id}/pdf/annotated",
    response_model=DocumentAnnotationMetadata,
    operation_id="resetAnnotatedDocumentPdf",
)
async def reset_annotated_document_pdf(
    document_id: UUID,
    session: AsyncSession = Depends(get_session),
) -> DocumentAnnotationMetadata:
    """Remove annotated bytes and return the document's annotation metadata."""
    repository = DocumentsRepository(session)
    artifacts = DocumentArtifactRepository(session)
    await require_source_pdf(repository, document_id)

    artifact = await artifacts.clear_annotated_pdf(document_id=document_id)
    await session.commit()
    return annotation_metadata(document_id, artifact)
