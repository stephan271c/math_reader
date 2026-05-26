from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter, Body, Depends, HTTPException, status
from fastapi.exceptions import RequestValidationError
from pydantic import ValidationError
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.dependencies import get_session
from app.core.config import get_settings
from app.documents.repository import DocumentsRepository
from app.documents.route_helpers import require_read_document
from app.documents.schemas import DocumentRead
from app.documents.serialization import serialize_document, serialize_documents
from app.ingestion.ingest import DocumentIngestService, DocumentOcrEnqueueError
from app.ingestion.schemas import (
    ExtractionPipelineConfig,
    resolve_extraction_pipeline_config,
)

router = APIRouter()


@router.get(
    "/documents",
    response_model=list[DocumentRead],
    operation_id="listDocuments",
)
async def list_documents(
    session: AsyncSession = Depends(get_session),
) -> list[DocumentRead]:
    repository = DocumentsRepository(session)
    documents = await repository.list()
    return serialize_documents(documents)


@router.get(
    "/documents/{document_id}",
    response_model=DocumentRead,
    operation_id="getDocument",
)
async def get_document(
    document_id: UUID, session: AsyncSession = Depends(get_session)
) -> DocumentRead:
    repository = DocumentsRepository(session)
    document = await require_read_document(repository, document_id)
    return serialize_document(document)


@router.post(
    "/documents/{document_id}/ocr/retry",
    response_model=DocumentRead,
    operation_id="retryDocumentOcr",
)
async def retry_document_ocr(
    document_id: UUID,
    extraction_config: ExtractionPipelineConfig | None = Body(default=None),
    session: AsyncSession = Depends(get_session),
) -> DocumentRead:
    try:
        resolved_extraction_config = resolve_extraction_pipeline_config(
            extraction_config,
            settings=get_settings(),
        )
    except ValidationError as exc:
        raise RequestValidationError(exc.errors()) from exc

    try:
        document = await DocumentIngestService(session).retry_ocr(
            document_id,
            extraction_config=resolved_extraction_config,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found.",
        ) from exc
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document PDF not found.",
        ) from exc
    except DocumentOcrEnqueueError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc

    project_ids = await DocumentsRepository(session).list_project_ids(document.id)
    return serialize_document(document, project_ids)
