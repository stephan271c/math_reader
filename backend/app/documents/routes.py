from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter, Body, Depends, HTTPException, Response, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.dependencies import get_session
from app.documents.repository import DocumentsRepository
from app.documents.schemas import DocumentRead
from app.ingestion.schemas import ExtractionPipelineConfig
from app.selection.schemas import (
    ResolvedSelectionResponse,
    SelectionResolveRequest,
)
from app.ingestion.ingest import DocumentIngestService, DocumentOcrEnqueueError
from app.selection.resolution import SelectionResolutionService

router = APIRouter()


def _serialize_document(document, project_ids: list[UUID]) -> DocumentRead:
    return DocumentRead.model_validate(document).model_copy(
        update={"project_ids": project_ids}
    )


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
    serialized: list[DocumentRead] = []
    for document in documents:
        project_ids = [link.project_id for link in document.project_links]
        if not project_ids:
            project_ids = await repository.list_project_ids(document.id)
        serialized.append(_serialize_document(document, project_ids))
    return serialized


@router.get(
    "/documents/{document_id}",
    response_model=DocumentRead,
    operation_id="getDocument",
)
async def get_document(
    document_id: UUID, session: AsyncSession = Depends(get_session)
) -> DocumentRead:
    repository = DocumentsRepository(session)
    document = await repository.get(document_id)
    if document is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Document not found."
        )
    project_ids = await repository.list_project_ids(document.id)
    return _serialize_document(document, project_ids)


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
    repository = DocumentsRepository(session)
    document = await repository.get(document_id)
    if document is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Document not found."
        )
    if document.artifact is None or document.artifact.source_pdf is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document PDF not found.",
        )

    return Response(
        content=document.artifact.source_pdf,
        media_type=document.content_type or "application/pdf",
        headers={
            "Content-Disposition": f'inline; filename="{document.original_filename}"',
        },
    )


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
        document = await DocumentIngestService(session).retry_ocr(
            document_id,
            extraction_config=extraction_config,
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
    return _serialize_document(document, project_ids)


@router.post(
    "/documents/{document_id}/selection/resolve",
    response_model=ResolvedSelectionResponse,
    operation_id="resolveDocumentSelection",
)
async def resolve_document_selection(
    document_id: UUID,
    body: SelectionResolveRequest,
    session: AsyncSession = Depends(get_session),
) -> ResolvedSelectionResponse:
    """Resolve an EmbedPDF selection to OCR markdown sentence text."""
    repository = DocumentsRepository(session)
    document = await repository.get(document_id)
    if document is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found.",
        )

    artifact = document.artifact
    if (
        artifact is None
        or artifact.ocr_markdown is None
        or artifact.ocr_blocks_json is None
    ):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Document OCR artifacts are not yet available.",
        )

    service = SelectionResolutionService()
    try:
        result = await service.resolve_with_alignment(
            document=document,
            pages=body.pages,
            raw_text=body.text,
            session=session,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc

    return ResolvedSelectionResponse(**result)
