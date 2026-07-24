"""Document read routes and OCR retry handoff behavior."""

from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter, Body, Depends, Request
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.dependencies import get_session
from app.api.extraction_config import resolve_request_extraction_config
from app.core.config import get_settings
from app.core.request_id import get_request_id
from app.document_pipeline.exceptions import DocumentPipelineDispatchError
from app.documents.exceptions import DocumentNotFoundError
from app.documents.repositories.documents import DocumentsRepository
from app.documents.schemas import DocumentRead
from app.documents.serialization.documents import serialize_document
from app.ingestion.exceptions import DocumentOcrEnqueueError, DocumentRagEnqueueError
from app.ingestion.ingest import DocumentIngestService
from app.ingestion.schemas import ExtractionPipelineConfig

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
    return [serialize_document(document) for document in documents]


@router.get(
    "/documents/{document_id}",
    response_model=DocumentRead,
    operation_id="getDocument",
)
async def get_document(
    document_id: UUID, session: AsyncSession = Depends(get_session)
) -> DocumentRead:
    repository = DocumentsRepository(session)
    document = await repository.get_for_read(document_id)
    if document is None:
        raise DocumentNotFoundError()
    return serialize_document(document)


@router.post(
    "/documents/{document_id}/ocr/retry",
    response_model=DocumentRead,
    operation_id="retryDocumentOcr",
)
async def retry_document_ocr(
    document_id: UUID,
    request: Request,
    extraction_config: ExtractionPipelineConfig | None = Body(default=None),
    session: AsyncSession = Depends(get_session),
) -> DocumentRead:
    """Atomically admit one failed OCR retry or legacy repair and dispatch it.

    The pending state is committed before dispatch because OCR workers read
    artifacts through a separate session; dispatch failures are recorded on the
    document and translated to a service-unavailable API error. A concurrent
    caller that observes the committed pending state does not publish twice.
    """
    resolved_extraction_config = resolve_request_extraction_config(
        extraction_config,
        settings=get_settings(),
    )

    ingest = DocumentIngestService(session)
    preparation = await ingest.mark_ocr_pending_for_retry(document_id)
    document = preparation.document
    if preparation.should_enqueue:
        await session.commit()
        try:
            await ingest.enqueue_ocr_task(
                document_id,
                extraction_config=resolved_extraction_config,
                parent_request_id=get_request_id(request),
            )
        except DocumentPipelineDispatchError as exc:
            document = await ingest.record_ocr_enqueue_failure(document_id)
            await session.commit()
            raise DocumentOcrEnqueueError(document_id) from exc

    project_ids = await DocumentsRepository(session).list_project_ids(document_id)
    return serialize_document(document, project_ids)


@router.post(
    "/documents/{document_id}/rag/retry",
    response_model=DocumentRead,
    operation_id="retryDocumentRag",
)
async def retry_document_rag(
    document_id: UUID,
    request: Request,
    session: AsyncSession = Depends(get_session),
) -> DocumentRead:
    """Reopen failed indexing exactly once and publish the committed retry.

    Only a fully prepared ``indexing_failed`` document can transition to
    ``chunks_pending``. Pending phases are deliberately rejected rather than
    ambiguously publishing another task.
    """

    ingest = DocumentIngestService(session)
    document = await ingest.mark_rag_pending_for_retry(document_id)
    await session.commit()
    try:
        await ingest.enqueue_rag_task(
            document_id,
            parent_request_id=get_request_id(request),
        )
    except DocumentPipelineDispatchError as exc:
        document = await ingest.record_rag_enqueue_failure(document_id)
        await session.commit()
        raise DocumentRagEnqueueError(document_id) from exc

    project_ids = await DocumentsRepository(session).list_project_ids(document_id)
    return serialize_document(document, project_ids)
