"""Document read routes and OCR retry handoff behavior."""

from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter, Body, Depends, Request, Response, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.dependencies import (
    get_admitted_rag_phase_dispatcher,
    get_extraction_handoff_dispatcher,
    get_metadata_phase_publisher,
    get_session,
)
from app.api.extraction_config import resolve_request_extraction_config
from app.core.request_id import get_request_id
from app.document_pipeline.exceptions import DocumentPipelineDispatchError
from app.document_pipeline.dispatch import CeleryDocumentPipelinePublisher
from app.ingestion.exceptions import DocumentMetadataEnqueueError
from app.ingestion.document_metadata import metadata_retry_reference
from app.ingestion.exceptions import DocumentOcrEnqueueError, DocumentRagEnqueueError
from app.ingestion.ingest import DocumentIngestService
from app.ingestion.ingest import record_rag_admission
from app.ingestion.extraction_config_dispatcher import ExtractionConfigHandoffDispatcher
from app.ingestion.schemas import ExtractionPipelineConfig
from app.rag.dispatch import AdmittedRAGPhasePublisher

router = APIRouter()


@router.post(
    "/documents/{document_id}/metadata/retry",
    status_code=status.HTTP_202_ACCEPTED,
    response_class=Response,
    operation_id="retryDocumentMetadataExtraction",
)
async def retry_document_metadata(
    document_id: UUID,
    request: Request,
    session: AsyncSession = Depends(get_session),
    publisher: CeleryDocumentPipelinePublisher = Depends(get_metadata_phase_publisher),
) -> Response:
    """Retry search metadata with its captured settings and current OCR source."""
    generation_id, reference = await metadata_retry_reference(session, document_id)
    await session.commit()
    try:
        await publisher.dispatch_metadata(
            document_id,
            reference,
            expected_generation_id=generation_id,
            parent_request_id=get_request_id(request),
            regenerate=False,
        )
    except DocumentPipelineDispatchError as exc:
        raise DocumentMetadataEnqueueError(document_id) from exc
    return Response(status_code=status.HTTP_202_ACCEPTED)


@router.post(
    "/documents/{document_id}/ocr/retry",
    status_code=status.HTTP_202_ACCEPTED,
    response_class=Response,
    operation_id="retryDocumentOcr",
)
async def retry_document_ocr(
    document_id: UUID,
    request: Request,
    extraction_config: ExtractionPipelineConfig | None = Body(default=None),
    session: AsyncSession = Depends(get_session),
    handoff_dispatcher: ExtractionConfigHandoffDispatcher = Depends(
        get_extraction_handoff_dispatcher
    ),
) -> Response:
    """Atomically admit initial OCR, a failed retry, or legacy repair and dispatch it.

    The pending state is committed before dispatch because OCR workers read
    artifacts through a separate session; dispatch failures are recorded on the
    document and translated to a service-unavailable API error. A concurrent
    caller that observes the committed pending state does not publish twice.
    """
    resolved_extraction_config = await resolve_request_extraction_config(
        extraction_config,
        session=session,
        settings=request.app.state.settings,
    )
    ingest = DocumentIngestService(session)
    admission = await ingest.mark_ocr_pending_for_retry(document_id)
    document = admission.document
    if admission.should_enqueue:
        await session.commit()
        try:
            await handoff_dispatcher.dispatch_ocr(
                document_id,
                extraction_config=resolved_extraction_config,
                expected_generation_id=document.pipeline_generation_id,
                parent_request_id=get_request_id(request),
            )
        except DocumentPipelineDispatchError as exc:
            await ingest.record_ocr_enqueue_failure(
                document_id,
                expected_generation_id=document.pipeline_generation_id,
            )
            await session.commit()
            raise DocumentOcrEnqueueError(document_id) from exc

    return Response(status_code=status.HTTP_202_ACCEPTED)


@router.post(
    "/documents/{document_id}/rag/retry",
    status_code=status.HTTP_202_ACCEPTED,
    response_class=Response,
    operation_id="retryDocumentRag",
)
async def retry_document_rag(
    document_id: UUID,
    request: Request,
    session: AsyncSession = Depends(get_session),
    rag_dispatcher: AdmittedRAGPhasePublisher = Depends(
        get_admitted_rag_phase_dispatcher
    ),
) -> Response:
    """Explicitly replace recoverable indexing and publish its new run token.

    Compatible completed embeddings and exact progress remain durable. A queued,
    active, or interrupted run is fenced immediately by the newly committed token.
    """

    ingest = DocumentIngestService(session)
    request_id = get_request_id(request)
    admission = await ingest.mark_rag_pending_for_retry(document_id)
    await session.commit()
    try:
        dispatch = await rag_dispatcher.dispatch(
            admission,
            parent_request_id=request_id,
        )
    except DocumentPipelineDispatchError as exc:
        await ingest.record_rag_enqueue_failure(document_id)
        await session.commit()
        raise DocumentRagEnqueueError(document_id) from exc

    await record_rag_admission(
        request.app.state.settings,
        document_id=document_id,
        request_id=request_id,
        admission=admission,
        celery_task_id=dispatch.celery_task_id if dispatch is not None else None,
    )

    return Response(status_code=status.HTTP_202_ACCEPTED)
