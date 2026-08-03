"""Document read routes and OCR retry handoff behavior."""

from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter, Body, Depends, Request
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.dependencies import (
    get_admitted_rag_phase_dispatcher,
    get_extraction_handoff_dispatcher,
    get_session,
)
from app.api.extraction_config import resolve_request_extraction_config
from app.core.request_id import get_request_id
from app.document_pipeline.exceptions import DocumentPipelineDispatchError
from app.documents.exceptions import DocumentNotFoundError
from app.documents.repositories.documents import DocumentsRepository
from app.documents.schemas import DocumentRead
from app.documents.serialization.documents import serialize_document
from app.ingestion.exceptions import DocumentOcrEnqueueError, DocumentRagEnqueueError
from app.ingestion.ingest import DocumentIngestService
from app.ingestion.ingest import record_rag_admission
from app.ingestion.extraction_config_dispatcher import ExtractionConfigHandoffDispatcher
from app.ingestion.schemas import ExtractionPipelineConfig
from app.rag.dispatch import AdmittedRAGPhasePublisher
from app.rag.ownership import RAGLeasePolicy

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
    handoff_dispatcher: ExtractionConfigHandoffDispatcher = Depends(
        get_extraction_handoff_dispatcher
    ),
) -> DocumentRead:
    """Atomically admit one failed OCR retry or legacy repair and dispatch it.

    The pending state is committed before dispatch because OCR workers read
    artifacts through a separate session; dispatch failures are recorded on the
    document and translated to a service-unavailable API error. A concurrent
    caller that observes the committed pending state does not publish twice.
    """
    resolved_extraction_config = resolve_request_extraction_config(
        extraction_config,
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
                expected_pipeline_generation_id=document.pipeline_generation_id,
                parent_request_id=get_request_id(request),
            )
        except DocumentPipelineDispatchError as exc:
            document = await ingest.record_ocr_enqueue_failure(
                document_id,
                expected_pipeline_generation_id=document.pipeline_generation_id,
            )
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
    rag_dispatcher: AdmittedRAGPhasePublisher = Depends(
        get_admitted_rag_phase_dispatcher
    ),
) -> DocumentRead:
    """Reopen failed or interrupted indexing and publish the committed work.

    A fully prepared ``ocr_ready``, ``indexing_failed``, or manually resumed
    ``indexing_pending`` document can transition to ``chunks_pending``. The
    conditional transition prevents duplicate requests before the worker starts.
    """

    ingest = DocumentIngestService(session)
    request_id = get_request_id(request)
    admission = await ingest.mark_rag_pending_for_retry(
        document_id,
        lease_policy=RAGLeasePolicy.from_settings(request.app.state.settings),
    )
    document = admission.document
    await session.commit()
    try:
        dispatch = (
            await rag_dispatcher.dispatch(
                admission,
                parent_request_id=request_id,
            )
            if admission.should_dispatch
            else None
        )
    except DocumentPipelineDispatchError as exc:
        document = await ingest.record_rag_enqueue_failure(document_id)
        await session.commit()
        raise DocumentRagEnqueueError(document_id) from exc

    await record_rag_admission(
        request.app.state.session_factory,
        request.app.state.settings,
        document_id=document_id,
        request_id=request_id,
        admission=admission,
        celery_task_id=dispatch.celery_task_id if dispatch is not None else None,
    )

    # Admission updates server-maintained timestamps. Refresh after the commit
    # and out-of-session enqueue diagnostics before synchronous serialization.
    await session.refresh(document)
    project_ids = await DocumentsRepository(session).list_project_ids(document_id)
    return serialize_document(document, project_ids)
