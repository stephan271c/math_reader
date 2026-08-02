"""Statement extraction control and statement-index read routes."""

from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter, Body, Depends, Query, Request
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.dependencies import get_extraction_handoff_dispatcher, get_session
from app.api.extraction_config import (
    require_request_extraction_config,
    resolve_request_extraction_config,
)
from app.core.request_id import get_request_id
from app.document_pipeline.exceptions import DocumentPipelineDispatchError
from app.documents.exceptions import DocumentStatementNotFoundError
from app.documents.repositories.documents import DocumentsRepository
from app.documents.routes.helpers import require_basic_document
from app.documents.schemas import (
    DocumentRead,
    DocumentStatementCatalogItem,
    DocumentStatementDetailRead,
)
from app.documents.serialization.documents import serialize_document
from app.ingestion.exceptions import DocumentStatementExtractionEnqueueError
from app.ingestion.ingest import DocumentIngestService
from app.ingestion.extraction_config_dispatcher import ExtractionConfigHandoffDispatcher
from app.ingestion.schemas import ExtractionPipelineConfig
from app.documents.serialization.statements import (
    serialize_statement_catalog_item,
    serialize_statement_detail,
)
from app.statement_index.service import StatementIndexService

router = APIRouter()


@router.post(
    "/documents/{document_id}/statements/resume",
    response_model=DocumentRead,
    operation_id="resumeDocumentStatements",
)
async def resume_document_statements(
    document_id: UUID,
    request: Request,
    extraction_config: ExtractionPipelineConfig | None = Body(default=None),
    force_refresh: bool = Query(default=False),
    session: AsyncSession = Depends(get_session),
    handoff_dispatcher: ExtractionConfigHandoffDispatcher = Depends(
        get_extraction_handoff_dispatcher
    ),
) -> DocumentRead:
    """Start or resume statement extraction with explicit current settings.

    OCR-ready and failed documents atomically enter pending state.
    Enqueue-capable attempts require current persisted PDF-line-index metadata.
    Already-pending documents are returned without a second enqueue. When a
    worker dispatch is needed, pending state is committed before queuing and
    dispatch failures are translated to a service-unavailable API error.
    """
    resolved_extraction_config = require_request_extraction_config(
        resolve_request_extraction_config(
            extraction_config,
            settings=request.app.state.settings,
        ),
        message="Statement extraction requires LLM extraction settings.",
    )

    ingest = DocumentIngestService(session)
    admission = await ingest.mark_statement_extraction_pending_for_resume(
        document_id,
    )
    document = admission.document
    if admission.should_enqueue:
        await session.commit()
        try:
            await handoff_dispatcher.dispatch_statements(
                document_id,
                extraction_config=resolved_extraction_config,
                force_refresh=force_refresh,
                expected_pipeline_generation_id=document.pipeline_generation_id,
                parent_request_id=get_request_id(request),
            )
        except DocumentPipelineDispatchError as exc:
            document = await ingest.record_statement_extraction_enqueue_failure(
                document_id,
                expected_pipeline_generation_id=document.pipeline_generation_id,
            )
            await session.commit()
            raise DocumentStatementExtractionEnqueueError(document_id) from exc
    project_ids = await DocumentsRepository(session).list_project_ids(document_id)
    return serialize_document(document, project_ids)


@router.get(
    "/documents/{document_id}/statement-catalog",
    response_model=list[DocumentStatementCatalogItem],
    operation_id="listDocumentStatementCatalog",
)
async def list_document_statement_catalog(
    document_id: UUID,
    session: AsyncSession = Depends(get_session),
) -> list[DocumentStatementCatalogItem]:
    """Return lightweight statement index entries for document navigation."""
    repository = DocumentsRepository(session)
    document = await require_basic_document(repository, document_id)

    service = StatementIndexService(session)
    statements = await service.list_catalog_by_document(document_id=document_id)
    return [
        serialize_statement_catalog_item(
            statement,
            document_title=document.title,
        )
        for statement in statements
    ]


@router.get(
    "/documents/{document_id}/statements/{statement_index}",
    response_model=DocumentStatementDetailRead,
    response_model_exclude_unset=True,
    operation_id="getDocumentStatementDetail",
)
async def get_document_statement_detail(
    document_id: UUID,
    statement_index: int,
    session: AsyncSession = Depends(get_session),
) -> DocumentStatementDetailRead:
    """Return one statement with statement/proof text and source locations."""
    repository = DocumentsRepository(session)
    document = await require_basic_document(repository, document_id)

    service = StatementIndexService(session)
    statement = await service.get_statement(
        document_id=document_id,
        statement_index=statement_index,
    )
    if statement is None:
        raise DocumentStatementNotFoundError(
            details={
                "document_id": str(document_id),
                "statement_index": statement_index,
            }
        )
    return serialize_statement_detail(statement, document_title=document.title)
