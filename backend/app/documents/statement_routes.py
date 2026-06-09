from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter, Body, Depends, Query, Request
from fastapi.exceptions import RequestValidationError
from pydantic import ValidationError
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.dependencies import get_session
from app.core.config import get_settings
from app.core.request_id import get_request_id
from app.documents.exceptions import DocumentStatementNotFoundError
from app.documents.repository import DocumentsRepository
from app.documents.route_helpers import require_basic_document
from app.documents.schemas import (
    DocumentRead,
    DocumentStatementCatalogItem,
    DocumentStatementDetailRead,
)
from app.documents.serialization import serialize_document
from app.ingestion.exceptions import DocumentStatementExtractionEnqueueError
from app.ingestion.ingest import DocumentIngestService
from app.ingestion.schemas import (
    ExtractionPipelineConfig,
    resolve_extraction_pipeline_config,
)
from app.documents.statement_serialization import (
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
) -> DocumentRead:
    try:
        resolved_extraction_config = resolve_extraction_pipeline_config(
            extraction_config,
            settings=get_settings(),
        )
    except ValidationError as exc:
        raise RequestValidationError(exc.errors()) from exc

    if resolved_extraction_config is None:
        raise RequestValidationError(
            [
                {
                    "loc": ("body",),
                    "msg": "Statement extraction requires LLM extraction settings.",
                    "type": "value_error",
                }
            ]
        )

    ingest = DocumentIngestService(session)
    preparation = await ingest.mark_statement_extraction_pending_for_resume(
        document_id,
    )
    document = preparation.document
    if preparation.should_enqueue:
        await session.commit()
        try:
            await ingest.enqueue_statement_extraction_task(
                document_id,
                extraction_config=resolved_extraction_config,
                force_refresh=force_refresh,
                parent_request_id=get_request_id(request),
            )
        except Exception as exc:
            document = await ingest.record_statement_extraction_enqueue_failure(
                document_id
            )
            await session.commit()
            raise DocumentStatementExtractionEnqueueError(document_id) from exc
    project_ids = await DocumentsRepository(session).list_project_ids(document.id)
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
    repository = DocumentsRepository(session)
    document = await require_basic_document(repository, document_id)

    service = StatementIndexService(session)
    statement = await service.get_statement_detail(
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
