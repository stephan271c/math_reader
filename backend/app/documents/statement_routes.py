from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.dependencies import get_session
from app.documents.exceptions import DocumentStatementNotFoundError
from app.documents.repository import DocumentsRepository
from app.documents.route_helpers import require_basic_document
from app.documents.schemas import (
    DocumentStatementCatalogItem,
    DocumentStatementDetailRead,
)
from app.documents.statement_serialization import (
    serialize_statement_catalog_item,
    serialize_statement_detail,
)
from app.statement_index.service import StatementIndexService

router = APIRouter()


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
