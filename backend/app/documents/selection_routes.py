from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.dependencies import get_session
from app.documents.repository import DocumentsRepository
from app.documents.route_helpers import require_selection_document
from app.documents.schemas import ResolvedSelectionResponse, SelectionResolveRequest
from app.documents.selection_resolution import SelectionResolutionService

router = APIRouter()


@router.post(
    "/documents/{document_id}/selection/resolve",
    response_model=ResolvedSelectionResponse,
    response_model_exclude_unset=True,
    operation_id="resolveDocumentSelection",
)
async def resolve_document_selection(
    document_id: UUID,
    body: SelectionResolveRequest,
    session: AsyncSession = Depends(get_session),
) -> ResolvedSelectionResponse:
    """Resolve an EmbedPDF selection to OCR markdown sentence text."""
    repository = DocumentsRepository(session)
    document = await require_selection_document(repository, document_id)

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
