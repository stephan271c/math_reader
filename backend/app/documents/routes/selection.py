from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.dependencies import get_session
from app.documents.alignment.service import SelectionAlignmentUnavailableError
from app.documents.exceptions import DocumentSelectionAlignmentUnavailableError
from app.documents.repositories.documents import DocumentsRepository
from app.documents.routes.helpers import require_selection_alignment_source
from app.documents.schemas import ResolvedSelectionResponse, SelectionResolveRequest
from app.documents.selection.resolution import SelectionResolutionService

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
    source = await require_selection_alignment_source(repository, document_id)

    service = SelectionResolutionService()
    try:
        return await service.resolve_with_alignment(
            source=source,
            pages=body.pages,
            raw_text=body.text,
            session=session,
        )
    except SelectionAlignmentUnavailableError as exc:
        raise DocumentSelectionAlignmentUnavailableError(details=exc.details) from exc
