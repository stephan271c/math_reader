"""Selection resolution route for mapping PDF rectangles onto OCR markdown."""

from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.dependencies import get_session
from app.documents.alignment.service import AlignmentUnavailableError
from app.documents.exceptions import DocumentAlignmentUnavailableError
from app.documents.repositories.documents import DocumentsRepository
from app.documents.routes.helpers import require_alignment_read_source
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
    """Resolve an EmbedPDF selection against current alignment shards.

    The request uses zero-based page indices and PDF rectangles; the response
    exposes resolved OCR markdown plus final PDF geometry and compact source
    anchors. Missing or stale shards become document-alignment API errors.
    """
    repository = DocumentsRepository(session)
    source = await require_alignment_read_source(repository, document_id)

    service = SelectionResolutionService()
    try:
        return await service.resolve_with_alignment(
            source=source,
            pages=body.pages,
            raw_text=body.text,
            session=session,
        )
    except AlignmentUnavailableError as exc:
        raise DocumentAlignmentUnavailableError(details=exc.details) from exc
