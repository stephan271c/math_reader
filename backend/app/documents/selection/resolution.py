from __future__ import annotations

from sqlalchemy.ext.asyncio import AsyncSession

from app.documents.alignment.service import AlignmentIndexService
from app.documents.alignment.sources import AlignmentReadSource
from app.documents.exceptions import DocumentSelectionUnresolvableError
from app.documents.schemas import ResolvedSelectionResponse, SelectionResolvePageRequest
from app.documents.selection.response_drafts import ResolvedSelectionDraft
from app.documents.selection.statement_expansion import (
    add_statement_context_to_selection,
)
from doc_processing.selection.resolution import (
    SelectionGeometry,
    SelectionGeometryError,
    SelectionPageGeometry,
    SelectionRectGeometry,
    resolve_from_alignment_index,
)


class SelectionResolutionService:
    async def resolve_with_alignment(
        self,
        *,
        source: AlignmentReadSource,
        pages: list[SelectionResolvePageRequest],
        raw_text: str,
        session: AsyncSession,
    ) -> ResolvedSelectionResponse:
        """Resolve selection geometry, then optionally expand to statements."""
        if session is None:
            raise ValueError("resolve_with_alignment requires an AsyncSession")

        try:
            geometry = SelectionGeometry.from_pages(
                tuple(
                    SelectionPageGeometry(
                        page_index=page.page_index,
                        rects=tuple(
                            SelectionRectGeometry(
                                x0=rect.x0,
                                y0=rect.y0,
                                x1=rect.x1,
                                y1=rect.y1,
                            )
                            for rect in page.rects
                        ),
                    )
                    for page in pages
                )
            )
        except SelectionGeometryError as exc:
            raise DocumentSelectionUnresolvableError(
                "Document selection geometry is invalid.",
                details={"reason": str(exc)},
            ) from exc

        alignment_index = await AlignmentIndexService().require_current_alignment_index(
            source=source,
            page_indices=geometry.page_indices,
            session=session,
        )

        result = resolve_from_alignment_index(
            alignment=alignment_index,
            pages=geometry,
            raw_text=raw_text,
            markdown_text=source.ocr_markdown,
        )
        if result is not None:
            # Statement expansion is post-processing. It never changes the
            # alignment index or the source-offset resolution policy itself.
            draft = ResolvedSelectionDraft.from_resolution_result(
                document_id=source.document_id,
                result=result,
            )
            draft = await add_statement_context_to_selection(
                document_id=source.document_id,
                markdown_text=source.ocr_markdown,
                result=draft,
                session=session,
            )
            return draft.to_response()

        return ResolvedSelectionDraft.raw_fallback(
            source.document_id,
            raw_text,
        ).to_response()
