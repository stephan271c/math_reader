"""Application boundary for resolving PDF selections into response payloads.

Incoming page indices are zero-based PDF page indices. This service validates
API geometry through the doc-processing selection contract before it reads the
current alignment index and builds an app response draft.
"""

from __future__ import annotations

from collections import OrderedDict
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.documents.alignment.service import AlignmentIndexService
from app.documents.alignment.sources import AlignmentReadSource
from app.documents.exceptions import DocumentSelectionUnresolvableError
from app.documents.schemas import ResolvedSelectionResponse, SelectionResolvePageRequest
from app.documents.selection.response_drafts import ResolvedSelectionDraft
from app.documents.selection.statement_expansion import expand_selection_to_statements
from doc_processing.markdown.parsing import (
    MarkdownSentenceSpan,
    split_markdown_sentences,
)
from doc_processing.selection.resolution import (
    SelectionGeometry,
    SelectionGeometryError,
    SelectionPageGeometry,
    SelectionRectGeometry,
    resolve_from_alignment_index,
)

_SENTENCE_SPAN_CACHE_MAX_ENTRIES = 8
_sentence_spans_by_generation: OrderedDict[
    tuple[UUID, UUID, int], tuple[MarkdownSentenceSpan, ...]
] = OrderedDict()


def _sentence_spans_for_source(
    source: AlignmentReadSource,
) -> tuple[MarkdownSentenceSpan, ...]:
    """Reuse sentence locations for a bounded set of canonical OCR revisions."""

    identity = (
        source.document_id,
        source.pipeline_generation_id,
        source.ocr_revision,
    )
    cached = _sentence_spans_by_generation.get(identity)
    if cached is not None:
        _sentence_spans_by_generation.move_to_end(identity)
        return cached

    spans = tuple(split_markdown_sentences(source.ocr_markdown))
    _sentence_spans_by_generation[identity] = spans
    if len(_sentence_spans_by_generation) > _SENTENCE_SPAN_CACHE_MAX_ENTRIES:
        _sentence_spans_by_generation.popitem(last=False)
    return spans


class SelectionResolutionService:
    """Resolve user selection geometry against current alignment data."""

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
            # SelectionGeometry owns duplicate-page and rectangle validation; the
            # app layer only translates the request shape into that contract.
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

        sentence_spans = _sentence_spans_for_source(source)
        result = resolve_from_alignment_index(
            alignment=alignment_index,
            pages=geometry,
            raw_text=raw_text,
            markdown_text=source.ocr_markdown,
            sentence_spans=sentence_spans,
        )
        if result is not None:
            # Statement expansion is post-processing. It never changes the
            # alignment index or the source-offset resolution policy itself.
            draft = ResolvedSelectionDraft.from_resolution_result(
                document_id=source.document_id,
                result=result,
            )
            draft = await expand_selection_to_statements(
                document_id=source.document_id,
                markdown_text=source.ocr_markdown,
                sentence_spans=sentence_spans,
                result=draft,
                session=session,
            )
            return draft.to_response(fallback_pages=pages)

        # No alignment-backed selection was found. Preserve the admitted request
        # geometry alongside the raw selected text in the compact response.
        return ResolvedSelectionDraft.raw_fallback(
            source.document_id,
            raw_text,
        ).to_response(fallback_pages=pages)
