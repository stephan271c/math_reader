"""App-owned facts used to build compact resolved-selection responses.

Source offsets are zero-based half-open markdown spans, and page indices remain
zero-based PDF page indices throughout the response shape.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from uuid import UUID

from pydantic import ValidationError

from app.documents.exceptions import DocumentSelectionInvariantError
from app.documents.regions import AppLineRegion
from app.documents.schemas import (
    ResolvedSelectionResponse,
    ResolvedSelectionPageRead,
    SelectionResolvePageRequest,
)
from app.selection.contracts import SelectionOffsetRange
from app.selection.geometry import StrictSelectionRect
from doc_processing.selection.resolution import (
    SelectionLineRegion,
    SelectionOffsets,
    SelectionResolutionResult,
)


@dataclass(frozen=True, slots=True)
class ResolvedSelectionDraft:
    """Final resolved facts before projection into the compact HTTP contract."""

    document_id: UUID
    text: str
    sentence_indices: list[int]
    source_offsets: SelectionOffsets
    line_regions: list[AppLineRegion]

    @classmethod
    def from_resolution_result(
        cls,
        *,
        document_id: UUID,
        result: SelectionResolutionResult,
    ) -> ResolvedSelectionDraft:
        """Detach the compact app facts from the resolver-owned result."""

        return cls(
            document_id=document_id,
            text=result.text,
            sentence_indices=list(result.sentence_indices),
            source_offsets=result.source_offsets,
            line_regions=[
                _app_line_region_from_selection(region)
                for region in result.line_regions
            ],
        )

    @classmethod
    def raw_fallback(cls, document_id: UUID, raw_text: str) -> ResolvedSelectionDraft:
        """Build an explicit raw-PDF-text fallback with no source anchors."""

        return cls(
            document_id=document_id,
            text=raw_text,
            sentence_indices=[],
            source_offsets=SelectionOffsets(start=None, end=None),
            line_regions=[],
        )

    def to_response(
        self,
        *,
        fallback_pages: Sequence[SelectionResolvePageRequest],
    ) -> ResolvedSelectionResponse:
        """Project final facts into the compact browser contract."""

        pages = _pages_from_line_regions(self.line_regions)
        if pages is None:
            pages = [
                ResolvedSelectionPageRead(
                    page_index=page.page_index,
                    rects=list(page.rects),
                )
                for page in fallback_pages
            ]
        return ResolvedSelectionResponse(
            document_id=self.document_id,
            text=self.text,
            pages=pages,
            source_offsets=SelectionOffsetRange(
                start=self.source_offsets.start,
                end=self.source_offsets.end,
            ),
            sentence_indices=list(self.sentence_indices),
        )


def _pages_from_line_regions(
    regions: Sequence[AppLineRegion],
) -> list[ResolvedSelectionPageRead] | None:
    if not regions:
        return None

    pages: dict[int, list[StrictSelectionRect]] = {}
    for region in regions:
        if region.bbox_2d is None:
            return None
        x0, y0, x1, y1 = region.bbox_2d
        try:
            rect = StrictSelectionRect(x0=x0, y0=y0, x1=x1, y1=y1)
        except ValidationError:
            return None
        pages.setdefault(region.page_index, []).append(rect)
    return [
        ResolvedSelectionPageRead(page_index=page_index, rects=rects)
        for page_index, rects in sorted(pages.items())
    ]


def _app_line_region_from_selection(region: SelectionLineRegion) -> AppLineRegion:
    """Convert resolver line geometry into the app response region contract."""

    if region.page_index is None:
        raise DocumentSelectionInvariantError(
            "Resolved selection line region is missing page_index."
        )
    return AppLineRegion(
        page_index=region.page_index,
        bbox_2d=region.bbox_2d,
        global_line_index=region.global_line_index,
        block_index=region.block_index,
        line_index=region.line_index,
    )
