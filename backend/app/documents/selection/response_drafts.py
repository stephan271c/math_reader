"""App-owned facts used to build compact resolved-selection responses.

Source offsets are zero-based half-open markdown spans, and page indices remain
zero-based PDF page indices throughout the response shape.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from uuid import UUID

from app.documents.exceptions import DocumentSelectionInvariantError
from app.documents.regions import AppLineRegion
from app.documents.schemas import (
    ResolvedSelectionResponse,
    SelectionPageRead,
    SelectionRectRead,
    SelectionResolvePageRequest,
)
from app.selection.contracts import SelectionOffsetRange
from doc_processing.selection.resolution import (
    SelectionLineRegion,
    SelectionOffsets,
    SelectionResolutionResult,
)


@dataclass(frozen=True, slots=True)
class SelectionResolvedRect:
    """Resolved selection rectangle in the OCR/alignment coordinate space."""

    x0: float
    y0: float
    x1: float
    y1: float


@dataclass(frozen=True, slots=True)
class SelectionResolvedPage:
    """Resolved rectangles grouped by zero-based PDF page index."""

    page_index: int
    rects: tuple[SelectionResolvedRect, ...]


@dataclass(frozen=True, slots=True)
class ResolvedSelectionDraft:
    """Final resolved facts before projection into the compact HTTP contract."""

    document_id: UUID
    text: str
    sentence_indices: list[int]
    source_offsets: SelectionOffsets
    line_regions: list[AppLineRegion]
    resolved_pages: list[SelectionResolvedPage] | None = None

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

        pages = self.resolved_pages or _pages_from_line_regions(self.line_regions)
        if not pages:
            pages = [
                SelectionResolvedPage(
                    page_index=page.page_index,
                    rects=tuple(
                        SelectionResolvedRect(
                            x0=rect.x0,
                            y0=rect.y0,
                            x1=rect.x1,
                            y1=rect.y1,
                        )
                        for rect in page.rects
                    ),
                )
                for page in fallback_pages
            ]
        return ResolvedSelectionResponse(
            document_id=self.document_id,
            text=self.text,
            pages=[
                SelectionPageRead(
                    page_index=page.page_index,
                    rects=[
                        SelectionRectRead(
                            x0=rect.x0,
                            y0=rect.y0,
                            x1=rect.x1,
                            y1=rect.y1,
                        )
                        for rect in page.rects
                    ],
                )
                for page in pages
            ],
            source_offsets=SelectionOffsetRange(
                start=self.source_offsets.start,
                end=self.source_offsets.end,
            ),
            sentence_indices=list(self.sentence_indices),
        )


def _pages_from_line_regions(
    regions: Sequence[AppLineRegion],
) -> list[SelectionResolvedPage]:
    pages: dict[int, list[SelectionResolvedRect]] = {}
    for region in regions:
        if region.bbox_2d is None:
            continue
        x0, y0, x1, y1 = region.bbox_2d
        pages.setdefault(region.page_index, []).append(
            SelectionResolvedRect(x0=x0, y0=y0, x1=x1, y1=y1)
        )
    return [
        SelectionResolvedPage(page_index=page_index, rects=tuple(rects))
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
