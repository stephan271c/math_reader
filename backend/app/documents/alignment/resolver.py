"""Application boundary for batched Markdown-range geometry resolution."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession

from app.documents.alignment.reader import (
    AlignmentIndexReader,
    AlignmentInvariantError,
    AlignmentUnavailableError,
)
from app.documents.regions import (
    AppLineRegion,
    AppPdfRegion,
    normalize_line_regions_for_app,
    normalize_pdf_regions_for_app,
)
from app.documents.repositories.documents import DocumentsRepository


@dataclass(frozen=True, slots=True)
class MarkdownGeometrySpan:
    start: int
    end: int

    def __post_init__(self) -> None:
        if (
            not isinstance(self.start, int)
            or isinstance(self.start, bool)
            or not isinstance(self.end, int)
            or isinstance(self.end, bool)
            or self.start < 0
            or self.start >= self.end
        ):
            raise ValueError("Markdown geometry spans require 0 <= start < end")


@dataclass(frozen=True, slots=True)
class ResolvedMarkdownGeometry:
    span: MarkdownGeometrySpan
    pdf_regions: tuple[AppPdfRegion, ...]
    line_regions: tuple[AppLineRegion, ...]


async def resolve_geometry_for_markdown_spans(
    document_id: UUID,
    spans: Sequence[MarkdownGeometrySpan | tuple[int, int]],
    *,
    session: AsyncSession,
    expected_ocr_revision: int | None = None,
) -> tuple[ResolvedMarkdownGeometry, ...]:
    """Resolve ranges only against the requested current OCR revision."""

    normalized = tuple(
        item if isinstance(item, MarkdownGeometrySpan) else MarkdownGeometrySpan(*item)
        for item in spans
    )
    if not normalized:
        return ()
    source = await DocumentsRepository(session).get_alignment_read_source(document_id)
    if source is None:
        raise AlignmentUnavailableError(
            requested_page_indices=[],
            missing_page_indices=[],
            stale_page_indices=[],
        )
    if (
        expected_ocr_revision is not None
        and source.ocr_revision != expected_ocr_revision
    ):
        raise AlignmentUnavailableError(
            requested_page_indices=[],
            missing_page_indices=[],
            stale_page_indices=[],
        )
    index = await AlignmentIndexReader().require_current_document_alignment_index(
        source=source,
        session=session,
    )
    resolved = index.resolve_markdown_spans(
        tuple((span.start, span.end) for span in normalized)
    )
    unresolved = [
        span
        for span, item in zip(normalized, resolved, strict=True)
        if not item.pdf_regions or not item.line_regions
    ]
    if unresolved:
        raise AlignmentInvariantError(
            "Current alignment does not provide drawable geometry for Markdown "
            f"spans {[(span.start, span.end) for span in unresolved]!r}."
        )
    return tuple(
        ResolvedMarkdownGeometry(
            span=span,
            pdf_regions=tuple(
                normalize_pdf_regions_for_app(
                    list(item.pdf_regions), field_name="alignment pdf regions"
                )
            ),
            line_regions=tuple(
                normalize_line_regions_for_app(
                    list(item.line_regions), field_name="alignment line regions"
                )
            ),
        )
        for span, item in zip(normalized, resolved, strict=True)
    )


__all__ = [
    "MarkdownGeometrySpan",
    "ResolvedMarkdownGeometry",
    "resolve_geometry_for_markdown_spans",
]
