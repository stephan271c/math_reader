from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from doc_processing.layout.bbox_index import (
    BboxIndex,
    OcrBlocksPayload,
    build_document_statement_bbox_index,
)

from .layout_region_types import LineRegion, PdfRegion
from .layout_regions import LayoutRegionResolver
from .pdf_line_index import build_pdf_line_index


@dataclass(frozen=True, slots=True)
class DocumentLayoutContext:
    bbox_index: BboxIndex | None
    region_resolver: LayoutRegionResolver


def build_document_layout_context(
    *,
    document_id: str,
    markdown_text: str,
    ocr_blocks: OcrBlocksPayload | None,
    source_pdf: bytes | None,
) -> DocumentLayoutContext:
    bbox_index = (
        build_document_statement_bbox_index(document_id, ocr_blocks)
        if ocr_blocks is not None
        else None
    )
    pdf_line_index = build_pdf_line_index(source_pdf)
    return DocumentLayoutContext(
        bbox_index=bbox_index,
        region_resolver=LayoutRegionResolver(
            document_markdown=markdown_text,
            bbox_index=bbox_index,
            pdf_line_index=pdf_line_index,
        ),
    )


def resolve_span_regions(
    layout_context: DocumentLayoutContext,
    *,
    start: int | None,
    end: int | None,
    fallback_text: str,
    max_block_span: int,
    topk: int,
    bbox_regions: Sequence[PdfRegion] | None = None,
) -> tuple[list[PdfRegion], list[LineRegion]]:
    if bbox_regions is None:
        bbox_regions = layout_context.region_resolver.regions_for_span(
            start,
            end,
            fallback_text=fallback_text,
            max_block_span=max_block_span,
            topk=topk,
        )
    pdf_regions = list(bbox_regions)
    line_regions = layout_context.region_resolver.line_regions_for_span(
        start,
        end,
        fallback_text=fallback_text,
        bbox_regions=pdf_regions,
        topk=topk,
    )
    return pdf_regions, line_regions
