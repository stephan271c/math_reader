from __future__ import annotations

from dataclasses import dataclass
from typing import TypeAlias

from .artifacts.bbox_index import (
    DocumentBboxIndex,
    build_document_statement_bbox_index,
)
from .artifacts.ocr_blocks import OcrBlocksView

from .layout_region_types import LineRegion, PdfRegion
from .artifacts.pdf_line_index import (
    PdfLineIndex,
    PdfLineIndexBuildError,
    build_pdf_line_index,
)
from .resolution.resolver import LayoutRegionResolver, TextLayoutRegionResolver
from doc_processing.selection.shards import SelectionAlignmentIndex


class DocumentLayoutSourcePdfError(ValueError):
    """Source PDF bytes are required and must be readable for PDF-backed layout."""


@dataclass(frozen=True, slots=True)
class PdfBackedDocumentLayoutContext:
    bbox_index: DocumentBboxIndex | None
    region_resolver: LayoutRegionResolver


@dataclass(frozen=True, slots=True)
class TextDocumentLayoutContext:
    bbox_index: DocumentBboxIndex | None
    region_resolver: TextLayoutRegionResolver


DocumentLayoutContext: TypeAlias = (
    PdfBackedDocumentLayoutContext | TextDocumentLayoutContext
)


def build_document_layout_context(
    *,
    document_id: str,
    markdown_text: str,
    ocr_blocks: OcrBlocksView | None,
    pdf_line_index: PdfLineIndex,
    alignment_index: SelectionAlignmentIndex | None = None,
) -> PdfBackedDocumentLayoutContext:
    bbox_index = _build_bbox_index(
        document_id=document_id,
        markdown_text=markdown_text,
        ocr_blocks=ocr_blocks,
    )

    return PdfBackedDocumentLayoutContext(
        bbox_index=bbox_index,
        region_resolver=LayoutRegionResolver(
            document_markdown=markdown_text,
            bbox_index=bbox_index,
            pdf_line_index=pdf_line_index,
            alignment_index=alignment_index,
        ),
    )


def build_pdf_backed_document_layout_context(
    *,
    document_id: str,
    markdown_text: str,
    ocr_blocks: OcrBlocksView | None,
    source_pdf: bytes,
) -> PdfBackedDocumentLayoutContext:
    try:
        pdf_line_index = build_pdf_line_index(source_pdf)
    except PdfLineIndexBuildError as exc:
        raise DocumentLayoutSourcePdfError(str(exc)) from exc

    return build_document_layout_context(
        document_id=document_id,
        markdown_text=markdown_text,
        ocr_blocks=ocr_blocks,
        pdf_line_index=pdf_line_index,
    )


def build_text_document_layout_context(
    *,
    document_id: str,
    markdown_text: str,
    ocr_blocks: OcrBlocksView | None,
) -> TextDocumentLayoutContext:
    bbox_index = _build_bbox_index(
        document_id=document_id,
        markdown_text=markdown_text,
        ocr_blocks=ocr_blocks,
    )
    return TextDocumentLayoutContext(
        bbox_index=bbox_index,
        region_resolver=TextLayoutRegionResolver(
            document_markdown=markdown_text,
            bbox_index=bbox_index,
        ),
    )


def _build_bbox_index(
    *,
    document_id: str,
    markdown_text: str,
    ocr_blocks: OcrBlocksView | None,
) -> DocumentBboxIndex | None:
    return (
        build_document_statement_bbox_index(
            document_id,
            ocr_blocks,
            markdown_text=markdown_text,
        )
        if ocr_blocks is not None
        else None
    )


def resolve_span_regions(
    layout_context: PdfBackedDocumentLayoutContext,
    *,
    start: int | None,
    end: int | None,
    fallback_text: str,
    max_block_span: int,
    topk: int,
) -> tuple[list[PdfRegion], list[LineRegion]]:
    resolved = layout_context.region_resolver.resolve_regions_for_span(
        start,
        end,
        fallback_text=fallback_text,
        max_block_span=max_block_span,
        topk=topk,
    )
    return list(resolved.pdf_regions), list(resolved.line_regions)
