from __future__ import annotations

import pymupdf
import pytest

from doc_processing.layout.document_layout import (
    DocumentLayoutSourcePdfError,
    PdfBackedDocumentLayoutContext,
    TextDocumentLayoutContext,
    build_document_layout_context,
    build_pdf_backed_document_layout_context,
    build_text_document_layout_context,
)
from doc_processing.layout.artifacts.pdf_line_index import build_pdf_line_index


def _pdf_with_text(text: str = "PDF backed theorem.") -> bytes:
    document = pymupdf.open()
    try:
        page = document.new_page(width=360, height=400)
        if text:
            page.insert_text((48, 72), text, fontsize=12)
        return document.tobytes()
    finally:
        document.close()


def _ocr_text_block(content: str) -> dict:
    return {
        "index": 0,
        "label": "text",
        "native_label": "paragraph",
        "bbox_2d": [10, 20, 100, 40],
        "polygon": [[10, 20], [100, 20], [100, 40], [10, 40]],
        "content": content,
    }


def test_document_layout_context_builds_bbox_index_for_empty_ocr_payload() -> None:
    context = build_text_document_layout_context(
        document_id="doc-1",
        markdown_text="",
        ocr_blocks=[],
    )

    assert context.bbox_index is not None
    assert context.bbox_index["mode"] == "document"
    assert context.bbox_index["blocks"] == []


def test_pdf_backed_layout_context_builds_required_pdf_line_index() -> None:
    context = build_pdf_backed_document_layout_context(
        document_id="doc-1",
        markdown_text="PDF backed theorem.",
        ocr_blocks=[],
        source_pdf=_pdf_with_text(),
    )

    assert isinstance(context, PdfBackedDocumentLayoutContext)
    assert context.region_resolver.pdf_line_index.pages
    assert context.region_resolver.pdf_line_index.lines


def test_pdf_backed_layout_context_rejects_malformed_source_pdf() -> None:
    with pytest.raises(DocumentLayoutSourcePdfError, match="opened as a PDF"):
        build_pdf_backed_document_layout_context(
            document_id="doc-1",
            markdown_text="",
            ocr_blocks=[],
            source_pdf=b"not a pdf",
        )


def test_document_layout_context_accepts_prebuilt_pdf_line_index() -> None:
    pdf_line_index = build_pdf_line_index(_pdf_with_text())

    context = build_document_layout_context(
        document_id="doc-1",
        markdown_text="PDF backed theorem.",
        ocr_blocks=[],
        pdf_line_index=pdf_line_index,
    )

    assert isinstance(context, PdfBackedDocumentLayoutContext)
    assert context.region_resolver.pdf_line_index is pdf_line_index


def test_text_layout_context_exposes_only_ocr_span_regions() -> None:
    markdown = "Text only theorem."
    context = build_text_document_layout_context(
        document_id="doc-1",
        markdown_text=markdown,
        ocr_blocks=[[_ocr_text_block(markdown)]],
    )

    assert isinstance(context, TextDocumentLayoutContext)
    assert not hasattr(context.region_resolver, "pdf_line_index")
    assert not hasattr(context.region_resolver, "pdf_page_meta")
    assert not hasattr(context.region_resolver, "regions_for_text")
    assert not hasattr(context.region_resolver, "regions_for_span")
    assert not hasattr(context.region_resolver, "line_regions_for_span")
    assert context.region_resolver.document_fragment_spans
    assert not hasattr(
        context.region_resolver.document_fragment_spans[0], "pdf_block_region"
    )
    assert not hasattr(
        context.region_resolver.document_fragment_spans[0], "line_regions"
    )
    assert (
        context.region_resolver.document_fragment_spans[0].ocr_block_region[
            "coordinate_space"
        ]
        == "ocr_1000"
    )

    ocr_regions = context.region_resolver.ocr_regions_for_span(0, len(markdown))

    assert len(ocr_regions) == 1
    assert ocr_regions[0]["coordinate_space"] == "ocr_1000"
    assert ocr_regions[0]["bbox_2d"] == [10, 20, 100, 40]
