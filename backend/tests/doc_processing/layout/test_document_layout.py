from __future__ import annotations

import pymupdf
import pytest

from doc_processing.layout.document_layout import (
    DocumentLayoutSourcePdfError,
    PdfBackedDocumentLayoutContext,
    TextDocumentLayoutContext,
    build_document_layout_context,
    build_text_document_layout_context,
)
from doc_processing.layout.layout_regions import LayoutModeError


def _pdf_with_text(text: str = "PDF backed theorem.") -> bytes:
    document = pymupdf.open()
    try:
        page = document.new_page(width=360, height=400)
        if text:
            page.insert_text((48, 72), text, fontsize=12)
        return document.tobytes()
    finally:
        document.close()


def test_document_layout_context_builds_bbox_index_for_empty_ocr_payload() -> None:
    context = build_text_document_layout_context(
        document_id="doc-1",
        markdown_text="",
        ocr_blocks=[],
    )

    assert context.bbox_index is not None
    assert context.bbox_index["mode"] == "document"
    assert context.bbox_index["blocks"] == []


@pytest.mark.parametrize("source_pdf", [None, b""])
def test_pdf_backed_layout_context_rejects_missing_source_pdf(
    source_pdf: bytes | None,
) -> None:
    with pytest.raises(DocumentLayoutSourcePdfError, match="source_pdf"):
        build_document_layout_context(
            document_id="doc-1",
            markdown_text="",
            ocr_blocks=[],
            source_pdf=source_pdf,  # type: ignore[arg-type]
        )


def test_pdf_backed_layout_context_rejects_malformed_source_pdf() -> None:
    with pytest.raises(DocumentLayoutSourcePdfError, match="opened as a PDF"):
        build_document_layout_context(
            document_id="doc-1",
            markdown_text="",
            ocr_blocks=[],
            source_pdf=b"not a pdf",
        )


def test_pdf_backed_layout_context_builds_required_pdf_line_index() -> None:
    context = build_document_layout_context(
        document_id="doc-1",
        markdown_text="PDF backed theorem.",
        ocr_blocks=[],
        source_pdf=_pdf_with_text(),
    )

    assert isinstance(context, PdfBackedDocumentLayoutContext)
    assert context.region_resolver.pdf_line_index is not None
    assert context.region_resolver.pdf_line_index.pages
    assert context.region_resolver.pdf_line_index.lines


def test_text_layout_context_is_explicit_and_rejects_line_regions() -> None:
    context = build_text_document_layout_context(
        document_id="doc-1",
        markdown_text="Text only theorem.",
        ocr_blocks=[],
    )

    assert isinstance(context, TextDocumentLayoutContext)
    assert context.region_resolver.pdf_line_index is None
    with pytest.raises(LayoutModeError, match="PDF line regions require"):
        context.region_resolver.line_regions_for_span(
            0,
            len("Text only theorem."),
            fallback_text="Text only theorem.",
        )
