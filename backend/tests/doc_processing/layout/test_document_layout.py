from __future__ import annotations

from doc_processing.layout.document_layout import build_document_layout_context


def test_document_layout_context_builds_bbox_index_for_empty_ocr_payload() -> None:
    context = build_document_layout_context(
        document_id="doc-1",
        markdown_text="",
        ocr_blocks=[],
        source_pdf=None,
    )

    assert context.bbox_index is not None
    assert context.bbox_index["mode"] == "document"
    assert context.bbox_index["blocks"] == []
