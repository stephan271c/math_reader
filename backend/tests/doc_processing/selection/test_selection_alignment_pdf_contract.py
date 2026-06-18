"""Strict PDF/OCR page-contract tests for selection alignment."""

from __future__ import annotations

import math
from typing import Any

import pymupdf
import pytest

from doc_processing.layout.bbox_index import (
    GlmOcrTextBlock,
    OcrBlocksPayload,
    OcrTextBlockLabel,
)
from doc_processing.layout.pdf_line_index import build_pdf_line_index
from doc_processing.selection.alignment import (
    SelectionAlignmentBuildInvariantError,
    iter_selection_alignment_page_shards,
)
from doc_processing.selection.source_hashes import AlignmentSourceSnapshot


def _polygon_from_bbox(bbox: list[int]) -> list[list[int]]:
    return [
        [bbox[0], bbox[1]],
        [bbox[2], bbox[1]],
        [bbox[2], bbox[3]],
        [bbox[0], bbox[3]],
    ]


def _ocr_1000_bbox_from_pdf_bbox(
    pdf_line_index: dict[str, Any], bbox: list[float], *, page_index: int = 0
) -> list[int]:
    page = next(
        page for page in pdf_line_index["pages"] if page["page_index"] == page_index
    )
    return [
        math.floor(bbox[0] / page["width"] * 1000.0),
        math.floor(bbox[1] / page["height"] * 1000.0),
        math.ceil(bbox[2] / page["width"] * 1000.0),
        math.ceil(bbox[3] / page["height"] * 1000.0),
    ]


def _ocr_block(
    *,
    index: int,
    content: str,
    bbox_2d: list[int] | None = None,
    label: OcrTextBlockLabel = "text",
    native_label: str = "paragraph",
) -> GlmOcrTextBlock:
    bbox = list(bbox_2d) if bbox_2d is not None else [0, 0, 1000, 1000]
    return {
        "index": index,
        "label": label,
        "native_label": native_label,
        "bbox_2d": bbox,
        "polygon": _polygon_from_bbox(bbox),
        "content": content,
    }


def _build_multi_page_pdf_bytes(pages: list[list[str]]) -> bytes:
    document = pymupdf.open()
    for page_lines in pages:
        page = document.new_page(width=360, height=400)
        y = 72.0
        for line in page_lines:
            page.insert_text((48, y), line, fontsize=12)
            y += 18.0
    pdf_bytes = document.tobytes()
    document.close()
    return pdf_bytes


def _build_zero_page_pdf_bytes() -> bytes:
    return (
        b"%PDF-1.4\n"
        b"1 0 obj\n"
        b"<< /Type /Catalog /Pages 2 0 R >>\n"
        b"endobj\n"
        b"2 0 obj\n"
        b"<< /Type /Pages /Kids [] /Count 0 >>\n"
        b"endobj\n"
        b"xref\n"
        b"0 3\n"
        b"0000000000 65535 f \n"
        b"0000000009 00000 n \n"
        b"0000000058 00000 n \n"
        b"trailer\n"
        b"<< /Size 3 /Root 1 0 R >>\n"
        b"startxref\n"
        b"110\n"
        b"%%EOF\n"
    )


def test_pdf_page_without_ocr_page_fails_page_count_contract() -> None:
    pdf_bytes = _build_multi_page_pdf_bytes([["OCR-backed page."], ["PDF-only page."]])
    md = "OCR-backed page."
    blocks: OcrBlocksPayload = [[_ocr_block(index=0, content="OCR-backed page.")]]

    with pytest.raises(
        SelectionAlignmentBuildInvariantError,
        match=(r"document_id='test-doc'.*pdf_page_count=2.*ocr_page_count=1"),
    ):
        list(
            iter_selection_alignment_page_shards(
                document_id="test-doc",
                source=AlignmentSourceSnapshot(
                    markdown_text=md,
                    ocr_blocks=blocks,
                    source_pdf=pdf_bytes,
                ),
            )
        )


def test_unreadable_source_pdf_bytes_fail_fast() -> None:
    md = "OCR-backed page."
    blocks: OcrBlocksPayload = [[_ocr_block(index=0, content=md)]]

    with pytest.raises(
        SelectionAlignmentBuildInvariantError,
        match=r"requires readable source PDF for document_id='test-doc'",
    ):
        list(
            iter_selection_alignment_page_shards(
                document_id="test-doc",
                source=AlignmentSourceSnapshot(
                    markdown_text=md,
                    ocr_blocks=blocks,
                    source_pdf=b"not a readable PDF",
                ),
            )
        )


def test_zero_page_source_pdf_fails_fast() -> None:
    md = "OCR-backed page."
    blocks: OcrBlocksPayload = [[_ocr_block(index=0, content=md)]]

    with pytest.raises(
        SelectionAlignmentBuildInvariantError,
        match=(
            r"requires a source PDF with at least one page "
            r"for document_id='test-doc'"
        ),
    ):
        list(
            iter_selection_alignment_page_shards(
                document_id="test-doc",
                source=AlignmentSourceSnapshot(
                    markdown_text=md,
                    ocr_blocks=blocks,
                    source_pdf=_build_zero_page_pdf_bytes(),
                ),
            )
        )


def test_blank_pdf_page_with_non_empty_ocr_page_fails_contract() -> None:
    pdf_bytes = _build_multi_page_pdf_bytes([[]])
    md = "OCR-only text on blank PDF page."
    blocks: OcrBlocksPayload = [[_ocr_block(index=0, content=md)]]

    with pytest.raises(
        SelectionAlignmentBuildInvariantError,
        match=(
            r"document_id='test-doc'.*page_index=0|"
            r"page_index=0.*document_id='test-doc'"
        ),
    ):
        list(
            iter_selection_alignment_page_shards(
                document_id="test-doc",
                source=AlignmentSourceSnapshot(
                    markdown_text=md,
                    ocr_blocks=blocks,
                    source_pdf=pdf_bytes,
                ),
            )
        )


def test_blank_middle_pdf_page_uses_empty_ocr_page_without_fallback_records() -> None:
    page_zero = "First page aligned."
    page_two = "Third page aligned."
    pdf_bytes = _build_multi_page_pdf_bytes([[page_zero], [], [page_two]])
    pdf_line_index = build_pdf_line_index(pdf_bytes)
    assert pdf_line_index is not None
    md = f"{page_zero}\n{page_two}"
    blocks: OcrBlocksPayload = [
        [
            _ocr_block(
                index=0,
                content=page_zero,
                bbox_2d=_ocr_1000_bbox_from_pdf_bbox(
                    pdf_line_index,
                    pdf_line_index["lines"][0]["bbox_2d"],
                    page_index=0,
                ),
            )
        ],
        [],
        [
            _ocr_block(
                index=0,
                content=page_two,
                bbox_2d=_ocr_1000_bbox_from_pdf_bbox(
                    pdf_line_index,
                    pdf_line_index["lines"][1]["bbox_2d"],
                    page_index=2,
                ),
            )
        ],
    ]

    shards = list(
        iter_selection_alignment_page_shards(
            document_id="test-doc",
            source=AlignmentSourceSnapshot(
                markdown_text=md,
                ocr_blocks=blocks,
                source_pdf=pdf_bytes,
            ),
        )
    )

    assert [shard.page_index for shard in shards] == [0, 1, 2]
    assert shards[1].pdf_line_count == 0
    assert shards[1].mapped_line_count == 0
    assert shards[1].alignment_json["lines"] == []
    assert shards[1].alignment_json["build_summary"] == {
        "line_count": 0,
        "mapped_line_count": 0,
    }
    first_page_line = shards[0].alignment_json["lines"][0]
    third_page_line = shards[2].alignment_json["lines"][0]
    assert first_page_line["text"] == page_zero
    assert third_page_line["text"] == page_two
    assert first_page_line["markdown_fragments"]
    assert third_page_line["markdown_fragments"]
