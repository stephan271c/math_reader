"""Strict PDF/OCR page-contract tests for alignment."""

from __future__ import annotations

from uuid import UUID

import pymupdf
import pytest

from doc_processing.layout.artifacts.ocr_blocks import OcrBlocksPayload, OcrImageBlock
from doc_processing.layout.artifacts.ocr_content import CanonicalOcrContent
from doc_processing.layout.artifacts.pdf_line_index import (
    PdfLineIndex,
    PdfLineIndexBuildError,
    build_pdf_line_index,
)
from doc_processing.selection.alignment import (
    AlignmentSourceUnsupportedError,
    iter_alignment_page_shards,
)
from doc_processing.selection.alignment_source import AlignmentSourceSnapshot
from doc_processing.selection.shards import SelectionAlignmentIndex
from tests.ocr_source_fixtures import (
    ocr_1000_bbox_from_pdf_bbox,
    ocr_text_block,
    polygon_from_ocr_bbox,
)

_GENERATION_ID = UUID("00000000-0000-4000-8000-000000000001")


def _image_block(*, index: int, bbox_2d: list[int]) -> OcrImageBlock:
    return {
        "index": index,
        "label": "image",
        "native_label": "figure",
        "bbox_2d": bbox_2d,
        "polygon": polygon_from_ocr_bbox(bbox_2d),
        "content": None,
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
    blocks: OcrBlocksPayload = [[ocr_text_block(index=0, content="OCR-backed page.")]]

    with pytest.raises(
        AlignmentSourceUnsupportedError,
        match=(r"document_id='test-doc'.*pdf_page_count=2.*ocr_page_count=1"),
    ):
        list(
            iter_alignment_page_shards(
                document_id="test-doc",
                source=AlignmentSourceSnapshot(
                    pipeline_generation_id=_GENERATION_ID,
                    content=CanonicalOcrContent(
                        markdown=md,
                        blocks=blocks,
                    ),
                ),
                pdf_line_index=build_pdf_line_index(pdf_bytes),
            )
        )


def test_unreadable_source_pdf_bytes_fail_fast() -> None:
    md = "OCR-backed page."
    blocks: OcrBlocksPayload = [[ocr_text_block(index=0, content=md)]]

    with pytest.raises(
        PdfLineIndexBuildError,
        match=r"could not be opened",
    ):
        list(
            iter_alignment_page_shards(
                document_id="test-doc",
                source=AlignmentSourceSnapshot(
                    pipeline_generation_id=_GENERATION_ID,
                    content=CanonicalOcrContent(
                        markdown=md,
                        blocks=blocks,
                    ),
                ),
                pdf_line_index=build_pdf_line_index(b"not a readable PDF"),
            )
        )


def test_zero_page_source_pdf_fails_fast() -> None:
    md = "OCR-backed page."
    blocks: OcrBlocksPayload = [[ocr_text_block(index=0, content=md)]]

    with pytest.raises(
        AlignmentSourceUnsupportedError,
        match=r"pdf_page_count=0.*ocr_page_count=1",
    ):
        list(
            iter_alignment_page_shards(
                document_id="test-doc",
                source=AlignmentSourceSnapshot(
                    pipeline_generation_id=_GENERATION_ID,
                    content=CanonicalOcrContent(
                        markdown=md,
                        blocks=blocks,
                    ),
                ),
                pdf_line_index=PdfLineIndex(pages=[], lines=[]),
            )
        )


def test_blank_pdf_page_with_non_empty_ocr_page_uses_block_geometry() -> None:
    pdf_bytes = _build_multi_page_pdf_bytes([[]])
    md = "OCR-only text on blank PDF page."
    blocks: OcrBlocksPayload = [
        [ocr_text_block(index=0, content=md, bbox_2d=[100, 100, 900, 180])]
    ]

    shards = list(
        iter_alignment_page_shards(
            document_id="test-doc",
            source=AlignmentSourceSnapshot(
                pipeline_generation_id=_GENERATION_ID,
                content=CanonicalOcrContent(markdown=md, blocks=blocks),
            ),
            pdf_line_index=build_pdf_line_index(pdf_bytes),
        )
    )

    assert len(shards) == 1
    assert shards[0].alignment_json["mappings"] == [
        {
            "markdown_start": 0,
            "markdown_end": len(md),
            "global_pdf_line_index": None,
            "page_index": 0,
            "inferred_bbox": [36.0, 40.0, 324.0, 72.0],
        }
    ]


def test_fully_unmatched_ocr_page_uses_page_owned_markdown_and_block_geometry() -> None:
    pdf_bytes = _build_multi_page_pdf_bytes([[]])
    markdown = "Normalized Markdown absent from the OCR block."
    blocks: OcrBlocksPayload = [
        [
            ocr_text_block(
                index=0,
                content="Completely different OCR source text.",
                bbox_2d=[100, 200, 900, 400],
            )
        ]
    ]

    [shard] = list(
        iter_alignment_page_shards(
            document_id="test-doc",
            source=AlignmentSourceSnapshot(
                pipeline_generation_id=_GENERATION_ID,
                content=CanonicalOcrContent(markdown=markdown, blocks=blocks),
            ),
            pdf_line_index=build_pdf_line_index(pdf_bytes),
        )
    )

    assert shard.alignment_json["mappings"] == [
        {
            "markdown_start": 0,
            "markdown_end": len(markdown),
            "global_pdf_line_index": None,
            "page_index": 0,
            "inferred_bbox": [36.0, 80.0, 324.0, 160.0],
        }
    ]


def test_consecutive_fully_unmatched_pages_partition_markdown_monotonically() -> None:
    pdf_bytes = _build_multi_page_pdf_bytes([[], [], []])
    markdown = "alpha middle omega"
    blocks: OcrBlocksPayload = [
        [
            ocr_text_block(
                index=0,
                content=f"unmatched page source {page_index}",
                bbox_2d=[100, 100 + 100 * page_index, 900, 200 + 100 * page_index],
            )
        ]
        for page_index in range(3)
    ]

    shards = list(
        iter_alignment_page_shards(
            document_id="test-doc",
            source=AlignmentSourceSnapshot(
                pipeline_generation_id=_GENERATION_ID,
                content=CanonicalOcrContent(markdown=markdown, blocks=blocks),
            ),
            pdf_line_index=build_pdf_line_index(pdf_bytes),
        )
    )

    mappings = [shard.alignment_json["mappings"][0] for shard in shards]
    assert [mapping["page_index"] for mapping in mappings] == [0, 1, 2]
    assert mappings[0]["markdown_start"] == 0
    assert mappings[-1]["markdown_end"] == len(markdown)
    assert all(
        left["markdown_end"] <= right["markdown_start"]
        and left["markdown_start"] < left["markdown_end"]
        and not markdown[left["markdown_end"] : right["markdown_start"]].strip()
        for left, right in zip(mappings, mappings[1:])
    )
    assert mappings[-1]["markdown_start"] < mappings[-1]["markdown_end"]

    [resolved] = SelectionAlignmentIndex.from_page_shards(
        shards
    ).resolve_markdown_spans(((0, len(markdown)),))
    assert [region["page_index"] for region in resolved.pdf_regions] == [0, 1, 2]


def test_mixed_text_and_image_blocks_do_not_distort_text_ownership() -> None:
    pdf_bytes = _build_multi_page_pdf_bytes([[]])
    markdown = "Exact OCR text"
    blocks: OcrBlocksPayload = [
        [
            ocr_text_block(
                index=0,
                content=markdown,
                bbox_2d=[100, 100, 900, 200],
            ),
            _image_block(index=1, bbox_2d=[200, 300, 800, 700]),
        ]
    ]

    [shard] = list(
        iter_alignment_page_shards(
            document_id="test-doc",
            source=AlignmentSourceSnapshot(
                pipeline_generation_id=_GENERATION_ID,
                content=CanonicalOcrContent(markdown=markdown, blocks=blocks),
            ),
            pdf_line_index=build_pdf_line_index(pdf_bytes),
        )
    )

    [mapping] = shard.alignment_json["mappings"]
    assert (mapping["markdown_start"], mapping["markdown_end"]) == (0, len(markdown))


def test_image_only_page_uses_image_bbox_as_bounded_geometry() -> None:
    pdf_bytes = _build_multi_page_pdf_bytes([[], []])
    first_page = "First page text"
    image_caption = "Image-derived Markdown caption"
    markdown = f"{first_page}\n{image_caption}"
    blocks: OcrBlocksPayload = [
        [ocr_text_block(index=0, content=first_page)],
        [_image_block(index=0, bbox_2d=[200, 250, 800, 750])],
    ]

    shards = list(
        iter_alignment_page_shards(
            document_id="test-doc",
            source=AlignmentSourceSnapshot(
                pipeline_generation_id=_GENERATION_ID,
                content=CanonicalOcrContent(markdown=markdown, blocks=blocks),
            ),
            pdf_line_index=build_pdf_line_index(pdf_bytes),
        )
    )

    assert shards[1].alignment_json["mappings"] == [
        {
            "markdown_start": markdown.index(image_caption),
            "markdown_end": len(markdown),
            "global_pdf_line_index": None,
            "page_index": 1,
            "inferred_bbox": [72.0, 100.0, 288.0, 300.0],
        }
    ]
    [resolved] = SelectionAlignmentIndex.from_page_shards(
        shards
    ).resolve_markdown_spans(((markdown.index(image_caption), len(markdown)),))
    assert [region["page_index"] for region in resolved.pdf_regions] == [1]


def test_blank_middle_pdf_page_uses_empty_ocr_page_without_fallback_records() -> None:
    page_zero = "First page aligned."
    page_two = "Third page aligned."
    pdf_bytes = _build_multi_page_pdf_bytes([[page_zero], [], [page_two]])
    pdf_line_index = build_pdf_line_index(pdf_bytes)
    md = f"{page_zero}\n{page_two}"
    blocks: OcrBlocksPayload = [
        [
            ocr_text_block(
                index=0,
                content=page_zero,
                bbox_2d=ocr_1000_bbox_from_pdf_bbox(
                    pdf_line_index,
                    pdf_line_index.lines[0].bbox_2d,
                    page_index=0,
                ),
            )
        ],
        [],
        [
            ocr_text_block(
                index=0,
                content=page_two,
                bbox_2d=ocr_1000_bbox_from_pdf_bbox(
                    pdf_line_index,
                    pdf_line_index.lines[1].bbox_2d,
                    page_index=2,
                ),
            )
        ],
    ]

    shards = list(
        iter_alignment_page_shards(
            document_id="test-doc",
            source=AlignmentSourceSnapshot(
                pipeline_generation_id=_GENERATION_ID,
                content=CanonicalOcrContent(
                    markdown=md,
                    blocks=blocks,
                ),
            ),
            pdf_line_index=pdf_line_index,
        )
    )

    assert [shard.page_index for shard in shards] == [0, 1, 2]
    assert shards[1].lines == ()
    assert shards[1].alignment_json == {"version": 6, "mappings": []}
    assert shards[0].lines[0].text == page_zero
    assert shards[2].lines[0].text == page_two
    assert shards[0].mappings
    assert shards[2].mappings
