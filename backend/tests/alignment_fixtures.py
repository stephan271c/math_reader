from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from doc_processing.layout.bbox_index import OcrBlocksPayload
from doc_processing.layout.geometry import scale_ocr_1000_bbox_to_page
from doc_processing.layout.pdf_line_index import build_pdf_line_index
from tests import ocr_source_fixtures


@dataclass(frozen=True, slots=True)
class AlignmentSourceFixture:
    markdown_text: str
    source_pdf: bytes
    ocr_blocks: OcrBlocksPayload


@dataclass(frozen=True, slots=True)
class RagChunkingSourceFixture:
    statement: str
    markdown: str
    source_pdf: bytes
    ocr_blocks: OcrBlocksPayload
    resolved_statements: dict[str, Any]
    expected_pdf_region: dict[str, Any]
    expected_line_region: dict[str, Any]


def alignment_source_fixture(
    markdown_text: str = "Mapped markdown.",
) -> AlignmentSourceFixture:
    source_pdf = ocr_source_fixtures.one_page_pdf_with_text(markdown_text)
    pdf_line_index = build_pdf_line_index(source_pdf)
    assert pdf_line_index is not None
    assert pdf_line_index.lines, (
        "alignment_source_fixture requires text that renders at least one PDF line"
    )
    page_blocks = []
    for index, pdf_line in enumerate(pdf_line_index.lines):
        bbox = ocr_source_fixtures.ocr_1000_bbox_from_pdf_bbox(
            pdf_line_index,
            pdf_line.bbox_2d,
            page_index=pdf_line.page_index,
        )
        page_blocks.append(
            ocr_source_fixtures.ocr_text_block(
                index=index,
                content=pdf_line.text,
                bbox_2d=bbox,
            )
        )
    return AlignmentSourceFixture(
        markdown_text=markdown_text,
        source_pdf=source_pdf,
        ocr_blocks=[page_blocks],
    )


def rag_chunking_source_fixture(
    statement: str = "Theorem 1. For every epsilon there exists delta.",
) -> RagChunkingSourceFixture:
    source_pdf = ocr_source_fixtures.one_page_pdf_with_text(statement)
    line_index = build_pdf_line_index(source_pdf)
    assert line_index is not None
    assert line_index.lines
    statement_line = line_index.lines[0]
    statement_bbox = ocr_source_fixtures.ocr_1000_bbox_from_pdf_bbox(
        line_index,
        statement_line.bbox_2d,
    )
    markdown = "\n".join(
        [
            "# Section",
            "",
            "Introductory text before the theorem statement.",
            "",
            statement,
            "",
            "Closing paragraph after the theorem statement.",
            "",
        ]
    )
    start = markdown.index(statement)
    page_meta = line_index.pages[0]
    scaled_ocr_bbox = scale_ocr_1000_bbox_to_page(
        statement_bbox,
        page_width=page_meta.width,
        page_height=page_meta.height,
    )
    assert scaled_ocr_bbox is not None
    return RagChunkingSourceFixture(
        statement=statement,
        markdown=markdown,
        source_pdf=source_pdf,
        ocr_blocks=[
            [
                ocr_source_fixtures.ocr_text_block(
                    index=2,
                    content=statement,
                    bbox_2d=statement_bbox,
                )
            ]
        ],
        resolved_statements={
            "statements": [
                {
                    "index": 3,
                    "type": "Theorem",
                    "author_label": "1",
                    "statement": statement,
                    "markdown_start_offset": start,
                    "markdown_end_offset": start + len(statement),
                    "pdf_regions": [],
                }
            ],
            "summary": {},
        },
        expected_pdf_region={
            "page_index": 0,
            "bbox_2d": scaled_ocr_bbox.to_list(),
        },
        expected_line_region={
            "page_index": 0,
            "bbox_2d": statement_line.bbox_2d.to_list(),
            "block_index": statement_line.block_index,
            "line_index": statement_line.line_index,
            "global_line_index": statement_line.global_line_index,
        },
    )
