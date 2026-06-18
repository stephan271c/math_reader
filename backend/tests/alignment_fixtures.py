from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import pymupdf

from doc_processing.layout.bbox_index import (
    GlmOcrTextBlock,
    OcrBlocksPayload,
    OcrTextBlockLabel,
)
from doc_processing.layout.geometry import scale_ocr_1000_bbox_to_page
from doc_processing.layout.pdf_line_index import build_pdf_line_index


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


def polygon_from_ocr_bbox(bbox: list[int]) -> list[list[int]]:
    return [
        [bbox[0], bbox[1]],
        [bbox[2], bbox[1]],
        [bbox[2], bbox[3]],
        [bbox[0], bbox[3]],
    ]


def ocr_1000_bbox_from_pdf_bbox(
    pdf_line_index: dict[str, Any],
    bbox: list[float],
    *,
    page_index: int = 0,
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


def ocr_text_block(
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
        "polygon": polygon_from_ocr_bbox(bbox),
        "content": content,
    }


def one_page_pdf_with_text(text: str) -> bytes:
    document = pymupdf.open()
    try:
        page = document.new_page(width=360, height=400)
        page.insert_text((48, 72), text, fontsize=12)
        return document.tobytes()
    finally:
        document.close()


def alignment_source_fixture(
    markdown_text: str = "Mapped markdown.",
) -> AlignmentSourceFixture:
    source_pdf = one_page_pdf_with_text(markdown_text)
    pdf_line_index = build_pdf_line_index(source_pdf)
    assert pdf_line_index is not None
    assert pdf_line_index["lines"], (
        "alignment_source_fixture requires text that renders at least one PDF line"
    )
    page_blocks = []
    for index, pdf_line in enumerate(pdf_line_index["lines"]):
        bbox_2d = pdf_line.get("bbox_2d")
        assert isinstance(bbox_2d, list) and len(bbox_2d) == 4, (
            "alignment_source_fixture requires every rendered PDF line to have "
            "bbox_2d geometry"
        )
        bbox = ocr_1000_bbox_from_pdf_bbox(
            pdf_line_index,
            bbox_2d,
            page_index=pdf_line["page_index"],
        )
        page_blocks.append(
            ocr_text_block(index=index, content=pdf_line["text"], bbox_2d=bbox)
        )
    return AlignmentSourceFixture(
        markdown_text=markdown_text,
        source_pdf=source_pdf,
        ocr_blocks=[page_blocks],
    )


def rag_chunking_source_fixture(
    statement: str = "Theorem 1. For every epsilon there exists delta.",
) -> RagChunkingSourceFixture:
    source_pdf = one_page_pdf_with_text(statement)
    line_index = build_pdf_line_index(source_pdf)
    assert line_index is not None
    assert line_index["lines"]
    statement_line = line_index["lines"][0]
    statement_bbox = ocr_1000_bbox_from_pdf_bbox(
        line_index,
        statement_line["bbox_2d"],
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
    page_meta = line_index["pages"][0]
    scaled_ocr_bbox = scale_ocr_1000_bbox_to_page(
        statement_bbox,
        page_width=page_meta["width"],
        page_height=page_meta["height"],
    )
    assert scaled_ocr_bbox is not None
    return RagChunkingSourceFixture(
        statement=statement,
        markdown=markdown,
        source_pdf=source_pdf,
        ocr_blocks=[
            [ocr_text_block(index=2, content=statement, bbox_2d=statement_bbox)]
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
            "bbox_2d": list(scaled_ocr_bbox),
        },
        expected_line_region={
            "page_index": 0,
            "bbox_2d": [float(value) for value in statement_line["bbox_2d"]],
            "block_index": 0,
            "line_index": 0,
            "global_line_index": 0,
        },
    )
