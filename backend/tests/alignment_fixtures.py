from __future__ import annotations

from dataclasses import dataclass

from doc_processing.layout.bbox_index import (
    OcrBlocksPayload,
)
from doc_processing.layout.pdf_line_index import build_pdf_line_index
from tests import ocr_source_fixtures


@dataclass(frozen=True, slots=True)
class AlignmentSourceFixture:
    markdown_text: str
    source_pdf: bytes
    ocr_blocks: OcrBlocksPayload


def alignment_source_fixture(
    markdown_text: str = "Mapped markdown.",
) -> AlignmentSourceFixture:
    source_pdf = ocr_source_fixtures.one_page_pdf_with_text(markdown_text)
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
        bbox = ocr_source_fixtures.ocr_1000_bbox_from_pdf_bbox(
            pdf_line_index,
            bbox_2d,
            page_index=pdf_line["page_index"],
        )
        page_blocks.append(
            ocr_source_fixtures.ocr_text_block(
                index=index,
                content=pdf_line["text"],
                bbox_2d=bbox,
            )
        )
    return AlignmentSourceFixture(
        markdown_text=markdown_text,
        source_pdf=source_pdf,
        ocr_blocks=[page_blocks],
    )
