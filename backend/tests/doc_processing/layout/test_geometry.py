from __future__ import annotations

from typing import get_type_hints

from doc_processing.layout import geometry
from doc_processing.layout.geometry import line_regions_within_page_ratio
from doc_processing.layout.pdf_line_index import PdfLineIndex, PdfPageMeta


def _pdf_line_index(*, page_height: float = 400.0) -> PdfLineIndex:
    return PdfLineIndex(
        pages=[PdfPageMeta(page_index=0, width=300.0, height=page_height)],
        lines=[],
        page_to_lines={0: []},
    )


def test_line_regions_within_page_ratio_requires_pdf_line_index_type() -> None:
    ratio_hints = get_type_hints(line_regions_within_page_ratio)
    height_hints = get_type_hints(geometry._page_heights_by_index)

    assert ratio_hints["pdf_line_index"] is PdfLineIndex
    assert height_hints["pdf_line_index"] is PdfLineIndex


def test_line_regions_within_page_ratio_uses_pdf_page_height() -> None:
    line_regions = [
        {
            "page_index": 0,
            "bbox_2d": [48.0, 40.0, 220.0, 120.0],
        }
    ]

    assert line_regions_within_page_ratio(
        pdf_line_index=_pdf_line_index(page_height=400.0),
        line_regions=line_regions,
        max_page_ratio=0.25,
    )
    assert not line_regions_within_page_ratio(
        pdf_line_index=_pdf_line_index(page_height=400.0),
        line_regions=line_regions,
        max_page_ratio=0.10,
    )


def test_line_regions_within_page_ratio_returns_false_for_valid_empty_index() -> None:
    assert not line_regions_within_page_ratio(
        pdf_line_index=PdfLineIndex(pages=[], lines=[], page_to_lines={}),
        line_regions=[
            {
                "page_index": 0,
                "bbox_2d": [48.0, 40.0, 220.0, 120.0],
            }
        ],
        max_page_ratio=0.25,
    )
