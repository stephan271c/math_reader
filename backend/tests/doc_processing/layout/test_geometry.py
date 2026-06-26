from __future__ import annotations

from doc_processing.layout.geometry import line_regions_within_page_ratio
from doc_processing.layout.pdf_line_index import PdfLineIndex, PdfPageMeta


def _pdf_line_index(*, page_height: float = 400.0) -> PdfLineIndex:
    return PdfLineIndex(
        pages=[PdfPageMeta(page_index=0, width=300.0, height=page_height)],
        lines=[],
    )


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


def test_line_regions_within_page_ratio_counts_multi_page_extent() -> None:
    pdf_line_index = PdfLineIndex(
        pages=[
            PdfPageMeta(page_index=0, width=100.0, height=100.0),
            PdfPageMeta(page_index=1, width=100.0, height=100.0),
        ],
        lines=[],
    )
    line_regions = [
        {"page_index": 0, "bbox_2d": [0.0, 80.0, 100.0, 95.0]},
        {"page_index": 1, "bbox_2d": [0.0, 0.0, 100.0, 30.0]},
    ]

    assert line_regions_within_page_ratio(
        pdf_line_index=pdf_line_index,
        line_regions=line_regions,
        max_page_ratio=0.50,
    )
    assert not line_regions_within_page_ratio(
        pdf_line_index=pdf_line_index,
        line_regions=line_regions,
        max_page_ratio=0.49,
    )


def test_line_regions_within_page_ratio_returns_false_for_valid_empty_index() -> None:
    assert not line_regions_within_page_ratio(
        pdf_line_index=PdfLineIndex(pages=[], lines=[]),
        line_regions=[
            {
                "page_index": 0,
                "bbox_2d": [48.0, 40.0, 220.0, 120.0],
            }
        ],
        max_page_ratio=0.25,
    )
