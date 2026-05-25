from __future__ import annotations

from app.region_geometry import (
    normalize_line_regions_for_app,
    normalize_pdf_regions_for_app,
    page_indices_from_app_regions,
)


def test_app_region_normalizers_drop_negative_page_indices() -> None:
    assert normalize_pdf_regions_for_app(
        [
            {"page_index": 0, "bbox_2d": [1, 2, 3, 4]},
            {"page": 1, "bbox_2d": [5, 6, 7, 8]},
            {"page_index": -1, "bbox_2d": [9, 10, 11, 12]},
            {"page": -2, "bbox_2d": [13, 14, 15, 16]},
        ]
    ) == [
        {"page_index": 0, "bbox_2d": [1.0, 2.0, 3.0, 4.0]},
        {"page_index": 1, "bbox_2d": [5.0, 6.0, 7.0, 8.0]},
    ]

    assert normalize_line_regions_for_app(
        [
            {"page_index": 0, "global_line_index": 7},
            {"page": 1, "block_index": 2, "line_index": 3},
            {"page_index": -1, "global_line_index": 8},
            {"page": -2, "bbox_2d": [1, 2, 3, 4]},
        ]
    ) == [
        {"page_index": 0, "bbox_2d": None, "global_line_index": 7},
        {"page_index": 1, "bbox_2d": None, "block_index": 2, "line_index": 3},
    ]


def test_page_indices_from_app_regions_drops_negative_page_indices() -> None:
    assert page_indices_from_app_regions(
        [
            {"page_index": 2},
            {"page_index": -1},
            {"page": 1},
            {"page": -2},
        ],
        [{"page_index": 0}],
    ) == [0, 1, 2]
