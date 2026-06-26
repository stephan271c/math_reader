from __future__ import annotations

import pytest

from app.region_geometry import (
    AppLineRegion,
    AppPdfRegion,
    RegionGeometryContractError,
    bbox_overlap_ratio,
    line_regions_to_payload,
    normalize_line_regions_for_app,
    normalize_pdf_regions_for_app,
    page_indices_from_app_regions,
    pdf_regions_to_payload,
)


def test_bbox_overlap_ratio_returns_zero_for_disjoint_boxes() -> None:
    assert (
        bbox_overlap_ratio(
            (0.0, 0.0, 10.0, 10.0),
            (20.0, 20.0, 30.0, 30.0),
        )
        == 0.0
    )


def test_bbox_overlap_ratio_divides_intersection_by_smaller_area() -> None:
    assert bbox_overlap_ratio(
        (0.0, 0.0, 10.0, 10.0),
        (5.0, 0.0, 15.0, 5.0),
    ) == pytest.approx(25.0 / 50.0)


def test_bbox_overlap_ratio_clamps_tiny_areas() -> None:
    assert bbox_overlap_ratio(
        (0.0, 0.0, 0.0001, 0.0001),
        (0.0, 0.0, 1.0, 1.0),
    ) == pytest.approx(0.01)
    assert (
        bbox_overlap_ratio(
            (0.0, 0.0, 0.0, 10.0),
            (0.0, 0.0, 10.0, 10.0),
        )
        == 0.0
    )


def test_bbox_overlap_ratio_returns_one_for_identical_boxes() -> None:
    assert (
        bbox_overlap_ratio(
            (0.0, 0.0, 10.0, 10.0),
            (0.0, 0.0, 10.0, 10.0),
        )
        == 1.0
    )


def test_app_region_normalizers_accept_valid_payloads() -> None:
    pdf_regions = normalize_pdf_regions_for_app(
        [
            {"page_index": 0, "bbox_2d": [1, 2, 3, 4]},
        ]
    )
    assert pdf_regions == [
        AppPdfRegion(page_index=0, bbox_2d=(1.0, 2.0, 3.0, 4.0)),
    ]
    assert pdf_regions_to_payload(pdf_regions) == [
        {"page_index": 0, "bbox_2d": [1.0, 2.0, 3.0, 4.0]},
    ]

    line_regions = normalize_line_regions_for_app(
        [
            {"page_index": 0, "global_line_index": 7},
            {"page_index": 1, "block_index": 2, "line_index": 3},
            {"page_index": 2, "bbox_2d": [5, 6, 7, 8]},
        ]
    )
    assert line_regions == [
        AppLineRegion(page_index=0, bbox_2d=None, global_line_index=7),
        AppLineRegion(page_index=1, bbox_2d=None, block_index=2, line_index=3),
        AppLineRegion(page_index=2, bbox_2d=(5.0, 6.0, 7.0, 8.0)),
    ]
    assert line_regions_to_payload(line_regions) == [
        {"page_index": 0, "bbox_2d": None, "global_line_index": 7},
        {"page_index": 1, "bbox_2d": None, "block_index": 2, "line_index": 3},
        {"page_index": 2, "bbox_2d": [5.0, 6.0, 7.0, 8.0]},
    ]


def test_app_region_normalizers_accept_explicit_empty_lists() -> None:
    assert normalize_pdf_regions_for_app([]) == []
    assert normalize_line_regions_for_app([]) == []


@pytest.mark.parametrize("value", [None, {}, "bad", ({"page_index": 0},)])
def test_pdf_region_normalizer_rejects_non_list_inputs(value: object) -> None:
    with pytest.raises(RegionGeometryContractError, match="pdf_regions must be a list"):
        normalize_pdf_regions_for_app(value)


@pytest.mark.parametrize("value", [None, {}, "bad", ({"page_index": 0},)])
def test_line_region_normalizer_rejects_non_list_inputs(value: object) -> None:
    with pytest.raises(
        RegionGeometryContractError, match="line_regions must be a list"
    ):
        normalize_line_regions_for_app(value)


@pytest.mark.parametrize("item", ["bad", 1, None])
def test_pdf_region_normalizer_rejects_non_mapping_members(item: object) -> None:
    with pytest.raises(RegionGeometryContractError, match=r"pdf_regions\[0\]"):
        normalize_pdf_regions_for_app([item])


@pytest.mark.parametrize("item", ["bad", 1, None])
def test_line_region_normalizer_rejects_non_mapping_members(item: object) -> None:
    with pytest.raises(RegionGeometryContractError, match=r"line_regions\[0\]"):
        normalize_line_regions_for_app([item])


@pytest.mark.parametrize(
    "region",
    [
        {"bbox_2d": [1, 2, 3, 4]},
        {"page_index": -1, "bbox_2d": [1, 2, 3, 4]},
        {"page_index": True, "bbox_2d": [1, 2, 3, 4]},
        {"page_index": "0", "bbox_2d": [1, 2, 3, 4]},
    ],
)
def test_pdf_region_normalizer_rejects_invalid_page_index(
    region: dict[str, object],
) -> None:
    with pytest.raises(RegionGeometryContractError, match="page_index"):
        normalize_pdf_regions_for_app([region])


@pytest.mark.parametrize(
    "region",
    [
        {"page_index": 0},
        {"page_index": 0, "bbox_2d": None},
        {"page_index": 0, "bbox_2d": [1, 2, 3]},
        {"page_index": 0, "bbox_2d": [1, 2, 3, True]},
        {"page_index": 0, "bbox_2d": "bad"},
        {"page_index": 0, "bbox_2d": [1, 2, 3, float("nan")]},
        {"page_index": 0, "bbox_2d": [1, 2, 3, float("inf")]},
        {"page_index": 0, "bbox_2d": [1, 2, 3, float("-inf")]},
        {"page_index": 0, "bbox_2d": [4, 1, 3, 2]},
        {"page_index": 0, "bbox_2d": [1, 4, 2, 3]},
    ],
)
def test_pdf_region_normalizer_rejects_invalid_bbox(
    region: dict[str, object],
) -> None:
    with pytest.raises(RegionGeometryContractError, match="bbox_2d"):
        normalize_pdf_regions_for_app([region])


@pytest.mark.parametrize(
    "region",
    [
        {"global_line_index": 7},
        {"page_index": -1, "global_line_index": 7},
        {"page_index": True, "global_line_index": 7},
        {"page_index": "0", "global_line_index": 7},
    ],
)
def test_line_region_normalizer_rejects_invalid_page_index(
    region: dict[str, object],
) -> None:
    with pytest.raises(RegionGeometryContractError, match="page_index"):
        normalize_line_regions_for_app([region])


@pytest.mark.parametrize(
    "region",
    [
        {"page_index": 0, "bbox_2d": [1, 2, 3]},
        {"page_index": 0, "bbox_2d": [1, 2, 3, True]},
        {"page_index": 0, "bbox_2d": "bad"},
        {"page_index": 0, "bbox_2d": [1, 2, 3, float("nan")]},
        {"page_index": 0, "bbox_2d": [1, 2, 3, float("inf")]},
        {"page_index": 0, "bbox_2d": [1, 2, 3, float("-inf")]},
        {"page_index": 0, "bbox_2d": [4, 1, 3, 2]},
        {"page_index": 0, "bbox_2d": [1, 4, 2, 3]},
    ],
)
def test_line_region_normalizer_rejects_invalid_bbox(
    region: dict[str, object],
) -> None:
    with pytest.raises(RegionGeometryContractError, match="bbox_2d"):
        normalize_line_regions_for_app([region])


@pytest.mark.parametrize(
    "region",
    [
        {"page_index": 0, "block_index": 1},
        {"page_index": 0, "line_index": 1},
    ],
)
def test_line_region_normalizer_rejects_partial_block_line_identity(
    region: dict[str, object],
) -> None:
    with pytest.raises(RegionGeometryContractError, match="both block_index"):
        normalize_line_regions_for_app([region])


def test_line_region_normalizer_rejects_missing_region_signal() -> None:
    with pytest.raises(RegionGeometryContractError, match="must include bbox_2d"):
        normalize_line_regions_for_app([{"page_index": 0}])


@pytest.mark.parametrize(
    "region",
    [
        {"page_index": 0, "global_line_index": True},
        {"page_index": 0, "global_line_index": -1},
        {"page_index": 0, "block_index": True, "line_index": 1},
        {"page_index": 0, "block_index": 1, "line_index": True},
        {"page_index": 0, "block_index": -1, "line_index": 1},
        {"page_index": 0, "block_index": 1, "line_index": -1},
    ],
)
def test_line_region_normalizer_rejects_invalid_identity_indices(
    region: dict[str, object],
) -> None:
    with pytest.raises(RegionGeometryContractError):
        normalize_line_regions_for_app([region])


def test_page_indices_from_app_regions_reads_typed_region_page_indices() -> None:
    assert page_indices_from_app_regions(
        [
            AppPdfRegion(page_index=2, bbox_2d=(1.0, 2.0, 3.0, 4.0)),
        ],
        [AppLineRegion(page_index=0, bbox_2d=None, global_line_index=7)],
    ) == [0, 2]
