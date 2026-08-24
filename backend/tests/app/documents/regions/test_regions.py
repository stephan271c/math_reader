from __future__ import annotations

from collections.abc import Callable

import pytest

from app.documents.regions import (
    AppLineRegion,
    AppPdfRegion,
    RegionGeometryContractError,
    hydrate_line_regions_from_canonical_payload,
    hydrate_pdf_regions_from_canonical_payload,
    line_regions_to_payload,
    normalize_line_regions_for_app,
    normalize_pdf_regions_for_app,
    page_indices_from_app_regions,
    pdf_regions_to_payload,
    preferred_citation_target,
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


def test_canonical_region_payload_hydration_reconstructs_exact_runtime_values() -> None:
    pdf_payloads = [{"page_index": 2, "bbox_2d": [1.0, 2.0, 3.0, 4.0]}]
    line_payloads = [
        {
            "page_index": 3,
            "bbox_2d": [5.0, 6.0, 7.0, 8.0],
            "global_line_index": 9,
        },
        {
            "page_index": 4,
            "bbox_2d": None,
            "block_index": 10,
            "line_index": 11,
        },
    ]

    assert hydrate_pdf_regions_from_canonical_payload(pdf_payloads) == [
        AppPdfRegion(page_index=2, bbox_2d=(1.0, 2.0, 3.0, 4.0))
    ]
    assert hydrate_line_regions_from_canonical_payload(line_payloads) == [
        AppLineRegion(
            page_index=3,
            bbox_2d=(5.0, 6.0, 7.0, 8.0),
            global_line_index=9,
        ),
        AppLineRegion(
            page_index=4,
            bbox_2d=None,
            block_index=10,
            line_index=11,
        ),
    ]


def test_app_region_normalizers_accept_explicit_empty_lists() -> None:
    assert normalize_pdf_regions_for_app([]) == []
    assert normalize_line_regions_for_app([]) == []


def test_preferred_citation_target_uses_only_drawable_line_regions() -> None:
    target = preferred_citation_target(
        page_indices=[2],
        line_regions=[
            AppLineRegion(page_index=2, bbox_2d=None, global_line_index=11),
            AppLineRegion(page_index=2, bbox_2d=(2.0, 3.0, 4.0, 5.0)),
        ],
        pdf_regions=[AppPdfRegion(page_index=2, bbox_2d=(1.0, 2.0, 3.0, 4.0))],
    )

    assert target == {
        "kind": "lines",
        "regions": [{"page_index": 2, "bbox_2d": [2.0, 3.0, 4.0, 5.0]}],
    }


def test_preferred_citation_target_falls_back_to_drawable_pdf_region() -> None:
    target = preferred_citation_target(
        page_indices=[1],
        line_regions=[AppLineRegion(page_index=1, bbox_2d=None, global_line_index=12)],
        pdf_regions=[AppPdfRegion(page_index=1, bbox_2d=(10.0, 20.0, 30.0, 40.0))],
    )

    assert target == {
        "kind": "pdf",
        "pageIndices": [1],
        "regions": [{"page_index": 1, "bbox_2d": [10.0, 20.0, 30.0, 40.0]}],
    }


def test_preferred_citation_target_keeps_page_only_pdf_fallback() -> None:
    target = preferred_citation_target(
        page_indices=[4],
        line_regions=[
            AppLineRegion(page_index=4, bbox_2d=None, block_index=2, line_index=1)
        ],
        pdf_regions=[],
    )

    assert target == {"kind": "pdf", "pageIndices": [4], "regions": []}


@pytest.mark.parametrize(
    ("field_name", "normalizer", "value"),
    [
        ("pdf_regions", normalize_pdf_regions_for_app, None),
        ("line_regions", normalize_line_regions_for_app, {}),
    ],
)
def test_app_region_normalizers_reject_non_list_inputs(
    field_name: str,
    normalizer: Callable[[object], object],
    value: object,
) -> None:
    with pytest.raises(
        RegionGeometryContractError,
        match=f"{field_name} must be a list",
    ):
        normalizer(value)


@pytest.mark.parametrize(
    ("field_name", "normalizer", "item"),
    [
        ("pdf_regions", normalize_pdf_regions_for_app, "bad"),
        ("line_regions", normalize_line_regions_for_app, None),
    ],
)
def test_app_region_normalizers_reject_non_mapping_members(
    field_name: str,
    normalizer: Callable[[object], object],
    item: object,
) -> None:
    with pytest.raises(RegionGeometryContractError, match=rf"{field_name}\[0\]"):
        normalizer([item])


@pytest.mark.parametrize(
    ("field_name", "normalizer", "valid_payload", "page_index"),
    [
        (
            "pdf_regions",
            normalize_pdf_regions_for_app,
            {"page_index": 0, "bbox_2d": [1, 2, 3, 4]},
            None,
        ),
        (
            "pdf_regions",
            normalize_pdf_regions_for_app,
            {"page_index": 0, "bbox_2d": [1, 2, 3, 4]},
            True,
        ),
        (
            "line_regions",
            normalize_line_regions_for_app,
            {"page_index": 0, "global_line_index": 7},
            -1,
        ),
        (
            "line_regions",
            normalize_line_regions_for_app,
            {"page_index": 0, "global_line_index": 7},
            "0",
        ),
    ],
)
def test_app_region_normalizers_reject_invalid_page_index(
    field_name: str,
    normalizer: Callable[[object], object],
    valid_payload: dict[str, object],
    page_index: object,
) -> None:
    region = dict(valid_payload)
    if page_index is None:
        region.pop("page_index")
    else:
        region["page_index"] = page_index

    with pytest.raises(
        RegionGeometryContractError,
        match=rf"{field_name}\[0\].page_index",
    ):
        normalizer([region])


@pytest.mark.parametrize(
    ("field_name", "normalizer", "valid_payload", "bbox_2d"),
    [
        (
            "pdf_regions",
            normalize_pdf_regions_for_app,
            {"page_index": 0, "bbox_2d": [1, 2, 3, 4]},
            [1, 2, 3],
        ),
        (
            "pdf_regions",
            normalize_pdf_regions_for_app,
            {"page_index": 0, "bbox_2d": [1, 2, 3, 4]},
            [1, 2, 3, True],
        ),
        (
            "pdf_regions",
            normalize_pdf_regions_for_app,
            {"page_index": 0, "bbox_2d": [1, 2, 3, 4]},
            [4, 1, 3, 2],
        ),
        (
            "line_regions",
            normalize_line_regions_for_app,
            {"page_index": 0, "bbox_2d": [1, 2, 3, 4]},
            "bad",
        ),
        (
            "line_regions",
            normalize_line_regions_for_app,
            {"page_index": 0, "bbox_2d": [1, 2, 3, 4]},
            [1, 2, 3, float("nan")],
        ),
        (
            "line_regions",
            normalize_line_regions_for_app,
            {"page_index": 0, "bbox_2d": [1, 2, 3, 4]},
            [1, 4, 2, 3],
        ),
    ],
)
def test_app_region_normalizers_reject_invalid_bbox(
    field_name: str,
    normalizer: Callable[[object], object],
    valid_payload: dict[str, object],
    bbox_2d: object,
) -> None:
    region = {**valid_payload, "bbox_2d": bbox_2d}

    with pytest.raises(
        RegionGeometryContractError,
        match=rf"{field_name}\[0\].bbox_2d",
    ):
        normalizer([region])


@pytest.mark.parametrize(
    "region", [{"page_index": 0}, {"page_index": 0, "bbox_2d": None}]
)
def test_pdf_region_normalizer_rejects_missing_required_bbox(
    region: dict[str, object],
) -> None:
    with pytest.raises(RegionGeometryContractError, match="pdf_regions\\[0\\].bbox_2d"):
        normalize_pdf_regions_for_app([region])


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
            AppPdfRegion(page_index=3, bbox_2d=(1.0, 2.0, 3.0, 4.0)),
            AppPdfRegion(page_index=1, bbox_2d=(1.0, 2.0, 3.0, 4.0)),
        ],
        [
            AppLineRegion(page_index=1, bbox_2d=None, global_line_index=7),
            AppLineRegion(page_index=2, bbox_2d=None, global_line_index=8),
        ],
        [],
    ) == [1, 2, 3]


def test_app_line_region_identity_key_matches_dedupe_contract() -> None:
    assert AppLineRegion(
        page_index=1,
        bbox_2d=None,
        global_line_index=7,
    ).identity_key == ("global", 1, 7)
    assert AppLineRegion(
        page_index=2,
        bbox_2d=None,
        block_index=3,
        line_index=4,
    ).identity_key == ("block", 2, 3, 4)
    assert (
        AppLineRegion(
            page_index=3,
            bbox_2d=(1.0, 2.0, 3.0, 4.0),
        ).identity_key
        is None
    )
