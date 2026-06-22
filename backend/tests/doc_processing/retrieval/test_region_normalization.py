from __future__ import annotations

from typing import Any

import pytest

from doc_processing.layout.geometry_types import PdfRect
from doc_processing.layout.layout_region_types import line_to_region
from doc_processing.layout.line_match_modes import line_match_kind_from_candidate_mode
from doc_processing.layout.pdf_line_index import PdfLine, normalize_geometry_match_text
from doc_processing.retrieval.region_normalization import (
    normalize_region,
    normalize_regions,
    page_indices_from_regions,
)


def test_region_serialization_preserves_artifact_fields() -> None:
    region = {
        "page_index": 2,
        "block_index": 4,
        "global_block_index": 9,
        "line_index": 1,
        "global_line_index": 14,
        "bbox_2d": [1, 2.5, 3, 4],
        "polygon": [[1, 2], [3, 4]],
        "text_excerpt": "excerpt",
        "match_mode": "inferred",
        "inference_reason": "edge_match",
        "geometry_relation": "contained",
        "confidence": "high",
    }

    normalized = normalize_region(region, source="alignment")

    assert normalized == {
        "page_index": 2,
        "page_number": 3,
        "bbox_2d": [1.0, 2.5, 3.0, 4.0],
        "x0": 1.0,
        "y0": 2.5,
        "x1": 3.0,
        "y1": 4.0,
        "source": "alignment",
        "confidence": "high",
        "block_index": 4,
        "global_block_index": 9,
        "line_index": 1,
        "global_line_index": 14,
        "polygon": [[1, 2], [3, 4]],
        "text_excerpt": "excerpt",
        "match_mode": "inferred",
        "inference_reason": "edge_match",
        "geometry_relation": "contained",
    }


def test_region_serialization_normalizes_integer_bbox_values() -> None:
    normalized = normalize_region(
        {"page_index": 0, "bbox_2d": [1, 2, 3, 4]},
        source="ocr_block",
    )

    assert normalized["bbox_2d"] == [1.0, 2.0, 3.0, 4.0]
    assert normalized["x0"] == 1.0
    assert normalized["y0"] == 2.0
    assert normalized["x1"] == 3.0
    assert normalized["y1"] == 4.0
    assert normalized["page_number"] == 1


@pytest.mark.parametrize(
    "region",
    [
        {"bbox_2d": [1, 2, 3, 4]},
        {"page_index": True, "bbox_2d": [1, 2, 3, 4]},
        {"page_index": "0", "bbox_2d": [1, 2, 3, 4]},
        {"page_index": -1, "bbox_2d": [1, 2, 3, 4]},
    ],
)
def test_region_serialization_rejects_invalid_page_index(
    region: dict[str, Any],
) -> None:
    with pytest.raises(ValueError, match="ocr_block region\\.page_index"):
        normalize_region(region, source="ocr_block")


@pytest.mark.parametrize(
    "region",
    [
        {"page_index": 0},
        {"page_index": 0, "bbox_2d": "bad"},
        {"page_index": 0, "bbox_2d": [1, 2, 3]},
        {"page_index": 0, "bbox_2d": [1, 2, 3, True]},
        {"page_index": 0, "bbox_2d": [1, 2, 3, "4"]},
        {"page_index": 0, "bbox_2d": [1, 2, 3, float("nan")]},
        {"page_index": 0, "bbox_2d": [1, 2, 3, float("inf")]},
        {"page_index": 0, "bbox_2d": [1, 2, 3, float("-inf")]},
        {"page_index": 0, "bbox_2d": [4, 1, 3, 2]},
        {"page_index": 0, "bbox_2d": [1, 4, 2, 3]},
    ],
)
def test_region_serialization_rejects_invalid_bbox(
    region: dict[str, Any],
) -> None:
    with pytest.raises(ValueError, match="ocr_block region\\.bbox_2d"):
        normalize_region(region, source="ocr_block")


def test_normalize_region_rejects_non_mapping_input() -> None:
    region: Any = "bad"

    with pytest.raises(ValueError, match="ocr_block region must be a mapping"):
        normalize_region(region, source="ocr_block")


def test_normalize_regions_raises_on_bad_second_item() -> None:
    regions = [
        {"page_index": 0, "bbox_2d": [1, 2, 3, 4]},
        {"page_index": 1, "bbox_2d": [1, 2, 3]},
    ]

    with pytest.raises(ValueError, match=r"alignment regions\[1\] is invalid"):
        normalize_regions(regions, source="alignment")


def test_normalize_regions_rejects_non_mapping_item() -> None:
    regions: list[Any] = [
        {"page_index": 0, "bbox_2d": [1, 2, 3, 4]},
        "bad",
    ]

    with pytest.raises(
        ValueError,
        match=r"alignment regions\[1\] is invalid: alignment region must be a mapping",
    ):
        normalize_regions(regions, source="alignment")


def test_page_indices_from_regions_returns_sorted_unique_indices() -> None:
    assert page_indices_from_regions(
        [
            {"page_index": 2},
            {"page_index": 0},
        ],
        [
            {"page_index": 2},
            {"page_index": 1},
        ],
    ) == [0, 1, 2]


@pytest.mark.parametrize(
    "region",
    [
        {},
        {"page_index": True},
        {"page_index": "0"},
        {"page_index": -1},
    ],
)
def test_page_indices_from_regions_rejects_invalid_page_index(
    region: dict[str, Any],
) -> None:
    with pytest.raises(ValueError, match="page_index"):
        page_indices_from_regions([region])


def test_candidate_match_kind_values_normalize_for_retrieval() -> None:
    match_kind = line_match_kind_from_candidate_mode("fuzzy_full")
    region = line_to_region(
        PdfLine(
            page_index=0,
            block_index=1,
            line_index=2,
            global_line_index=3,
            bbox_2d=PdfRect.from_bbox([0, 1, 2, 3]),
            text="line text",
            norm=normalize_geometry_match_text("line text"),
        ),
        match_mode=match_kind.match_mode,
        inference_reason=match_kind.inference_reason,
        geometry_relation="contained",
    )

    normalized = normalize_region(region, source="alignment")

    assert match_kind.is_inferred is True
    assert normalized["match_mode"] == "inferred"
    assert normalized["inference_reason"] == "fuzzy_anchor"
    assert normalized["geometry_relation"] == "contained"
