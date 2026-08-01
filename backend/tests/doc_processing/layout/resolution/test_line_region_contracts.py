from __future__ import annotations

import pytest

from doc_processing.layout.geometry_types import PdfRect
from doc_processing.layout.resolution.line_region_contracts import (
    LineRegionContractError,
    resolve_line_region,
)
from doc_processing.layout.artifacts.pdf_line_index import (
    PdfLine,
    normalize_geometry_match_text,
)


def _pdf_line(
    *,
    text: str,
    bbox_2d: list[float] | None = None,
    page_index: int = 0,
    block_index: int = 0,
    line_index: int = 0,
    global_line_index: int = 0,
) -> PdfLine:
    return PdfLine(
        page_index=page_index,
        block_index=block_index,
        line_index=line_index,
        global_line_index=global_line_index,
        bbox_2d=PdfRect.from_bbox(bbox_2d or [0, 0, 100, 20]),
        text=text,
        norm=normalize_geometry_match_text(text),
    )


def _line_region(global_line_index: object = 0) -> dict[str, object]:
    region = {
        "page_index": 0,
        "block_index": 0,
        "line_index": 0,
        "global_line_index": global_line_index,
        "bbox_2d": [0, 0, 100, 20],
        "text_excerpt": "Known line.",
        "match_mode": "inferred",
    }
    if global_line_index is _MISSING_LINE_KEY:
        del region["global_line_index"]
    return region


_MISSING_LINE_KEY = object()


def test_resolve_line_region_rejects_missing_pdf_line_record() -> None:
    with pytest.raises(
        LineRegionContractError,
        match=r"page 0 referenced missing PDF line 99",
    ):
        resolve_line_region(
            _line_region(99),
            page_index=0,
            pdf_lines_by_index={0: _pdf_line(text="Known line.")},
        )


@pytest.mark.parametrize(
    ("global_line_index", "match"),
    [
        (_MISSING_LINE_KEY, r"page 0 has malformed global_line_index <missing>"),
        (None, r"page 0 has malformed global_line_index None"),
    ],
)
def test_resolve_line_region_rejects_malformed_global_line_index(
    global_line_index: object,
    match: str,
) -> None:
    with pytest.raises(LineRegionContractError, match=match):
        resolve_line_region(
            _line_region(global_line_index),
            page_index=0,
            pdf_lines_by_index={0: _pdf_line(text="Known line.")},
        )


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("page_index", 1, r"has page_index 1, expected 0"),
        ("page_index", "0", r"has malformed page_index '0'"),
    ],
)
def test_resolve_line_region_rejects_inconsistent_line_identity(
    field: str,
    value: object,
    match: str,
) -> None:
    region = _line_region(0)
    region[field] = value

    with pytest.raises(LineRegionContractError, match=match):
        resolve_line_region(
            region,
            page_index=0,
            pdf_lines_by_index={0: _pdf_line(text="Known line.")},
        )


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("match_mode", "unexpected", r"invalid match_mode 'unexpected'"),
        (
            "geometry_relation",
            "unexpected",
            r"invalid geometry_relation 'unexpected'",
        ),
    ],
)
def test_resolve_line_region_rejects_invalid_region_classifiers(
    field: str,
    value: object,
    match: str,
) -> None:
    region = _line_region(0)
    region[field] = value

    with pytest.raises(LineRegionContractError, match=match):
        resolve_line_region(
            region,
            page_index=0,
            pdf_lines_by_index={0: _pdf_line(text="Known line.")},
        )


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        (
            {"inference_reason": "anchor_interpolation"},
            r"anchor_interpolation requires interpolation_anchor_status",
        ),
        (
            {
                "match_mode": "direct",
                "inference_reason": "anchor_interpolation",
                "interpolation_anchor_status": "anchored",
            },
            r"anchor_interpolation requires match_mode 'inferred'",
        ),
        (
            {
                "inference_reason": "fuzzy_anchor",
                "interpolation_anchor_status": "anchored",
            },
            r"interpolation_anchor_status requires inference_reason "
            r"'anchor_interpolation'",
        ),
    ],
)
def test_resolve_line_region_rejects_inconsistent_interpolation_provenance(
    overrides: dict[str, object],
    match: str,
) -> None:
    region = _line_region(0)
    region.update(overrides)

    with pytest.raises(LineRegionContractError, match=match):
        resolve_line_region(
            region,
            page_index=0,
            pdf_lines_by_index={0: _pdf_line(text="Known line.")},
        )


def test_resolve_line_region_rejects_malformed_text_excerpt() -> None:
    line = _pdf_line(text="Known line.", bbox_2d=[0, 20, 100, 40])
    region = {
        "page_index": 0,
        "block_index": 0,
        "line_index": 0,
        "global_line_index": 0,
        "bbox_2d": [0, 20, 100, 40],
        "text_excerpt": 123,
    }

    with pytest.raises(
        LineRegionContractError,
        match=r"line region 0 has malformed text_excerpt 123",
    ):
        resolve_line_region(
            region,
            page_index=0,
            pdf_lines_by_index={0: line},
        )


@pytest.mark.parametrize(
    "bbox_2d",
    [
        [0, 20, 100],
        [0, "bad", 100, 40],
    ],
)
def test_resolve_line_region_rejects_malformed_bbox_2d(bbox_2d: object) -> None:
    line = _pdf_line(text="Known line.", bbox_2d=[0, 20, 100, 40])
    region = {
        "page_index": 0,
        "block_index": 0,
        "line_index": 0,
        "global_line_index": 0,
        "bbox_2d": bbox_2d,
        "text_excerpt": "Known line.",
    }

    with pytest.raises(
        LineRegionContractError,
        match=r"line region 0 has malformed bbox_2d",
    ):
        resolve_line_region(
            region,
            page_index=0,
            pdf_lines_by_index={0: line},
        )


def test_resolve_line_region_rejects_mismatched_bbox_2d() -> None:
    line = _pdf_line(text="Known line.", bbox_2d=[0, 20, 100, 40])
    region = {
        "page_index": 0,
        "block_index": 0,
        "line_index": 0,
        "global_line_index": 0,
        "bbox_2d": [0, 0, 100, 20],
        "text_excerpt": "Known line.",
    }

    with pytest.raises(
        LineRegionContractError,
        match=r"line region 0 has bbox_2d \[0.0, 0.0, 100.0, 20.0\], "
        r"expected \[0.0, 20.0, 100.0, 40.0\]",
    ):
        resolve_line_region(
            region,
            page_index=0,
            pdf_lines_by_index={0: line},
        )
