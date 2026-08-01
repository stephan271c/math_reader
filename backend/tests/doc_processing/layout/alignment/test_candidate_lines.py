from __future__ import annotations

import pytest

import doc_processing.layout.alignment.candidate_lines as candidate_lines_module
from doc_processing.layout.alignment.candidate_lines import PageLineGeometryEvidence
from doc_processing.layout.artifacts.pdf_line_index import (
    PdfLine,
    PdfLineIndex,
    PdfPageMeta,
    normalize_geometry_match_text,
)
from doc_processing.layout.geometry_types import PdfRect
from doc_processing.layout.layout_region_types import PdfRegion


def _line(index: int, bbox: list[float], text: str) -> PdfLine:
    return PdfLine(
        page_index=0,
        block_index=index,
        line_index=0,
        global_line_index=index,
        bbox_2d=PdfRect.from_bbox(bbox),
        text=text,
        norm=normalize_geometry_match_text(text),
    )


def _region(bbox: list[float]) -> PdfRegion:
    return {"page_index": 0, "bbox_2d": bbox, "coordinate_space": "pdf_page"}


def test_page_geometry_is_scanned_once_and_reused_for_nested_block_unions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    line_index = PdfLineIndex(
        pages=[PdfPageMeta(page_index=0, width=200, height=200)],
        lines=[
            _line(0, [10, 10, 80, 30], "left column"),
            _line(1, [110, 10, 180, 30], "right column"),
        ],
    )
    regions = [_region([5, 5, 85, 35]), _region([105, 5, 185, 35])]
    geometry_checks = 0
    original = candidate_lines_module.line_spatial_score

    def counted_score(line_bbox: PdfRect, region_bbox: PdfRect) -> float:
        nonlocal geometry_checks
        geometry_checks += 1
        return original(line_bbox, region_bbox)

    monkeypatch.setattr(candidate_lines_module, "line_spatial_score", counted_score)

    evidence = PageLineGeometryEvidence.build(line_index, regions)
    left = evidence.candidate_line_groups([0])
    right = evidence.candidate_line_groups([1])
    union = evidence.candidate_line_groups([0, 1])
    repeated_union = evidence.candidate_line_groups([0, 1])

    assert geometry_checks == 4
    assert [[item.line.global_line_index for item in group] for group in left] == [[0]]
    assert [[item.line.global_line_index for item in group] for group in right] == [[1]]
    assert [item.line.global_line_index for group in union for item in group] == [0, 1]
    assert [
        item.line.global_line_index for group in repeated_union for item in group
    ] == [
        0,
        1,
    ]
    assert all(
        item.geometry_relation == "contained" for group in union for item in group
    )


def test_overlapping_regions_emit_each_pdf_line_once_with_best_spatial_score() -> None:
    line_index = PdfLineIndex(
        pages=[PdfPageMeta(page_index=0, width=200, height=200)],
        lines=[_line(0, [20, 20, 100, 40], "shared line")],
    )
    regions = [_region([15, 15, 80, 45]), _region([15, 15, 105, 45])]

    evidence = PageLineGeometryEvidence.build(line_index, regions)
    groups = evidence.candidate_line_groups([0, 1])

    assert len(groups) == 1
    assert len(groups[0]) == 1
    assert groups[0][0].line.global_line_index == 0
    assert groups[0][0].geometry_relation == "contained"
    assert groups[0][0].spatial_score == pytest.approx(1.0)
