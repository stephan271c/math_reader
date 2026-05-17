from __future__ import annotations

from typing import Any

from .geometry import (
    _bbox_to_tuple,
    _containment_tolerance,
    _expand_rect,
    _line_spatial_score,
    _page_meta_by_index,
    _rect_contains,
)
from .layout_region_config import LINE_REGION_MIN_OVERLAP
from .layout_region_types import CandidateLine


def _best_geometry_relation(
    line_bbox: tuple[float, float, float, float],
    region_boxes: list[tuple[float, float, float, float]],
    expanded_region_boxes: list[tuple[float, float, float, float]],
    *,
    page_width: float,
    page_height: float,
) -> tuple[str | None, float]:
    best_spatial = 0.0
    for expanded_region_bbox in expanded_region_boxes:
        best_spatial = max(
            best_spatial, _line_spatial_score(line_bbox, expanded_region_bbox)
        )

    if best_spatial < LINE_REGION_MIN_OVERLAP:
        return None, 0.0

    tol_x, tol_y = _containment_tolerance(
        page_width=page_width, page_height=page_height
    )
    if any(
        _rect_contains(region_bbox, line_bbox, tolerance_x=tol_x, tolerance_y=tol_y)
        for region_bbox in region_boxes
    ):
        return "contained", best_spatial

    return "overlap", best_spatial


def _candidate_line_groups(
    pdf_line_index: dict[str, Any] | None,
    bbox_regions: list[dict[str, Any]],
) -> list[list[CandidateLine]]:
    if not pdf_line_index or not bbox_regions:
        return []

    lines: list[dict[str, Any]] = pdf_line_index.get("lines", [])
    page_to_lines: dict[int, list[int]] = pdf_line_index.get("page_to_lines", {})
    page_meta = _page_meta_by_index(pdf_line_index)

    region_boxes_by_page: dict[int, list[tuple[float, float, float, float]]] = {}
    expanded_region_boxes_by_page: dict[
        int, list[tuple[float, float, float, float]]
    ] = {}
    for region in bbox_regions:
        page_index = region.get("page_index")
        if not isinstance(page_index, int):
            continue
        page = page_meta.get(page_index)
        if page is None:
            continue
        raw_bbox = _bbox_to_tuple(
            region.get("bbox_2d"),
            page_width=page["width"],
            page_height=page["height"],
        )
        if raw_bbox is None:
            continue
        region_boxes_by_page.setdefault(page_index, []).append(raw_bbox)
        expanded_region_boxes_by_page.setdefault(page_index, []).append(
            _expand_rect(raw_bbox, page_width=page["width"], page_height=page["height"])
        )

    if not region_boxes_by_page:
        return []

    accepted_groups: list[list[CandidateLine]] = []

    for page_index in sorted(region_boxes_by_page):
        page_line_ids = page_to_lines.get(page_index, [])
        current_group: list[CandidateLine] = []
        previous_line_id: int | None = None
        page = page_meta.get(page_index)
        if page is None:
            continue

        for line_id in page_line_ids:
            line = lines[line_id]
            line_bbox = _bbox_to_tuple(line.get("bbox_2d"))
            if line_bbox is None:
                if current_group:
                    accepted_groups.append(current_group)
                    current_group = []
                previous_line_id = None
                continue

            geometry_relation, best_spatial = _best_geometry_relation(
                line_bbox,
                region_boxes_by_page[page_index],
                expanded_region_boxes_by_page[page_index],
                page_width=page["width"],
                page_height=page["height"],
            )
            if geometry_relation is None:
                if current_group:
                    accepted_groups.append(current_group)
                    current_group = []
                previous_line_id = None
                continue

            if (
                previous_line_id is not None
                and line_id != previous_line_id + 1
                and current_group
            ):
                accepted_groups.append(current_group)
                current_group = []
            current_group.append(
                CandidateLine(
                    line=line,
                    group_index=len(accepted_groups),
                    line_index_in_group=len(current_group),
                    spatial_score=best_spatial,
                    geometry_relation=geometry_relation,
                )
            )
            previous_line_id = line_id

        if current_group:
            accepted_groups.append(current_group)

    return accepted_groups


candidate_line_groups = _candidate_line_groups
