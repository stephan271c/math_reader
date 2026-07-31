from __future__ import annotations

from collections.abc import Sequence

from ..geometry import (
    bbox_to_rect,
    containment_tolerance,
    expand_rect,
    line_spatial_score,
    required_page_meta_by_index,
    rect_contains,
)
from ..geometry_types import PdfRect
from ..layout_region_config import LINE_REGION_MIN_OVERLAP
from ..layout_region_types import CandidateLine, PdfRegion
from ..artifacts.pdf_line_index import PdfLineIndex


def _best_geometry_relation(
    line_bbox: PdfRect,
    region_boxes: list[PdfRect],
    expanded_region_boxes: list[PdfRect],
    *,
    page_width: float,
    page_height: float,
) -> tuple[str | None, float]:
    best_spatial = 0.0
    for expanded_region_bbox in expanded_region_boxes:
        best_spatial = max(
            best_spatial, line_spatial_score(line_bbox, expanded_region_bbox)
        )

    if best_spatial < LINE_REGION_MIN_OVERLAP:
        return None, 0.0

    tol_x, tol_y = containment_tolerance(page_width=page_width, page_height=page_height)
    if any(
        rect_contains(region_bbox, line_bbox, tolerance_x=tol_x, tolerance_y=tol_y)
        for region_bbox in region_boxes
    ):
        return "contained", best_spatial

    return "overlap", best_spatial


def candidate_line_groups(
    pdf_line_index: PdfLineIndex,
    bbox_regions: Sequence[PdfRegion],
) -> list[list[CandidateLine]]:
    """Return contiguous PDF line runs whose page-space geometry matches regions."""
    if not bbox_regions:
        return []

    lines = pdf_line_index.lines
    page_to_lines = pdf_line_index.page_to_lines
    page_meta = required_page_meta_by_index(pdf_line_index)

    region_boxes_by_page: dict[int, list[PdfRect]] = {}
    expanded_region_boxes_by_page: dict[int, list[PdfRect]] = {}
    for region in bbox_regions:
        page_index = region["page_index"]
        try:
            page = page_meta[page_index]
        except KeyError as exc:
            raise ValueError(
                f"PDF region references page {page_index}, "
                "but the PDF line index has no matching page metadata."
            ) from exc
        raw_bbox = bbox_to_rect(
            region["bbox_2d"],
            page_width=page["width"],
            page_height=page["height"],
        )
        region_boxes_by_page.setdefault(page_index, []).append(raw_bbox)
        # OCR-derived regions are block boxes, so a small page-relative margin
        # catches rendered PDF lines that sit just outside the OCR rectangle.
        expanded_region_boxes_by_page.setdefault(page_index, []).append(
            expand_rect(raw_bbox, page_width=page["width"], page_height=page["height"])
        )

    if not region_boxes_by_page:
        return []

    accepted_groups: list[list[CandidateLine]] = []

    for page_index in sorted(region_boxes_by_page):
        page_line_ids = page_to_lines[page_index]
        current_group: list[CandidateLine] = []
        previous_line_id: int | None = None
        page = page_meta[page_index]

        for line_id in page_line_ids:
            line = lines[line_id]
            line_bbox = line.bbox_2d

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
