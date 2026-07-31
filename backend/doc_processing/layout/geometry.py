"""Geometry conversion helpers for OCR 0-1000 and PDF page coordinate spaces."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from statistics import median
from typing import Any

from .artifacts.bbox_index import IndexedOcrBlock
from .artifacts.pdf_line_index import PdfLineIndex
from .geometry_types import BBox2D, PdfRect
from .layout_region_config import (
    LINE_REGION_CONTAINMENT_TOLERANCE_MIN,
    LINE_REGION_CONTAINMENT_TOLERANCE_RATIO,
    LINE_REGION_MARGIN_RATIO,
)
from .layout_region_types import PdfBlockRegion


def bbox_to_tuple(
    bbox: Any,
    *,
    page_width: float | None = None,
    page_height: float | None = None,
) -> tuple[float, float, float, float] | None:
    try:
        return PdfRect.from_bbox(
            bbox,
            page_width=page_width,
            page_height=page_height,
        ).as_tuple
    except ValueError:
        return None


def bbox_overlap_ratio_by_smaller_area(left: BBox2D, right: BBox2D) -> float:
    """Return intersection area normalized by the smaller box area."""

    lx0, ly0, lx1, ly1 = left
    rx0, ry0, rx1, ry1 = right
    ix0 = max(lx0, rx0)
    iy0 = max(ly0, ry0)
    ix1 = min(lx1, rx1)
    iy1 = min(ly1, ry1)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    intersection = (ix1 - ix0) * (iy1 - iy0)
    left_area = max((lx1 - lx0) * (ly1 - ly0), 1e-6)
    right_area = max((rx1 - rx0) * (ry1 - ry0), 1e-6)
    return intersection / min(left_area, right_area)


def bbox_to_rect(
    bbox: Any,
    *,
    page_width: float | None = None,
    page_height: float | None = None,
    field_name: str = "bbox_2d",
) -> PdfRect:
    return PdfRect.from_bbox(
        bbox,
        page_width=page_width,
        page_height=page_height,
        field_name=field_name,
    )


def scale_ocr_1000_bbox_to_page(
    bbox: Any,
    *,
    page_width: float,
    page_height: float,
) -> PdfRect | None:
    """Convert canonical OCR 0-1000 bbox coordinates into PDF page-space points."""
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return None
    try:
        x0, y0, x1, y1 = (float(value) for value in bbox)
    except (TypeError, ValueError):
        return None

    x0 *= page_width / 1000.0
    x1 *= page_width / 1000.0
    y0 *= page_height / 1000.0
    y1 *= page_height / 1000.0
    left, right = sorted((x0, x1))
    top, bottom = sorted((y0, y1))
    return PdfRect(left, top, right, bottom)


def scale_ocr_1000_polygon_to_page(
    polygon: Any,
    *,
    page_width: float,
    page_height: float,
) -> list[list[float]] | None:
    if not isinstance(polygon, (list, tuple)):
        return None

    scaled: list[list[float]] = []
    for point in polygon:
        if not isinstance(point, (list, tuple)) or len(point) != 2:
            return None
        try:
            x, y = (float(value) for value in point)
        except (TypeError, ValueError):
            return None
        scaled.append(
            [
                x * page_width / 1000.0,
                y * page_height / 1000.0,
            ]
        )
    return scaled


def page_meta_by_index(
    pdf_line_index: PdfLineIndex | None,
) -> dict[int, dict[str, float]]:
    if not pdf_line_index:
        return {}
    return {
        page.page_index: {
            "width": page.width,
            "height": page.height,
        }
        for page in pdf_line_index.pages
    }


def required_page_meta_by_index(
    pdf_line_index: PdfLineIndex,
) -> dict[int, dict[str, float]]:
    page_meta: dict[int, dict[str, float]] = {}
    for page in pdf_line_index.pages:
        page_meta[page.page_index] = {"width": page.width, "height": page.height}
    return page_meta


def block_to_pdf_region(
    block: IndexedOcrBlock,
    page_meta: dict[int, dict[str, float]],
) -> PdfBlockRegion | None:
    """Translate one indexed OCR block into a PDF-space region payload."""
    page = page_meta.get(block["page_index"])
    if page is None:
        return None

    bbox = scale_ocr_1000_bbox_to_page(
        block["bbox_2d"],
        page_width=page["width"],
        page_height=page["height"],
    )
    polygon = scale_ocr_1000_polygon_to_page(
        block["polygon"],
        page_width=page["width"],
        page_height=page["height"],
    )
    if bbox is None or polygon is None:
        return None

    return {
        "page_index": block["page_index"],
        "block_index": block["block_index"],
        "global_block_index": block["global_block_index"],
        "bbox_2d": bbox.to_list(),
        "polygon": polygon,
        "text_excerpt": block["content"][:220],
        "coordinate_space": "pdf_page",
    }


def expand_rect(
    rect: PdfRect,
    *,
    page_width: float,
    page_height: float,
    margin_ratio: float = LINE_REGION_MARGIN_RATIO,
) -> PdfRect:
    """Expand a candidate region enough to catch nearby PDF line boxes."""
    margin_x = max(1.0, page_width * margin_ratio)
    margin_y = max(1.0, page_height * margin_ratio)
    return PdfRect(
        max(0.0, rect.x0 - margin_x),
        max(0.0, rect.y0 - margin_y),
        min(page_width, rect.x1 + margin_x),
        min(page_height, rect.y1 + margin_y),
    )


def containment_tolerance(
    *, page_width: float, page_height: float
) -> tuple[float, float]:
    tol_x = max(
        LINE_REGION_CONTAINMENT_TOLERANCE_MIN,
        page_width * LINE_REGION_CONTAINMENT_TOLERANCE_RATIO,
    )
    tol_y = max(
        LINE_REGION_CONTAINMENT_TOLERANCE_MIN,
        page_height * LINE_REGION_CONTAINMENT_TOLERANCE_RATIO,
    )
    return tol_x, tol_y


def rect_contains(
    container: PdfRect,
    rect: PdfRect,
    *,
    tolerance_x: float,
    tolerance_y: float,
) -> bool:
    return (
        rect.x0 >= container.x0 - tolerance_x
        and rect.x1 <= container.x1 + tolerance_x
        and rect.y0 >= container.y0 - tolerance_y
        and rect.y1 <= container.y1 + tolerance_y
    )


def _rect_intersection_area(
    a: PdfRect,
    b: PdfRect,
) -> float:
    ix0 = max(a.x0, b.x0)
    iy0 = max(a.y0, b.y0)
    ix1 = min(a.x1, b.x1)
    iy1 = min(a.y1, b.y1)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    return (ix1 - ix0) * (iy1 - iy0)


def _center_inside(
    rect: PdfRect,
    container: PdfRect,
) -> bool:
    cx = (rect.x0 + rect.x1) / 2.0
    cy = (rect.y0 + rect.y1) / 2.0
    return container.x0 <= cx <= container.x1 and container.y0 <= cy <= container.y1


def _line_region_bbox_2d(
    region: Mapping[str, Any],
) -> tuple[float, float, float, float] | None:
    bbox = region.get("bbox_2d")
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return None
    values: list[float] = []
    for value in bbox:
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            return None
        values.append(float(value))
    return values[0], values[1], values[2], values[3]


def _page_heights_by_index(pdf_line_index: PdfLineIndex) -> dict[int, float]:
    heights: dict[int, float] = {}
    for page in pdf_line_index.pages:
        if page.height > 0:
            heights[page.page_index] = page.height
    return heights


def _line_region_page_bounds(
    *,
    line_regions: Sequence[Mapping[str, Any]],
    page_heights: dict[int, float],
) -> dict[int, tuple[float, float]] | None:
    page_bounds: dict[int, tuple[float, float]] = {}
    for region in line_regions:
        page_index = region.get("page_index")
        if not isinstance(page_index, int) or page_index not in page_heights:
            return None
        bbox = _line_region_bbox_2d(region)
        if bbox is None:
            return None
        _x0, y0, _x1, y1 = bbox
        top = min(y0, y1)
        bottom = max(y0, y1)
        current = page_bounds.get(page_index)
        if current is None:
            page_bounds[page_index] = (top, bottom)
        else:
            page_bounds[page_index] = (min(current[0], top), max(current[1], bottom))

    if not page_bounds:
        return None
    return page_bounds


def _line_region_extent(
    *,
    line_regions: Sequence[Mapping[str, Any]],
    page_heights: dict[int, float],
) -> float | None:
    page_bounds = _line_region_page_bounds(
        line_regions=line_regions,
        page_heights=page_heights,
    )
    if page_bounds is None:
        return None

    pages = sorted(page_bounds)
    if len(pages) == 1:
        top, bottom = page_bounds[pages[0]]
        return max(0.0, bottom - top)

    extent = 0.0
    first_page = pages[0]
    last_page = pages[-1]
    first_top, _first_bottom = page_bounds[first_page]
    _last_top, last_bottom = page_bounds[last_page]
    extent += max(0.0, page_heights[first_page] - first_top)
    extent += max(0.0, last_bottom)
    for page_index in range(first_page + 1, last_page):
        if page_index not in page_heights:
            return None
        extent += page_heights[page_index]
    return extent


def line_regions_within_page_ratio(
    *,
    pdf_line_index: PdfLineIndex,
    line_regions: Sequence[Mapping[str, Any]],
    max_page_ratio: float,
) -> bool:
    page_heights = _page_heights_by_index(pdf_line_index)
    if not page_heights:
        return False

    extent = _line_region_extent(line_regions=line_regions, page_heights=page_heights)
    if extent is None:
        return False

    page_height = median(page_heights.values())
    return extent <= page_height * max_page_ratio


def line_spatial_score(
    line_bbox: PdfRect,
    region_bbox: PdfRect,
) -> float:
    """Score line-region overlap, treating a contained line center as a full hit."""
    line_area = max((line_bbox.x1 - line_bbox.x0) * (line_bbox.y1 - line_bbox.y0), 1e-6)
    overlap = _rect_intersection_area(line_bbox, region_bbox)
    overlap_ratio = overlap / line_area
    center_bonus = 1.0 if _center_inside(line_bbox, region_bbox) else 0.0
    return max(overlap_ratio, center_bonus)
