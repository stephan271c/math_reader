from __future__ import annotations

from typing import Any

from .layout_region_config import (
    LINE_REGION_CONTAINMENT_TOLERANCE_MIN,
    LINE_REGION_CONTAINMENT_TOLERANCE_RATIO,
    LINE_REGION_MARGIN_RATIO,
)


def _bbox_to_tuple(
    bbox: Any,
    *,
    page_width: float | None = None,
    page_height: float | None = None,
    ocr_1000_units: bool = False,
) -> tuple[float, float, float, float] | None:
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return None
    try:
        x0, y0, x1, y1 = (float(value) for value in bbox)
    except (TypeError, ValueError):
        return None

    if (
        page_width
        and page_height
        and page_width > 1.0
        and page_height > 1.0
        and max(abs(x0), abs(y0), abs(x1), abs(y1)) <= 1.5
    ):
        x0 *= page_width
        x1 *= page_width
        y0 *= page_height
        y1 *= page_height
    elif (
        ocr_1000_units
        and page_width
        and page_height
        and page_width > 1.0
        and page_height > 1.0
    ):
        x0 *= page_width / 1000.0
        x1 *= page_width / 1000.0
        y0 *= page_height / 1000.0
        y1 *= page_height / 1000.0
    elif (
        page_width
        and page_height
        and page_width > 1.0
        and page_height > 1.0
        and min(x0, y0, x1, y1) >= 0.0
        and max(abs(x0), abs(x1)) <= 1000.0
        and max(abs(y0), abs(y1)) <= 1000.0
        and (
            max(abs(x0), abs(x1)) > page_width * 1.05
            or max(abs(y0), abs(y1)) > page_height * 1.05
        )
    ):
        # GLM OCR layout boxes are commonly page-normalized to 0..1000.
        x0 *= page_width / 1000.0
        x1 *= page_width / 1000.0
        y0 *= page_height / 1000.0
        y1 *= page_height / 1000.0

    left, right = sorted((x0, x1))
    top, bottom = sorted((y0, y1))
    return left, top, right, bottom


def _bbox_numeric_values(bbox: Any) -> tuple[float, float, float, float] | None:
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return None
    try:
        return tuple(float(value) for value in bbox)
    except (TypeError, ValueError):
        return None


def _page_uses_ocr_1000_bboxes(
    bboxes: list[Any],
    *,
    page_width: float,
    page_height: float,
) -> bool:
    max_x = 0.0
    max_y = 0.0
    for bbox in bboxes:
        values = _bbox_numeric_values(bbox)
        if values is None:
            continue
        x0, y0, x1, y1 = values
        if min(x0, y0, x1, y1) < 0.0:
            return False
        max_x = max(max_x, abs(x0), abs(x1))
        max_y = max(max_y, abs(y0), abs(y1))

    return (
        max_x <= 1000.0
        and max_y <= 1000.0
        and (max_x > page_width * 1.05 or max_y > page_height * 1.05)
    )


def _page_meta_by_index(
    pdf_line_index: dict[str, Any] | None,
) -> dict[int, dict[str, float]]:
    if not pdf_line_index:
        return {}
    return {
        int(page["page_index"]): {
            "width": float(page["width"]),
            "height": float(page["height"]),
        }
        for page in pdf_line_index.get("pages", [])
        if isinstance(page, dict)
        and isinstance(page.get("page_index"), int)
        and page.get("width") is not None
        and page.get("height") is not None
    }


def _bbox_index_with_pdf_page_bboxes(
    bbox_index: dict[str, Any] | None,
    pdf_line_index: dict[str, Any] | None,
) -> dict[str, Any] | None:
    if not bbox_index or not pdf_line_index:
        return bbox_index

    page_meta = _page_meta_by_index(pdf_line_index)
    if not page_meta:
        return bbox_index

    page_bboxes: dict[int, list[Any]] = {}
    blocks = bbox_index.get("blocks", [])
    if not isinstance(blocks, list):
        return bbox_index

    for block in blocks:
        if not isinstance(block, dict):
            continue
        page_index = block.get("page_index")
        if isinstance(page_index, int):
            page_bboxes.setdefault(page_index, []).append(block.get("bbox_2d"))

    pages_1000 = {
        page_index
        for page_index, bboxes in page_bboxes.items()
        if page_index in page_meta
        and _page_uses_ocr_1000_bboxes(
            bboxes,
            page_width=page_meta[page_index]["width"],
            page_height=page_meta[page_index]["height"],
        )
    }
    if not pages_1000:
        return bbox_index

    normalized_index = dict(bbox_index)
    normalized_blocks: list[Any] = []
    for block in blocks:
        if not isinstance(block, dict):
            normalized_blocks.append(block)
            continue
        page_index = block.get("page_index")
        if not isinstance(page_index, int) or page_index not in pages_1000:
            normalized_blocks.append(block)
            continue
        page = page_meta.get(page_index)
        if page is None:
            normalized_blocks.append(block)
            continue
        bbox = _bbox_to_tuple(
            block.get("bbox_2d"),
            page_width=page["width"],
            page_height=page["height"],
            ocr_1000_units=True,
        )
        if bbox is None:
            normalized_blocks.append(block)
            continue
        normalized_block = dict(block)
        normalized_block["bbox_2d"] = list(bbox)
        normalized_blocks.append(normalized_block)

    normalized_index["blocks"] = normalized_blocks
    return normalized_index


def _expand_rect(
    rect: tuple[float, float, float, float],
    *,
    page_width: float,
    page_height: float,
    margin_ratio: float = LINE_REGION_MARGIN_RATIO,
) -> tuple[float, float, float, float]:
    margin_x = max(1.0, page_width * margin_ratio)
    margin_y = max(1.0, page_height * margin_ratio)
    return (
        max(0.0, rect[0] - margin_x),
        max(0.0, rect[1] - margin_y),
        min(page_width, rect[2] + margin_x),
        min(page_height, rect[3] + margin_y),
    )


def _containment_tolerance(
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


def _rect_contains(
    container: tuple[float, float, float, float],
    rect: tuple[float, float, float, float],
    *,
    tolerance_x: float,
    tolerance_y: float,
) -> bool:
    return (
        rect[0] >= container[0] - tolerance_x
        and rect[2] <= container[2] + tolerance_x
        and rect[1] >= container[1] - tolerance_y
        and rect[3] <= container[3] + tolerance_y
    )


def _rect_intersection_area(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> float:
    ix0 = max(a[0], b[0])
    iy0 = max(a[1], b[1])
    ix1 = min(a[2], b[2])
    iy1 = min(a[3], b[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    return (ix1 - ix0) * (iy1 - iy0)


def _center_inside(
    rect: tuple[float, float, float, float],
    container: tuple[float, float, float, float],
) -> bool:
    cx = (rect[0] + rect[2]) / 2.0
    cy = (rect[1] + rect[3]) / 2.0
    return container[0] <= cx <= container[2] and container[1] <= cy <= container[3]


def _line_spatial_score(
    line_bbox: tuple[float, float, float, float],
    region_bbox: tuple[float, float, float, float],
) -> float:
    line_area = max((line_bbox[2] - line_bbox[0]) * (line_bbox[3] - line_bbox[1]), 1e-6)
    overlap = _rect_intersection_area(line_bbox, region_bbox)
    overlap_ratio = overlap / line_area
    center_bonus = 1.0 if _center_inside(line_bbox, region_bbox) else 0.0
    return max(overlap_ratio, center_bonus)
