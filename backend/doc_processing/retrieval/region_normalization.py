from __future__ import annotations

from collections.abc import Mapping
from collections.abc import Sequence
from typing import Any

from doc_processing.layout.layout_region_types import LineRegion, PdfRegion

NormalizableRegion = PdfRegion | LineRegion


def _number_list(value: Any) -> list[float] | None:
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return None
    numbers: list[float] = []
    for item in value:
        if not isinstance(item, (int, float)):
            return None
        numbers.append(float(item))
    return numbers


def normalize_region(
    region: NormalizableRegion,
    *,
    source: str,
) -> dict[str, Any] | None:
    page_index = region.get("page_index")
    if not isinstance(page_index, int) or isinstance(page_index, bool):
        return None

    bbox = _number_list(region.get("bbox_2d"))
    x0 = y0 = x1 = y1 = None
    if bbox is not None:
        x0, y0, x1, y1 = bbox

    normalized: dict[str, Any] = {
        "page_index": page_index,
        "page_number": page_index + 1,
        "bbox_2d": bbox,
        "x0": x0,
        "y0": y0,
        "x1": x1,
        "y1": y1,
        "source": source,
        "confidence": region.get("confidence"),
    }
    for key in (
        "block_index",
        "global_block_index",
        "line_index",
        "global_line_index",
        "polygon",
        "text_excerpt",
        "coordinate_space",
        "match_mode",
        "inference_reason",
        "geometry_relation",
    ):
        if key in region:
            normalized[key] = region.get(key)
    return normalized


def normalize_regions(
    regions: Sequence[NormalizableRegion],
    *,
    source: str,
) -> list[dict[str, Any]]:
    return [
        normalized_region
        for region in regions
        if (normalized_region := normalize_region(region, source=source)) is not None
    ]


def page_indices_from_regions(
    *region_groups: Sequence[Mapping[str, Any]],
) -> list[int]:
    page_indices: set[int] = set()
    for regions in region_groups:
        for region in regions:
            page_index = region.get("page_index")
            if isinstance(page_index, int):
                page_indices.add(page_index)
    return sorted(page_indices)
