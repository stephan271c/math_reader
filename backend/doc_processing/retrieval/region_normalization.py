from __future__ import annotations

from collections.abc import Mapping
from collections.abc import Sequence
from math import isfinite
from typing import Any

from doc_processing.layout.layout_region_types import LineRegion, PdfRegion

NormalizableRegion = PdfRegion | LineRegion


def _strict_region_mapping(value: Any, *, field_path: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{field_path} must be a mapping")
    return value


def _strict_page_index(value: Any, *, field_path: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"{field_path} must be a non-negative integer")
    if value < 0:
        raise ValueError(f"{field_path} must be a non-negative integer")
    return value


def _strict_bbox_2d(value: Any, *, field_path: str) -> list[float]:
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        raise ValueError(f"{field_path} must contain exactly four numeric values")
    numbers: list[float] = []
    for item in value:
        if not isinstance(item, (int, float)) or isinstance(item, bool):
            raise ValueError(
                f"{field_path} must contain exactly four finite numeric values"
            )
        number = float(item)
        if not isfinite(number):
            raise ValueError(
                f"{field_path} must contain exactly four finite numeric values"
            )
        numbers.append(number)
    return numbers


def normalize_region(
    region: NormalizableRegion,
    *,
    source: str,
) -> dict[str, Any]:
    region_mapping = _strict_region_mapping(
        region,
        field_path=f"{source} region",
    )
    page_index = _strict_page_index(
        region_mapping.get("page_index"),
        field_path=f"{source} region.page_index",
    )
    bbox = _strict_bbox_2d(
        region_mapping.get("bbox_2d"),
        field_path=f"{source} region.bbox_2d",
    )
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
        "confidence": region_mapping.get("confidence"),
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
        if key in region_mapping:
            normalized[key] = region_mapping.get(key)
    return normalized


def normalize_regions(
    regions: Sequence[NormalizableRegion],
    *,
    source: str,
) -> list[dict[str, Any]]:
    normalized_regions: list[dict[str, Any]] = []
    for index, region in enumerate(regions):
        try:
            normalized_regions.append(normalize_region(region, source=source))
        except ValueError as exc:
            raise ValueError(f"{source} regions[{index}] is invalid: {exc}") from exc
    return normalized_regions


def page_indices_from_regions(
    *region_groups: Sequence[Mapping[str, Any]],
) -> list[int]:
    page_indices: set[int] = set()
    for group_index, regions in enumerate(region_groups):
        for region_index, region in enumerate(regions):
            page_indices.add(
                _strict_page_index(
                    region.get("page_index"),
                    field_path=(
                        f"region_groups[{group_index}][{region_index}].page_index"
                    ),
                )
            )
    return sorted(page_indices)
