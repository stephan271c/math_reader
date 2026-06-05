from __future__ import annotations

from typing import Any

from doc_processing.layout.layout_region_types import normalize_region_for_artifact


def normalize_region(
    region: dict[str, Any],
    *,
    source: str,
) -> dict[str, Any] | None:
    return normalize_region_for_artifact(region, source=source)


def normalize_regions(
    regions: list[dict[str, Any]] | None,
    *,
    source: str,
) -> list[dict[str, Any]]:
    if not isinstance(regions, list):
        return []
    return [
        normalized_region
        for region in regions
        if isinstance(region, dict)
        and (normalized_region := normalize_region(region, source=source)) is not None
    ]


def page_indices_from_regions(
    *region_groups: list[dict[str, Any]],
) -> list[int]:
    page_indices: set[int] = set()
    for regions in region_groups:
        for region in regions:
            page_index = region.get("page_index")
            if isinstance(page_index, int):
                page_indices.add(page_index)
    return sorted(page_indices)
