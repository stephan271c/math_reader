from __future__ import annotations

from typing import Any, TypeAlias

AppPdfRegion: TypeAlias = dict[str, int | list[float]]
AppLineRegion: TypeAlias = dict[str, int | list[float] | None]


def _strict_int_or_none(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _bbox_or_none(value: Any) -> list[float] | None:
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return None
    bbox: list[float] = []
    for item in value:
        if not isinstance(item, (int, float)) or isinstance(item, bool):
            return None
        bbox.append(float(item))
    return bbox


def _page_index_or_none(region: dict[str, Any]) -> int | None:
    page_index = _strict_int_or_none(region.get("page_index"))
    if page_index is not None and page_index >= 0:
        return page_index
    legacy_page_index = _strict_int_or_none(region.get("page"))
    if legacy_page_index is not None and legacy_page_index >= 0:
        return legacy_page_index
    return None


def normalize_pdf_regions_for_app(value: Any) -> list[AppPdfRegion]:
    if not isinstance(value, list):
        return []

    output: list[AppPdfRegion] = []
    for item in value:
        if not isinstance(item, dict):
            continue
        page_index = _page_index_or_none(item)
        bbox = _bbox_or_none(item.get("bbox_2d"))
        if page_index is None or bbox is None:
            continue
        output.append({"page_index": page_index, "bbox_2d": bbox})
    return output


def normalize_line_regions_for_app(value: Any) -> list[AppLineRegion]:
    if not isinstance(value, list):
        return []

    output: list[AppLineRegion] = []
    for item in value:
        if not isinstance(item, dict):
            continue
        page_index = _page_index_or_none(item)
        if page_index is None:
            continue

        bbox = _bbox_or_none(item.get("bbox_2d"))
        global_line_index = _strict_int_or_none(item.get("global_line_index"))
        block_index = _strict_int_or_none(item.get("block_index"))
        line_index = _strict_int_or_none(item.get("line_index"))
        has_block_line_key = block_index is not None and line_index is not None
        if bbox is None and global_line_index is None and not has_block_line_key:
            continue

        region: AppLineRegion = {"page_index": page_index, "bbox_2d": bbox}
        if global_line_index is not None:
            region["global_line_index"] = global_line_index
        if block_index is not None:
            region["block_index"] = block_index
        if line_index is not None:
            region["line_index"] = line_index
        output.append(region)
    return output


def page_indices_from_app_regions(
    *region_groups: list[dict[str, Any]],
) -> list[int]:
    page_indices: set[int] = set()
    for regions in region_groups:
        for region in regions:
            page_index = _page_index_or_none(region)
            if page_index is not None:
                page_indices.add(page_index)
    return sorted(page_indices)
