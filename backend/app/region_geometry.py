from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, NotRequired, TypedDict

BBox2D = tuple[float, float, float, float]


class AppPdfRegionPayload(TypedDict):
    page_index: int
    bbox_2d: list[float]


class AppLineRegionPayload(TypedDict):
    page_index: int
    bbox_2d: list[float] | None
    global_line_index: NotRequired[int]
    block_index: NotRequired[int]
    line_index: NotRequired[int]


@dataclass(frozen=True, slots=True)
class AppPdfRegion:
    page_index: int
    bbox_2d: BBox2D

    def to_payload(self) -> AppPdfRegionPayload:
        return {
            "page_index": self.page_index,
            "bbox_2d": list(self.bbox_2d),
        }


@dataclass(frozen=True, slots=True)
class AppLineRegion:
    page_index: int
    bbox_2d: BBox2D | None
    global_line_index: int | None = None
    block_index: int | None = None
    line_index: int | None = None

    @property
    def identity_key(self) -> tuple[object, ...] | None:
        if self.global_line_index is not None:
            return ("global", self.page_index, self.global_line_index)
        if self.block_index is not None and self.line_index is not None:
            return ("block", self.page_index, self.block_index, self.line_index)
        return None

    def to_payload(self) -> AppLineRegionPayload:
        payload: AppLineRegionPayload = {
            "page_index": self.page_index,
            "bbox_2d": list(self.bbox_2d) if self.bbox_2d is not None else None,
        }
        if self.global_line_index is not None:
            payload["global_line_index"] = self.global_line_index
        if self.block_index is not None:
            payload["block_index"] = self.block_index
        if self.line_index is not None:
            payload["line_index"] = self.line_index
        return payload


def _strict_int_or_none(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _bbox_or_none(value: Any) -> BBox2D | None:
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return None
    bbox: list[float] = []
    for item in value:
        if not isinstance(item, (int, float)) or isinstance(item, bool):
            return None
        bbox.append(float(item))
    return bbox[0], bbox[1], bbox[2], bbox[3]


def _page_index_or_none(region: dict[str, Any]) -> int | None:
    page_index = _strict_int_or_none(region.get("page_index"))
    if page_index is not None and page_index >= 0:
        return page_index
    return None


def normalize_pdf_regions_for_app(value: object) -> list[AppPdfRegion]:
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
        output.append(AppPdfRegion(page_index=page_index, bbox_2d=bbox))
    return output


def normalize_line_regions_for_app(value: object) -> list[AppLineRegion]:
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

        output.append(
            AppLineRegion(
                page_index=page_index,
                bbox_2d=bbox,
                global_line_index=global_line_index,
                block_index=block_index,
                line_index=line_index,
            )
        )
    return output


def pdf_regions_to_payload(
    regions: Iterable[AppPdfRegion],
) -> list[AppPdfRegionPayload]:
    return [region.to_payload() for region in regions]


def line_regions_to_payload(
    regions: Iterable[AppLineRegion],
) -> list[AppLineRegionPayload]:
    return [region.to_payload() for region in regions]


def page_indices_from_app_regions(
    *region_groups: Iterable[AppPdfRegion | AppLineRegion],
) -> list[int]:
    page_indices: set[int] = set()
    for regions in region_groups:
        for region in regions:
            page_indices.add(region.page_index)
    return sorted(page_indices)
