from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from math import isfinite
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


class RegionGeometryContractError(ValueError):
    """Raised when region payloads violate the app geometry contract."""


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


def _strict_non_negative_int(value: Any, *, field_path: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise RegionGeometryContractError(
            f"{field_path} must be a strict non-negative integer; "
            f"got {type(value).__name__}."
        )
    if value < 0:
        raise RegionGeometryContractError(
            f"{field_path} must be a strict non-negative integer; got {value}."
        )
    return value


def _optional_strict_non_negative_int(
    region: Mapping[str, Any],
    key: str,
    *,
    field_path: str,
) -> int | None:
    if key not in region:
        return None
    return _strict_non_negative_int(region[key], field_path=f"{field_path}.{key}")


def _bbox_2d(value: Any, *, field_path: str) -> BBox2D:
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        raise RegionGeometryContractError(
            f"{field_path} must be a list or tuple with exactly four numeric values."
        )
    bbox: list[float] = []
    for item in value:
        if not isinstance(item, (int, float)) or isinstance(item, bool):
            raise RegionGeometryContractError(
                f"{field_path} must contain only numeric values; "
                f"got {type(item).__name__}."
            )
        number = float(item)
        if not isfinite(number):
            raise RegionGeometryContractError(
                f"{field_path} must contain only finite numeric values."
            )
        bbox.append(number)
    x0, y0, x1, y1 = bbox
    if x0 > x1 or y0 > y1:
        raise RegionGeometryContractError(
            f"{field_path} must satisfy x0 <= x1 and y0 <= y1."
        )
    return x0, y0, x1, y1


def _optional_bbox_2d(
    region: Mapping[str, Any],
    *,
    field_path: str,
) -> BBox2D | None:
    if "bbox_2d" not in region or region["bbox_2d"] is None:
        return None
    return _bbox_2d(region["bbox_2d"], field_path=f"{field_path}.bbox_2d")


def _required_bbox_2d(region: Mapping[str, Any], *, field_path: str) -> BBox2D:
    if "bbox_2d" not in region:
        raise RegionGeometryContractError(f"{field_path}.bbox_2d is required.")
    return _bbox_2d(region["bbox_2d"], field_path=f"{field_path}.bbox_2d")


def _region_payload_list(
    value: object,
    *,
    field_name: str,
) -> list[Mapping[str, Any]]:
    if not isinstance(value, list):
        raise RegionGeometryContractError(
            f"{field_name} must be a list; got {type(value).__name__}."
        )
    regions: list[Mapping[str, Any]] = []
    for index, item in enumerate(value):
        if not isinstance(item, Mapping):
            raise RegionGeometryContractError(
                f"{field_name}[{index}] must be a mapping; got {type(item).__name__}."
            )
        regions.append(item)
    return regions


def _page_index(region: Mapping[str, Any], *, field_path: str) -> int:
    if "page_index" not in region:
        raise RegionGeometryContractError(f"{field_path}.page_index is required.")
    return _strict_non_negative_int(
        region["page_index"],
        field_path=f"{field_path}.page_index",
    )


def normalize_pdf_regions_for_app(
    value: object,
    *,
    field_name: str = "pdf_regions",
) -> list[AppPdfRegion]:
    regions = _region_payload_list(value, field_name=field_name)
    output: list[AppPdfRegion] = []
    for index, item in enumerate(regions):
        field_path = f"{field_name}[{index}]"
        output.append(
            AppPdfRegion(
                page_index=_page_index(item, field_path=field_path),
                bbox_2d=_required_bbox_2d(item, field_path=field_path),
            )
        )
    return output


def normalize_line_regions_for_app(
    value: object,
    *,
    field_name: str = "line_regions",
) -> list[AppLineRegion]:
    regions = _region_payload_list(value, field_name=field_name)
    output: list[AppLineRegion] = []
    for index, item in enumerate(regions):
        field_path = f"{field_name}[{index}]"
        page_index = _page_index(item, field_path=field_path)
        bbox = _optional_bbox_2d(item, field_path=field_path)
        global_line_index = _optional_strict_non_negative_int(
            item,
            "global_line_index",
            field_path=field_path,
        )
        block_index = _optional_strict_non_negative_int(
            item,
            "block_index",
            field_path=field_path,
        )
        line_index = _optional_strict_non_negative_int(
            item,
            "line_index",
            field_path=field_path,
        )
        has_block_index = block_index is not None
        has_line_index = line_index is not None
        if has_block_index != has_line_index:
            raise RegionGeometryContractError(
                f"{field_path} must include both block_index and line_index or neither."
            )
        if bbox is None and global_line_index is None and not has_block_index:
            raise RegionGeometryContractError(
                f"{field_path} must include bbox_2d, global_line_index, "
                "or both block_index and line_index."
            )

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
