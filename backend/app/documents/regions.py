"""App-owned region geometry contracts shared by statements, retrieval, and chat.

Region coordinates are PDF-space ``bbox_2d`` values. Page, block, and line
indices are zero-based and validated before persistence or API serialization.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from itertools import islice
from typing import Any, Literal, NotRequired, TypedDict

from doc_processing.layout.geometry_types import BBox2D, parse_strict_bbox_2d


class AppPdfRegionPayload(TypedDict):
    """JSON-compatible PDF-space region payload for one page."""

    page_index: int
    bbox_2d: list[float]


class AppLineRegionPayload(TypedDict):
    """JSON-compatible line region payload resolved by geometry or line identity."""

    page_index: int
    bbox_2d: list[float] | None
    global_line_index: NotRequired[int]
    block_index: NotRequired[int]
    line_index: NotRequired[int]


class CitationLineTarget(TypedDict):
    """Preferred line-aware navigation geometry for one citation."""

    kind: Literal["lines"]
    regions: list[AppLineRegionPayload]


class CitationPdfTarget(TypedDict):
    """Fallback PDF navigation geometry for one citation."""

    kind: Literal["pdf"]
    pageIndices: list[int]
    regions: list[AppPdfRegionPayload]


CitationPreferredTarget = CitationLineTarget | CitationPdfTarget
MAX_CITATION_TARGET_REGIONS = 64


class RegionGeometryContractError(ValueError):
    """Raised when region payloads violate the app geometry contract."""


@dataclass(frozen=True, slots=True)
class AppPdfRegion:
    """Canonical app PDF region on a zero-based page."""

    page_index: int
    bbox_2d: BBox2D

    def to_payload(self) -> AppPdfRegionPayload:
        return {
            "page_index": self.page_index,
            "bbox_2d": list(self.bbox_2d),
        }


@dataclass(frozen=True, slots=True)
class AppLineRegion:
    """Canonical line region identified by geometry or PDF line indexes."""

    page_index: int
    bbox_2d: BBox2D | None
    global_line_index: int | None = None
    block_index: int | None = None
    line_index: int | None = None

    @property
    def identity_key(self) -> tuple[object, ...] | None:
        """Return a stable de-duplication key when line identity is available."""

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
    try:
        return parse_strict_bbox_2d(value, field_path=field_path)
    except ValueError as exc:
        raise RegionGeometryContractError(str(exc)) from exc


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
    """Validate JSON-like PDF regions into app-owned dataclasses."""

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
    """Validate JSON-like line regions into app-owned dataclasses."""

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
        # Page-local line identity is only meaningful as a complete block/line
        # pair; otherwise callers must use geometry or a global line index.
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


def preferred_citation_target(
    *,
    page_indices: Iterable[int],
    line_regions: Iterable[AppLineRegion],
    pdf_regions: Iterable[AppPdfRegion],
) -> CitationPreferredTarget | None:
    """Project one preferred citation geometry channel for browser navigation."""

    drawable_line_regions = (
        region for region in line_regions if region.bbox_2d is not None
    )
    line_payloads = line_regions_to_payload(
        islice(drawable_line_regions, MAX_CITATION_TARGET_REGIONS)
    )
    if line_payloads:
        return {"kind": "lines", "regions": line_payloads}

    page_index_values = list(islice(page_indices, MAX_CITATION_TARGET_REGIONS))
    pdf_payloads = pdf_regions_to_payload(
        islice(pdf_regions, MAX_CITATION_TARGET_REGIONS)
    )
    if page_index_values or pdf_payloads:
        return {
            "kind": "pdf",
            "pageIndices": page_index_values,
            "regions": pdf_payloads,
        }
    return None


def _bbox_2d_from_canonical_payload(value: list[float]) -> BBox2D:
    if not isinstance(value, list):
        raise TypeError("Canonical bbox_2d payload must decode to a list.")
    x0, y0, x1, y1 = value
    return x0, y0, x1, y1


def hydrate_pdf_regions_from_canonical_payload(
    payloads: list[AppPdfRegionPayload],
) -> list[AppPdfRegion]:
    """Mechanically hydrate app-written PDF region payloads."""

    if not isinstance(payloads, list):
        raise TypeError("Canonical PDF region payloads must decode to a list.")
    return [
        AppPdfRegion(
            page_index=payload["page_index"],
            bbox_2d=_bbox_2d_from_canonical_payload(payload["bbox_2d"]),
        )
        for payload in payloads
    ]


def hydrate_line_regions_from_canonical_payload(
    payloads: list[AppLineRegionPayload],
) -> list[AppLineRegion]:
    """Mechanically hydrate app-written line region payloads."""

    if not isinstance(payloads, list):
        raise TypeError("Canonical line region payloads must decode to a list.")
    rows: list[AppLineRegion] = []
    for payload in payloads:
        bbox_payload = payload["bbox_2d"]
        rows.append(
            AppLineRegion(
                page_index=payload["page_index"],
                bbox_2d=(
                    None
                    if bbox_payload is None
                    else _bbox_2d_from_canonical_payload(bbox_payload)
                ),
                global_line_index=payload.get("global_line_index"),
                block_index=payload.get("block_index"),
                line_index=payload.get("line_index"),
            )
        )
    return rows


def page_indices_from_app_regions(
    *region_groups: Iterable[AppPdfRegion | AppLineRegion],
) -> list[int]:
    page_indices: set[int] = set()
    for regions in region_groups:
        for region in regions:
            page_indices.add(region.page_index)
    return sorted(page_indices)
