from __future__ import annotations

from collections.abc import Mapping
from typing import Any, cast

from ..layout_region_types import LineRegion, PdfRegion


def _region_payload_list(
    value: Any,
    *,
    field_name: str,
    context: str,
) -> list[Mapping[str, Any]]:
    if value is None:
        return []
    if not isinstance(value, list):
        raise ValueError(f"{context} {field_name} must be a list")

    regions: list[Mapping[str, Any]] = []
    for index, item in enumerate(value):
        if not isinstance(item, Mapping):
            raise ValueError(f"{context} {field_name}[{index}] is not an object")
        regions.append(item)
    return regions


def pdf_region_list_from_payload(
    value: Any,
    *,
    field_name: str,
    context: str,
) -> list[PdfRegion]:
    """Validate API-supplied regions that must already be in PDF page space."""
    regions: list[PdfRegion] = []
    for index, region in enumerate(
        _region_payload_list(value, field_name=field_name, context=context)
    ):
        coordinate_space = region.get("coordinate_space")
        if coordinate_space != "pdf_page":
            raise ValueError(
                f"{context} {field_name}[{index}] must be in pdf_page "
                f"coordinate space; got {coordinate_space!r}"
            )

        page_index = region.get("page_index")
        if not isinstance(page_index, int) or isinstance(page_index, bool):
            raise ValueError(f"{context} {field_name}[{index}].page_index is invalid")

        bbox = region.get("bbox_2d")
        if not isinstance(bbox, list) or len(bbox) != 4:
            raise ValueError(f"{context} {field_name}[{index}].bbox_2d is invalid")
        if not all(
            isinstance(item, (int, float)) and not isinstance(item, bool)
            for item in bbox
        ):
            raise ValueError(f"{context} {field_name}[{index}].bbox_2d is invalid")

        regions.append(cast(PdfRegion, dict(region)))
    return regions


def line_region_list_from_payload(
    value: Any,
    *,
    field_name: str,
    context: str,
) -> list[LineRegion]:
    return [
        cast(LineRegion, dict(region))
        for region in _region_payload_list(
            value,
            field_name=field_name,
            context=context,
        )
    ]
