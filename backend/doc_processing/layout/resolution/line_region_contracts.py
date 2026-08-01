from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
from typing import TypeGuard, cast

from ..geometry_types import PdfRect
from ..layout_region_types import (
    GEOMETRY_RELATIONS,
    LINE_MATCH_MODES,
    GeometryRelation,
    InferenceReason,
    InterpolationAnchorStatus,
    LineMatchMode,
    LineRegion,
)
from ..artifacts.pdf_line_index import PdfLine, normalize_geometry_match_text


class LineRegionContractError(ValueError):
    """Line region payload violated the canonical layout contract."""


@dataclass(frozen=True, slots=True)
class ResolvedLineRegion:
    """Line region resolved against the canonical PDF line index contract."""

    line: PdfLine
    effective_line: PdfLine
    match_mode: LineMatchMode | None
    inference_reason: InferenceReason | None
    interpolation_anchor_status: InterpolationAnchorStatus | None
    geometry_relation: GeometryRelation
    sort_key: tuple[int, int, int, int]


_MISSING_GLOBAL_LINE_INDEX = object()


def _is_non_bool_int(value: object) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def line_sort_key(line: PdfLine) -> tuple[int, int, int, int]:
    return (line.page_index, line.global_line_index, line.block_index, line.line_index)


def _required_line_key(region: Mapping[str, object], *, page_index: int) -> int:
    global_line_index = region.get("global_line_index", _MISSING_GLOBAL_LINE_INDEX)
    if not _is_non_bool_int(global_line_index):
        key_context = (
            "<missing>"
            if global_line_index is _MISSING_GLOBAL_LINE_INDEX
            else repr(global_line_index)
        )
        raise LineRegionContractError(
            "PDF-backed alignment shard for page "
            f"{page_index} has malformed global_line_index {key_context}."
        )
    return global_line_index


def _optional_region_int(
    region: Mapping[str, object],
    field: str,
    *,
    page_index: int,
    global_line_index: int,
) -> int | None:
    if field not in region:
        return None
    value = region[field]
    if not _is_non_bool_int(value):
        raise LineRegionContractError(
            "PDF-backed alignment shard for page "
            f"{page_index} line region {global_line_index} has malformed "
            f"{field} {value!r}."
        )
    return value


def _require_region_field_matches_line(
    region: Mapping[str, object],
    field: str,
    expected: int,
    *,
    page_index: int,
    global_line_index: int,
) -> None:
    value = _optional_region_int(
        region,
        field,
        page_index=page_index,
        global_line_index=global_line_index,
    )
    if value is None:
        return
    if value != expected:
        raise LineRegionContractError(
            "PDF-backed alignment shard for page "
            f"{page_index} line region {global_line_index} has {field} "
            f"{value}, expected {expected} from resolved PDF line."
        )


def _validated_text_excerpt(
    region: Mapping[str, object],
    *,
    page_index: int,
    global_line_index: int,
) -> str | None:
    if "text_excerpt" not in region:
        return None
    text_excerpt = region["text_excerpt"]
    if not isinstance(text_excerpt, str):
        raise LineRegionContractError(
            "PDF-backed alignment shard for page "
            f"{page_index} line region {global_line_index} has malformed "
            f"text_excerpt {text_excerpt!r}."
        )
    return text_excerpt


def _require_region_bbox_matches_line(
    region: Mapping[str, object],
    line: PdfLine,
    *,
    page_index: int,
    global_line_index: int,
) -> None:
    if "bbox_2d" not in region:
        return
    try:
        region_bbox = PdfRect.from_bbox(region["bbox_2d"])
    except ValueError as exc:
        raise LineRegionContractError(
            "PDF-backed alignment shard for page "
            f"{page_index} line region {global_line_index} has malformed "
            f"bbox_2d {region['bbox_2d']!r}."
        ) from exc
    expected_bbox = line.bbox_2d.as_tuple
    if all(
        math.isclose(actual, expected, rel_tol=0.0, abs_tol=1e-6)
        for actual, expected in zip(region_bbox.as_tuple, expected_bbox, strict=True)
    ):
        return
    raise LineRegionContractError(
        "PDF-backed alignment shard for page "
        f"{page_index} line region {global_line_index} has bbox_2d "
        f"{list(region_bbox.as_tuple)}, expected {list(expected_bbox)} "
        "from resolved PDF line."
    )


def _validated_match_mode(
    region: Mapping[str, object],
    *,
    page_index: int,
    global_line_index: int,
) -> LineMatchMode | None:
    if "match_mode" not in region:
        return None
    match_mode = region["match_mode"]
    if match_mode not in LINE_MATCH_MODES:
        raise LineRegionContractError(
            "PDF-backed alignment shard for page "
            f"{page_index} line region {global_line_index} has invalid "
            f"match_mode {match_mode!r}."
        )
    return cast(LineMatchMode, match_mode)


def _validated_inference_reason(
    region: Mapping[str, object],
    *,
    page_index: int,
    global_line_index: int,
) -> InferenceReason | None:
    value = region.get("inference_reason")
    if value is None:
        return None
    allowed = {
        "anchor_closure",
        "edge_match",
        "fuzzy_anchor",
        "gapped_edge",
        "anchor_interpolation",
    }
    if value not in allowed:
        raise LineRegionContractError(
            "PDF-backed alignment shard for page "
            f"{page_index} line region {global_line_index} has invalid "
            f"inference_reason {value!r}."
        )
    return cast(InferenceReason, value)


def _validated_interpolation_anchor_status(
    region: Mapping[str, object],
    *,
    page_index: int,
    global_line_index: int,
) -> InterpolationAnchorStatus | None:
    value = region.get("interpolation_anchor_status")
    if value is None:
        return None
    if value not in {"anchored", "unanchored"}:
        raise LineRegionContractError(
            "PDF-backed alignment shard for page "
            f"{page_index} line region {global_line_index} has invalid "
            f"interpolation_anchor_status {value!r}."
        )
    return cast(InterpolationAnchorStatus, value)


def _validated_geometry_relation(
    region: Mapping[str, object],
    *,
    page_index: int,
    global_line_index: int,
) -> GeometryRelation:
    geometry_relation = region.get("geometry_relation")
    if geometry_relation is None:
        return "line_region"
    if geometry_relation not in GEOMETRY_RELATIONS:
        raise LineRegionContractError(
            "PDF-backed alignment shard for page "
            f"{page_index} line region {global_line_index} has invalid "
            f"geometry_relation {geometry_relation!r}."
        )
    return cast(GeometryRelation, geometry_relation)


def _effective_line_for_region(
    line: PdfLine,
    region: Mapping[str, object],
    *,
    page_index: int,
    global_line_index: int,
) -> PdfLine:
    text_excerpt = _validated_text_excerpt(
        region,
        page_index=page_index,
        global_line_index=global_line_index,
    )
    text = line.text if line.text.strip() else text_excerpt or ""
    if text == line.text:
        return line
    return PdfLine(
        page_index=line.page_index,
        block_index=line.block_index,
        line_index=line.line_index,
        global_line_index=line.global_line_index,
        bbox_2d=line.bbox_2d,
        text=text,
        norm=normalize_geometry_match_text(text),
    )


def resolve_line_region(
    region: LineRegion,
    *,
    page_index: int,
    pdf_lines_by_index: Mapping[int, PdfLine],
) -> ResolvedLineRegion:
    region_mapping = cast(Mapping[str, object], region)
    global_line_index = _required_line_key(region_mapping, page_index=page_index)
    line = pdf_lines_by_index.get(global_line_index)
    if line is None:
        raise LineRegionContractError(
            "PDF-backed alignment shard for page "
            f"{page_index} referenced missing PDF line {global_line_index}."
        )
    _require_region_field_matches_line(
        region_mapping,
        "page_index",
        line.page_index,
        page_index=page_index,
        global_line_index=global_line_index,
    )
    _require_region_field_matches_line(
        region_mapping,
        "block_index",
        line.block_index,
        page_index=page_index,
        global_line_index=global_line_index,
    )
    _require_region_field_matches_line(
        region_mapping,
        "line_index",
        line.line_index,
        page_index=page_index,
        global_line_index=global_line_index,
    )
    _require_region_bbox_matches_line(
        region_mapping,
        line,
        page_index=page_index,
        global_line_index=global_line_index,
    )
    match_mode = _validated_match_mode(
        region_mapping,
        page_index=page_index,
        global_line_index=global_line_index,
    )
    inference_reason = _validated_inference_reason(
        region_mapping,
        page_index=page_index,
        global_line_index=global_line_index,
    )
    interpolation_anchor_status = _validated_interpolation_anchor_status(
        region_mapping,
        page_index=page_index,
        global_line_index=global_line_index,
    )
    if inference_reason == "anchor_interpolation":
        if match_mode != "inferred":
            raise LineRegionContractError(
                "PDF-backed alignment shard for page "
                f"{page_index} line region {global_line_index} has inconsistent "
                "interpolation provenance: anchor_interpolation requires "
                "match_mode 'inferred'."
            )
        if interpolation_anchor_status is None:
            raise LineRegionContractError(
                "PDF-backed alignment shard for page "
                f"{page_index} line region {global_line_index} has inconsistent "
                "interpolation provenance: anchor_interpolation requires "
                "interpolation_anchor_status."
            )
    elif interpolation_anchor_status is not None:
        raise LineRegionContractError(
            "PDF-backed alignment shard for page "
            f"{page_index} line region {global_line_index} has inconsistent "
            "interpolation provenance: interpolation_anchor_status requires "
            "inference_reason 'anchor_interpolation'."
        )
    return ResolvedLineRegion(
        line=line,
        effective_line=_effective_line_for_region(
            line,
            region_mapping,
            page_index=page_index,
            global_line_index=global_line_index,
        ),
        match_mode=match_mode,
        inference_reason=inference_reason,
        interpolation_anchor_status=interpolation_anchor_status,
        geometry_relation=_validated_geometry_relation(
            region_mapping,
            page_index=page_index,
            global_line_index=global_line_index,
        ),
        sort_key=line_sort_key(line),
    )
