from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal, cast

from ..layout_region_types import (
    LineCandidateMode,
    LineMatchKind,
    LineRegionSourceMode,
)

LineDirectCandidateMode = Literal["full", "compact_full"]
LineEdgeCandidateMode = Literal["prefix", "suffix"]
LineFuzzyCandidateMode = Literal["fuzzy_full", "fuzzy_prefix", "fuzzy_suffix"]

_LINE_CANDIDATE_MODES: frozenset[str] = frozenset(
    {
        "full",
        "compact_full",
        "prefix",
        "suffix",
        "gapped_edge",
        "fuzzy_full",
        "fuzzy_prefix",
        "fuzzy_suffix",
    }
)
_LINE_DIRECT_CANDIDATE_MODES: frozenset[LineCandidateMode] = frozenset(
    {"full", "compact_full"}
)
_LINE_EDGE_CANDIDATE_MODES: frozenset[LineCandidateMode] = frozenset(
    {"prefix", "suffix"}
)
_LINE_FUZZY_CANDIDATE_MODES: frozenset[LineCandidateMode] = frozenset(
    {"fuzzy_full", "fuzzy_prefix", "fuzzy_suffix"}
)


def parse_line_candidate_mode(value: str) -> LineCandidateMode:
    if value in _LINE_CANDIDATE_MODES:
        return cast(LineCandidateMode, value)
    raise ValueError(f"Unknown line candidate mode: {value!r}")


def line_match_kind_from_candidate_mode(mode: LineCandidateMode) -> LineMatchKind:
    if mode in _LINE_DIRECT_CANDIDATE_MODES:
        return LineMatchKind("direct", None, False)
    if mode in _LINE_EDGE_CANDIDATE_MODES:
        return LineMatchKind("inferred", "edge_match", True)
    if mode == "gapped_edge":
        return LineMatchKind("inferred", "gapped_edge", True)
    if mode in _LINE_FUZZY_CANDIDATE_MODES:
        return LineMatchKind("inferred", "fuzzy_anchor", True)
    raise ValueError(f"Unknown line candidate mode: {mode!r}")


def line_match_kind_from_region_source_mode(
    mode: LineRegionSourceMode,
) -> LineMatchKind:
    if mode == "interpolated":
        return LineMatchKind("inferred", "anchor_interpolation", True)
    return line_match_kind_from_candidate_mode(mode)


def is_strong_line_anchor(
    region: Mapping[str, Any],
    *,
    include_fuzzy: bool = False,
) -> bool:
    match_mode = region.get("match_mode")
    inference_reason = region.get("inference_reason")
    if match_mode == "direct":
        return True
    if inference_reason in {"edge_match", "gapped_edge"}:
        return True
    return include_fuzzy and inference_reason == "fuzzy_anchor"


def is_fuzzy_line_anchor(region: Mapping[str, Any]) -> bool:
    return region.get("inference_reason") == "fuzzy_anchor"
