from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Literal, NamedTuple, TypedDict

from .pdf_line_index import PdfLine, normalize_geometry_match_text
from .bbox_index import IndexedOcrBlock

LineMatchMode = Literal["direct", "inferred"]
InferenceReason = Literal[
    "anchor_closure",
    "edge_match",
    "fuzzy_anchor",
    "gapped_edge",
    "anchor_interpolation",
]
LineCandidateMode = Literal[
    "full",
    "compact_full",
    "prefix",
    "suffix",
    "gapped_edge",
]
GeometryRelation = Literal["contained", "overlap", "line_region"]


class BlockRegion(TypedDict, total=False):
    page_index: int
    block_index: int
    global_block_index: int
    bbox_2d: list[float] | None
    polygon: list[list[float]]
    text_excerpt: str


class LineRegion(TypedDict, total=False):
    page_index: int
    block_index: int
    line_index: int
    global_line_index: int
    bbox_2d: list[float] | None
    polygon: list[list[float]]
    text_excerpt: str
    match_mode: LineMatchMode
    inference_reason: InferenceReason | None
    geometry_relation: GeometryRelation | str | None


Region = BlockRegion | LineRegion


class LineMatchKind(NamedTuple):
    match_mode: LineMatchMode
    inference_reason: InferenceReason | None
    is_inferred: bool


@dataclass(frozen=True, slots=True)
class DocumentFragmentSpan:
    start: int
    end: int
    block_region: BlockRegion
    line_regions: tuple[LineRegion, ...]


@dataclass(frozen=True, slots=True)
class MarkdownBlockSpan:
    block: IndexedOcrBlock
    start: int
    end: int


@dataclass(frozen=True, slots=True)
class CandidateLine:
    line: PdfLine | dict[str, Any]
    group_index: int
    line_index_in_group: int
    spatial_score: float
    geometry_relation: str
    line_norm: str = ""
    line_tokens: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        line = self.line
        if not isinstance(line, PdfLine):
            line = PdfLine.from_mapping(line)
            object.__setattr__(self, "line", line)

        line_norm = self.line_norm or str(
            line.norm or normalize_geometry_match_text(line.text)
        )
        if line_norm != self.line_norm:
            object.__setattr__(self, "line_norm", line_norm)
        if not self.line_tokens:
            object.__setattr__(self, "line_tokens", tuple(line_norm.split()))


@dataclass(frozen=True, slots=True)
class QueryUnit:
    text: str
    norm: str


@dataclass(frozen=True, slots=True)
class LineSpanCandidate:
    line_offset: int
    token_start: int
    token_end: int
    raw_start: int
    raw_end: int
    score: float
    mode: str


@dataclass(frozen=True, slots=True)
class AnchorCandidate:
    query_unit_index: int
    start_index: int
    end_index: int
    anchor_score: float
    match_score: dict[str, float]
    contained_line_count: int
    spatial_score: float


def line_match_kind_from_candidate_mode(mode: str) -> LineMatchKind:
    if mode in {"full", "compact_full"}:
        return LineMatchKind("direct", None, False)
    if mode in {"prefix", "suffix"}:
        return LineMatchKind("inferred", "edge_match", True)
    if mode.startswith("fuzzy_"):
        return LineMatchKind("inferred", "fuzzy_anchor", True)
    if mode == "gapped_edge":
        return LineMatchKind("inferred", "gapped_edge", True)
    return LineMatchKind("inferred", "anchor_interpolation", True)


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


def _region_sort_key(region: Mapping[str, Any]) -> tuple[int, int, int, int, int]:
    return (
        region.get("page_index", -1),
        region.get("global_block_index", -1),
        region.get("global_line_index", -1),
        region.get("block_index", -1),
        region.get("line_index", -1),
    )


def block_to_region(block: Mapping[str, Any]) -> BlockRegion:
    return {
        "page_index": block["page_index"],
        "block_index": block["block_index"],
        "global_block_index": block["global_block_index"],
        "bbox_2d": block.get("bbox_2d"),
        "polygon": block.get("polygon"),
        "text_excerpt": block.get("content", "")[:220],
    }


def line_to_region(
    line: PdfLine | dict[str, Any],
    *,
    match_mode: LineMatchMode | None = None,
    inference_reason: InferenceReason | None = None,
    geometry_relation: str | None = None,
) -> LineRegion:
    if isinstance(line, PdfLine):
        line = line.to_dict()
    region = {
        "page_index": line["page_index"],
        "block_index": line["block_index"],
        "line_index": line["line_index"],
        "global_line_index": line["global_line_index"],
        "bbox_2d": line.get("bbox_2d"),
        "polygon": line.get("polygon"),
        "text_excerpt": line.get("text", "")[:220],
    }
    if match_mode:
        region["match_mode"] = match_mode
    if inference_reason:
        region["inference_reason"] = inference_reason
    if geometry_relation:
        region["geometry_relation"] = geometry_relation
    return region


def merge_regions(
    region_groups: Iterable[Iterable[Region | Mapping[str, Any]]],
) -> list[Region]:
    seen: set[tuple[Any, ...]] = set()
    merged: list[Region] = []

    for region_group in region_groups:
        for region in region_group:
            if not isinstance(region, dict):
                continue
            key = (
                region.get("page_index"),
                region.get("block_index"),
                region.get("global_block_index"),
                region.get("line_index"),
                region.get("global_line_index"),
            )
            if key in seen:
                continue
            seen.add(key)
            merged.append(dict(region))  # type: ignore[arg-type]

    merged.sort(key=_region_sort_key)
    return merged


def block_region_to_dict(region: BlockRegion) -> dict[str, Any]:
    return dict(region)


def line_region_to_dict(region: LineRegion) -> dict[str, Any]:
    return dict(region)


def _number_list(value: Any) -> list[float] | None:
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return None
    numbers: list[float] = []
    for item in value:
        if not isinstance(item, (int, float)):
            return None
        numbers.append(float(item))
    return numbers


def normalize_region_for_artifact(
    region: Region | Mapping[str, Any],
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
        "match_mode",
        "inference_reason",
        "geometry_relation",
    ):
        if key in region:
            normalized[key] = region.get(key)
    return normalized
