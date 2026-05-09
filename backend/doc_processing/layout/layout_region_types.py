from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from .pdf_line_index import PdfLine, normalize_geometry_match_text


@dataclass(frozen=True, slots=True)
class DocumentFragmentSpan:
    start: int
    end: int
    block_region: dict[str, Any]
    line_regions: tuple[dict[str, Any], ...]


@dataclass(frozen=True, slots=True)
class MarkdownBlockSpan:
    block: dict[str, Any]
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

        line_norm = self.line_norm or str(line.norm or normalize_geometry_match_text(line.text))
        if line_norm != self.line_norm:
            object.__setattr__(self, "line_norm", line_norm)
        if not self.line_tokens:
            object.__setattr__(self, "line_tokens", tuple(line_norm.split()))


@dataclass(frozen=True, slots=True)
class QueryUnit:
    text: str
    norm: str


@dataclass(frozen=True, slots=True)
class NormalizedToken:
    value: str
    raw_start: int
    raw_end: int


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


def _region_sort_key(region: dict[str, Any]) -> tuple[int, int, int, int, int]:
    return (
        region.get("page_index", -1),
        region.get("global_block_index", -1),
        region.get("global_line_index", -1),
        region.get("block_index", -1),
        region.get("line_index", -1),
    )


def block_to_region(block: dict[str, Any]) -> dict[str, Any]:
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
    match_mode: str | None = None,
    inference_reason: str | None = None,
    geometry_relation: str | None = None,
) -> dict[str, Any]:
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


def merge_regions(region_groups: Iterable[Iterable[dict[str, Any]]]) -> list[dict[str, Any]]:
    seen: set[tuple[Any, ...]] = set()
    merged: list[dict[str, Any]] = []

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
            merged.append(region)

    merged.sort(key=_region_sort_key)
    return merged


def _normalize_tokens_with_spans(text: str) -> list[NormalizedToken]:
    tokens: list[NormalizedToken] = []
    for match in re.finditer(r"\S+", text):
        raw = match.group(0)
        normalized = normalize_geometry_match_text(raw)
        if not normalized:
            continue
        for part in normalized.split():
            if part:
                tokens.append(
                    NormalizedToken(
                        value=part,
                        raw_start=match.start(),
                        raw_end=match.end(),
                    )
                )
    return tokens


def _token_values(tokens: list[NormalizedToken]) -> list[str]:
    return [token.value for token in tokens]
