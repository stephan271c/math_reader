"""Geometry-constrained text matching against OCR blocks and PDF lines."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from doc_processing.latex_utils.statements.normalization import normalize_statement_text
from doc_processing.markdown.parsing import (
    is_display_math_end,
    is_display_math_start,
    split_sentence_text,
)

from ..alignment.candidate_lines import candidate_line_groups
from ..artifacts.bbox_index import DocumentBboxIndex, block_positions_for_page
from ..artifacts.pdf_line_index import PdfLineIndex, normalize_geometry_match_text
from ..geometry import block_to_pdf_region
from ..layout_region_config import (
    HIGHLIGHT_THRESHOLDS,
    LINE_ANCHOR_CONTAINED_BONUS,
    LINE_ANCHOR_MAX_SPAN,
    LINE_ANCHOR_OVERLAP_BONUS,
    LINE_ANCHOR_PARTIAL_CONTAINED_BONUS,
    LINE_ANCHOR_SPAN_PENALTY,
    LINE_HIGHLIGHT_THRESHOLDS,
)
from ..layout_region_helpers import accepted_score_match
from ..layout_region_types import (
    AnchorCandidate,
    CandidateLine,
    LineRegion,
    PdfBlockRegion,
    PdfRegion,
    QueryUnit,
    line_to_region,
    merge_line_regions,
)


def _split_sentence_like_units(line: str) -> list[str]:
    stripped = line.strip()
    if not stripped:
        return []
    if any(token in stripped for token in ("$$", "\\[", "\\]", "\\", "$")):
        return [stripped]
    return split_sentence_text(stripped) or [stripped]


def _split_query_units(text: str) -> list[QueryUnit]:
    """Split query text into geometry-match units while keeping display math intact."""
    if not text.strip():
        return []

    raw_units: list[str] = []
    lines = text.splitlines()
    idx = 0
    while idx < len(lines):
        stripped = lines[idx].strip()
        if not stripped:
            idx += 1
            continue

        if is_display_math_start(stripped):
            block_lines = [stripped]
            idx += 1
            while idx < len(lines):
                block_line = lines[idx].strip()
                if block_line:
                    block_lines.append(block_line)
                if is_display_math_end(lines[idx].strip()):
                    idx += 1
                    break
                idx += 1
            raw_units.append("\n".join(block_lines))
            continue

        raw_units.extend(_split_sentence_like_units(stripped))
        idx += 1

    merged_units: list[QueryUnit] = []
    pending_short: str = ""
    for unit in raw_units:
        combined = f"{pending_short} {unit}".strip() if pending_short else unit
        norm = normalize_geometry_match_text(combined)
        if not norm:
            pending_short = ""
            continue

        token_count = len(norm.split())
        if token_count < 3 and not combined.endswith((".", "!", "?", "$$", "\\]")):
            pending_short = combined
            continue

        merged_units.append(QueryUnit(text=combined, norm=norm))
        pending_short = ""

    if pending_short:
        pending_norm = normalize_geometry_match_text(pending_short)
        if pending_norm:
            if merged_units:
                previous = merged_units.pop()
                combined_text = f"{previous.text} {pending_short}".strip()
                combined_norm = normalize_geometry_match_text(combined_text)
                if combined_norm:
                    merged_units.append(
                        QueryUnit(text=combined_text, norm=combined_norm)
                    )
            else:
                merged_units.append(QueryUnit(text=pending_short, norm=pending_norm))

    return merged_units


def _line_span_match(
    query_norm: str,
    lines: list[CandidateLine],
) -> tuple[dict[str, float], float] | None:
    candidate_norm = " ".join(
        item.line_norm for item in lines if item.line_norm
    ).strip()
    if not candidate_norm:
        return None

    accepted = accepted_score_match(
        query_norm,
        candidate_norm,
        thresholds=LINE_HIGHLIGHT_THRESHOLDS,
    )
    if accepted is None:
        return None

    match_score, _composite = accepted
    spatial_score = sum(item.spatial_score for item in lines) / len(lines)
    return match_score, spatial_score


def _line_anchor_candidates_for_unit(
    query_unit: QueryUnit,
    group: list[CandidateLine],
) -> list[AnchorCandidate]:
    query_token_count = max(1, len(query_unit.norm.split()))
    max_line_span = min(
        LINE_ANCHOR_MAX_SPAN, max(1, query_token_count // 6 + 2), len(group)
    )
    candidates: list[AnchorCandidate] = []

    for start in range(len(group)):
        for span_len in range(1, min(max_line_span, len(group) - start) + 1):
            lines = group[start : start + span_len]
            line_match = _line_span_match(query_unit.norm, lines)
            if line_match is None:
                continue

            match_score, spatial_score = line_match
            contained_line_count = sum(
                1 for item in lines if item.geometry_relation == "contained"
            )
            if contained_line_count == len(lines):
                geometry_bonus = LINE_ANCHOR_CONTAINED_BONUS
            elif contained_line_count > 0:
                geometry_bonus = LINE_ANCHOR_PARTIAL_CONTAINED_BONUS
            else:
                geometry_bonus = LINE_ANCHOR_OVERLAP_BONUS

            anchor_score = (
                0.75 * match_score["composite"]
                + 12.0 * spatial_score
                + geometry_bonus
                - LINE_ANCHOR_SPAN_PENALTY * (span_len - 1)
            )
            candidates.append(
                AnchorCandidate(
                    query_unit_index=-1,
                    start_index=start,
                    end_index=start + span_len - 1,
                    anchor_score=round(anchor_score, 4),
                    match_score=match_score,
                    contained_line_count=contained_line_count,
                    spatial_score=spatial_score,
                )
            )

    candidates.sort(
        key=lambda item: (
            -item.anchor_score,
            -item.match_score["composite"],
            -item.contained_line_count,
            item.end_index - item.start_index,
            item.start_index,
        )
    )
    return candidates


def _sequence_sort_key(
    *,
    anchor_count: int,
    total_score: float,
    contained_anchor_count: int,
    covered_span: int,
) -> tuple[int, float, int, int]:
    return (
        1 if anchor_count >= 2 else 0,
        round(total_score, 4),
        contained_anchor_count,
        covered_span,
    )


@dataclass(frozen=True, slots=True)
class _AnchorSelectionState:
    anchor_count: int
    total_score: float
    contained_anchor_count: int
    first_start: int | None
    last_end: int | None
    candidate: AnchorCandidate | None
    next_start: int

    @property
    def covered_span(self) -> int:
        if self.first_start is None or self.last_end is None:
            return 0
        return self.last_end - self.first_start + 1


def _select_anchor_candidates(
    candidates_by_unit: Sequence[Sequence[AnchorCandidate]],
) -> list[AnchorCandidate]:
    def sort_key(state: _AnchorSelectionState) -> tuple[int, float, int, int]:
        return _sequence_sort_key(
            anchor_count=state.anchor_count,
            total_score=state.total_score,
            contained_anchor_count=state.contained_anchor_count,
            covered_span=state.covered_span,
        )

    @lru_cache(maxsize=None)
    def solve(unit_index: int, next_start: int) -> _AnchorSelectionState:
        if unit_index >= len(candidates_by_unit):
            return _AnchorSelectionState(0, 0.0, 0, None, None, None, next_start)

        skip_suffix = solve(unit_index + 1, next_start)
        best = _AnchorSelectionState(
            skip_suffix.anchor_count,
            skip_suffix.total_score,
            skip_suffix.contained_anchor_count,
            skip_suffix.first_start,
            skip_suffix.last_end,
            None,
            next_start,
        )
        best_key = sort_key(best)

        for candidate in candidates_by_unit[unit_index]:
            if candidate.start_index < next_start:
                continue
            suffix = solve(unit_index + 1, candidate.end_index + 1)
            alternative = _AnchorSelectionState(
                suffix.anchor_count + 1,
                candidate.anchor_score + suffix.total_score,
                suffix.contained_anchor_count
                + (1 if candidate.contained_line_count > 0 else 0),
                candidate.start_index,
                suffix.last_end if suffix.last_end is not None else candidate.end_index,
                candidate,
                candidate.end_index + 1,
            )
            key = sort_key(alternative)
            if key > best_key:
                best = alternative
                best_key = key

        return best

    selected: list[AnchorCandidate] = []
    next_start = 0
    for unit_index in range(len(candidates_by_unit)):
        state = solve(unit_index, next_start)
        if state.candidate is not None:
            selected.append(state.candidate)
        next_start = state.next_start
    return selected


def _select_anchor_sequence(
    group: list[CandidateLine], query_units: list[QueryUnit]
) -> list[AnchorCandidate]:
    """Pick monotonic query-to-line anchors inside one contiguous candidate group."""
    if not group or not query_units:
        return []

    candidates_by_unit: list[list[AnchorCandidate]] = []
    for unit_index, query_unit in enumerate(query_units):
        unit_candidates = [
            AnchorCandidate(
                query_unit_index=unit_index,
                start_index=candidate.start_index,
                end_index=candidate.end_index,
                anchor_score=candidate.anchor_score,
                match_score=candidate.match_score,
                contained_line_count=candidate.contained_line_count,
                spatial_score=candidate.spatial_score,
            )
            for candidate in _line_anchor_candidates_for_unit(query_unit, group)
        ]
        candidates_by_unit.append(unit_candidates)

    return _select_anchor_candidates(candidates_by_unit)


def _regions_for_anchor_sequence(
    group: list[CandidateLine],
    anchors: list[AnchorCandidate],
) -> tuple[list[LineRegion], float] | None:
    if not anchors:
        return None

    direct_indices: set[int] = set()
    for anchor in anchors:
        direct_indices.update(range(anchor.start_index, anchor.end_index + 1))

    if len(anchors) >= 2:
        start_index = min(anchor.start_index for anchor in anchors)
        end_index = max(anchor.end_index for anchor in anchors)
        # Multiple anchors imply the intervening rendered lines belong to the
        # same selected passage even when their text did not independently match.
        regions = [
            line_to_region(
                item.line,
                match_mode="direct" if index in direct_indices else "inferred",
                inference_reason=None if index in direct_indices else "anchor_closure",
                geometry_relation=item.geometry_relation,
            )
            for index, item in enumerate(
                group[start_index : end_index + 1], start=start_index
            )
        ]
    else:
        anchor = anchors[0]
        regions = [
            line_to_region(
                item.line,
                match_mode="direct",
                geometry_relation=item.geometry_relation,
            )
            for item in group[anchor.start_index : anchor.end_index + 1]
        ]

    sequence_score = round(sum(anchor.anchor_score for anchor in anchors), 4)
    return regions, sequence_score


def _match_text_to_line_regions_direct(
    text: str,
    *,
    candidate_groups: Sequence[list[CandidateLine]],
    topk: int,
) -> list[LineRegion]:
    query_norm = normalize_geometry_match_text(text)
    if not query_norm:
        return []

    if not candidate_groups:
        return []

    query_token_count = max(1, len(query_norm.split()))
    max_line_span = min(12, max(2, query_token_count // 6 + 3))
    candidates: list[dict[str, Any]] = []

    for group in candidate_groups:
        size = len(group)
        for start in range(size):
            for span_len in range(1, min(max_line_span, size - start) + 1):
                lines = group[start : start + span_len]
                line_match = _line_span_match(query_norm, lines)
                if line_match is None:
                    continue

                match_score, spatial_score = line_match
                final_score = (
                    0.7 * match_score["composite"]
                    + 30.0 * spatial_score
                    - 1.5 * (len(lines) - 1)
                )
                candidates.append(
                    {
                        "match_score": match_score,
                        "final_score": round(final_score, 4),
                        "regions": [
                            line_to_region(
                                item.line,
                                match_mode="direct",
                                geometry_relation=item.geometry_relation,
                            )
                            for item in lines
                        ],
                    }
                )

    if not candidates:
        return []

    candidates.sort(
        key=lambda item: (
            -item["final_score"],
            -item["match_score"]["composite"],
            -item["match_score"]["token_set_ratio"],
            -item["match_score"]["partial_ratio"],
            len(item["regions"]),
            item["regions"][0]["global_line_index"],
        )
    )
    selected = candidates[: max(1, topk)]
    if not selected:
        return []
    return merge_line_regions(candidate["regions"] for candidate in selected)


def match_text_to_line_regions(
    text: str,
    pdf_line_index: PdfLineIndex,
    *,
    bbox_regions: Sequence[PdfRegion],
    topk: int,
) -> list[LineRegion]:
    """Resolve text to PDF line regions using page geometry before fuzzy text score."""
    if not bbox_regions:
        return []

    query_units = _split_query_units(text)
    if not query_units:
        return []

    candidate_groups = candidate_line_groups(pdf_line_index, bbox_regions)
    if not candidate_groups:
        return []

    anchor_results: list[dict[str, Any]] = []
    for group in candidate_groups:
        anchors = _select_anchor_sequence(group, query_units)
        anchor_regions = _regions_for_anchor_sequence(group, anchors)
        if anchor_regions is None:
            continue
        regions, sequence_score = anchor_regions
        anchor_count = len(anchors)
        anchor_results.append(
            {
                "anchor_count": anchor_count,
                "contained_anchor_count": sum(
                    1 for anchor in anchors if anchor.contained_line_count > 0
                ),
                "sequence_score": sequence_score,
                "covered_span": (
                    max(anchor.end_index for anchor in anchors)
                    - min(anchor.start_index for anchor in anchors)
                    + 1
                    if anchors
                    else 0
                ),
                "regions": regions,
            }
        )

    if anchor_results:
        anchor_results.sort(
            key=lambda item: (
                -(1 if item["anchor_count"] >= 2 else 0),
                -item["sequence_score"],
                -item["anchor_count"],
                -item["contained_anchor_count"],
                -item["covered_span"],
                item["regions"][0]["global_line_index"],
            )
        )
        selected = anchor_results[: max(1, topk)]
        if selected:
            return merge_line_regions(candidate["regions"] for candidate in selected)

    return _match_text_to_line_regions_direct(
        text,
        candidate_groups=candidate_groups,
        topk=topk,
    )


def match_text_to_regions(
    text: str,
    bbox_index: DocumentBboxIndex | None,
    *,
    max_block_span: int,
    topk: int,
    page_meta: dict[int, dict[str, float]],
) -> list[PdfBlockRegion]:
    if bbox_index is None or not page_meta:
        return []

    query_norm = normalize_statement_text(text)
    if not query_norm:
        return []

    blocks = bbox_index["blocks"]
    candidates: list[dict[str, Any]] = []

    page_to_blocks = bbox_index["page_to_blocks"]
    for page_index in page_to_blocks:
        block_indices = block_positions_for_page(bbox_index, page_index)
        size = len(block_indices)
        for start in range(size):
            for span_len in range(1, max_block_span + 1):
                end = start + span_len
                if end > size:
                    break

                span = block_indices[start:end]
                span_text = "\n".join(blocks[idx]["content"] for idx in span)
                candidate_norm = normalize_statement_text(span_text)
                if not candidate_norm:
                    continue

                accepted = accepted_score_match(
                    query_norm,
                    candidate_norm,
                    thresholds=HIGHLIGHT_THRESHOLDS,
                )
                if accepted is None:
                    continue
                match_score, _composite = accepted

                regions = [
                    region
                    for idx in span
                    if (region := block_to_pdf_region(blocks[idx], page_meta))
                    is not None
                ]
                if len(regions) != len(span):
                    continue

                candidates.append(
                    {
                        "page_index": page_index,
                        "match_score": match_score,
                        "regions": regions,
                    }
                )

    candidates.sort(
        key=lambda item: (
            -item["match_score"]["composite"],
            -item["match_score"]["token_set_ratio"],
            -item["match_score"]["partial_ratio"],
            item["regions"][0]["global_block_index"],
        )
    )
    selected = candidates[: max(1, topk)]
    if not selected:
        return []
    return selected[0]["regions"]
