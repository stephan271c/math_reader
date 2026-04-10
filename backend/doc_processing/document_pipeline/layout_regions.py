from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from doc_processing.statement_verifier.normalize import normalize_statement_text
from doc_processing.statement_verifier.scoring import score_statements

from .pdf_line_index import normalize_geometry_match_text
from .statement_offsets import find_statement_span

HIGHLIGHT_TOKEN_SET_MIN = 70.0
HIGHLIGHT_PARTIAL_MIN = 84.0
HIGHLIGHT_COMPOSITE_MIN = 72.0
LINE_HIGHLIGHT_TOKEN_SET_MIN = 64.0
LINE_HIGHLIGHT_PARTIAL_MIN = 76.0
LINE_HIGHLIGHT_COMPOSITE_MIN = 66.0
LINE_REGION_MARGIN_RATIO = 0.01
LINE_REGION_MIN_OVERLAP = 0.6
LINE_REGION_CONTAINMENT_TOLERANCE_RATIO = 0.0025
LINE_REGION_CONTAINMENT_TOLERANCE_MIN = 0.75
LINE_ANCHOR_MAX_SPAN = 4
LINE_ANCHOR_CONTAINED_BONUS = 6.0
LINE_ANCHOR_PARTIAL_CONTAINED_BONUS = 2.0
LINE_ANCHOR_OVERLAP_BONUS = 0.5
LINE_ANCHOR_SPAN_PENALTY = 0.75
BLOCK_ALIGN_FUZZY_TOKEN_SET_MIN = 78.0
BLOCK_ALIGN_FUZZY_PARTIAL_MIN = 84.0
BLOCK_ALIGN_FUZZY_COMPOSITE_MIN = 74.0

DISPLAY_MATH_START_RE = re.compile(r"^\s*(\$\$|\\\[)")
DISPLAY_MATH_END_RE = re.compile(r"(\$\$|\\\])\s*$")
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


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
    line: dict[str, Any]
    group_index: int
    line_index_in_group: int
    spatial_score: float
    geometry_relation: str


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


def _region_sort_key(region: dict[str, Any]) -> tuple[int, int, int]:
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
    line: dict[str, Any],
    *,
    match_mode: str | None = None,
    inference_reason: str | None = None,
    geometry_relation: str | None = None,
) -> dict[str, Any]:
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
                tokens.append(NormalizedToken(value=part, raw_start=match.start(), raw_end=match.end()))
    return tokens


def _token_values(tokens: list[NormalizedToken]) -> list[str]:
    return [token.value for token in tokens]


def _find_token_sequence_matches(
    haystack: list[str],
    needle: list[str],
    *,
    start_token: int = 0,
    end_token: int | None = None,
) -> list[tuple[int, int]]:
    if not needle:
        return []
    if end_token is None:
        end_token = len(haystack)
    end_token = max(start_token, min(end_token, len(haystack)))
    max_start = end_token - len(needle)
    if max_start < start_token:
        return []

    matches: list[tuple[int, int]] = []
    for index in range(start_token, max_start + 1):
        if haystack[index : index + len(needle)] == needle:
            matches.append((index, index + len(needle)))
    return matches


def _line_token_variants(line_text: str) -> list[tuple[str, list[str], int]]:
    full_tokens = normalize_geometry_match_text(line_text).split()
    if not full_tokens:
        return []

    variants: list[tuple[str, list[str], int]] = [("full", full_tokens, len(full_tokens))]
    unique: set[tuple[str, ...]] = {tuple(full_tokens)}
    if len(full_tokens) >= 4:
        for count in (8, 6, 4, 3):
            if len(full_tokens) <= count:
                continue
            prefix = tuple(full_tokens[:count])
            if prefix not in unique:
                unique.add(prefix)
                variants.append(("prefix", list(prefix), count))
            suffix = tuple(full_tokens[-count:])
            if suffix not in unique:
                unique.add(suffix)
                variants.append(("suffix", list(suffix), count))
    return variants


def _candidate_region_for_tokens(
    block_tokens: list[NormalizedToken],
    *,
    token_start: int,
    token_end: int,
) -> tuple[int, int] | None:
    if not block_tokens or token_start >= token_end:
        return None
    token_start = max(0, min(token_start, len(block_tokens) - 1))
    token_end = max(token_start + 1, min(token_end, len(block_tokens)))
    return block_tokens[token_start].raw_start, block_tokens[token_end - 1].raw_end


def _window_length_bounds(expected_len: int, available_len: int) -> range:
    expected_len = max(1, expected_len)
    slack = max(2, expected_len // 2)
    lower = max(1, expected_len - slack)
    upper = min(available_len, expected_len + slack)
    return range(lower, upper + 1)


def _accept_fuzzy_anchor(
    query_norm: str,
    candidate_norm: str,
) -> tuple[dict[str, float], float] | None:
    scores = score_statements(query_norm, candidate_norm).as_dict(precision=4)
    if not (
        scores["token_set_ratio"] >= BLOCK_ALIGN_FUZZY_TOKEN_SET_MIN
        or scores["partial_ratio"] >= BLOCK_ALIGN_FUZZY_PARTIAL_MIN
        or scores["composite"] >= BLOCK_ALIGN_FUZZY_COMPOSITE_MIN
    ):
        return None
    return scores, scores["composite"]


def _fuzzy_line_span_candidates(
    *,
    line: CandidateLine,
    line_offset: int,
    variant_tokens: list[str],
    mode: str,
    block_tokens: list[NormalizedToken],
    block_values: list[str],
    start_token: int,
    end_token: int,
) -> list[LineSpanCandidate]:
    available_len = max(0, end_token - start_token)
    if not variant_tokens or available_len <= 0:
        return []

    query_norm = " ".join(variant_tokens)
    candidates: list[LineSpanCandidate] = []
    for span_len in _window_length_bounds(len(variant_tokens), available_len):
        max_start = end_token - span_len
        for token_start in range(start_token, max_start + 1):
            token_end = token_start + span_len
            candidate_norm = " ".join(block_values[token_start:token_end])
            accepted = _accept_fuzzy_anchor(query_norm, candidate_norm)
            if accepted is None:
                continue
            scores, composite = accepted
            raw_span = _candidate_region_for_tokens(
                block_tokens,
                token_start=token_start,
                token_end=token_end,
            )
            if raw_span is None:
                continue
            span_penalty = abs(span_len - len(variant_tokens))
            base_score = 82.0 if mode == "full" else 66.0
            score = round(
                base_score
                + 0.18 * composite
                + 0.10 * scores["token_set_ratio"]
                + 6.0 * line.spatial_score
                - 1.0 * span_penalty,
                4,
            )
            candidates.append(
                LineSpanCandidate(
                    line_offset=line_offset,
                    token_start=token_start,
                    token_end=token_end,
                    raw_start=raw_span[0],
                    raw_end=raw_span[1],
                    score=score,
                    mode=f"fuzzy_{mode}",
                )
            )
    return candidates


def _gapped_edge_line_span_candidates(
    *,
    line: CandidateLine,
    line_offset: int,
    block_tokens: list[NormalizedToken],
    block_values: list[str],
    start_token: int,
    end_token: int,
) -> list[LineSpanCandidate]:
    full_tokens = normalize_geometry_match_text(str(line.line.get("text") or "")).split()
    if len(full_tokens) < 5:
        return []

    edge_counts = [count for count in (6, 4, 3, 2) if len(full_tokens) >= count * 2 + 1]
    if not edge_counts:
        return []

    by_span: dict[tuple[int, int], LineSpanCandidate] = {}
    for prefix_count in edge_counts:
        prefix_tokens = full_tokens[:prefix_count]
        prefix_candidates = _variant_span_candidates(
            line=line,
            line_offset=line_offset,
            variant_tokens=prefix_tokens,
            mode="prefix",
            block_tokens=block_tokens,
            block_values=block_values,
            start_token=start_token,
            end_token=end_token,
        )
        if not prefix_candidates:
            continue

        for suffix_count in edge_counts:
            if prefix_count + suffix_count >= len(full_tokens):
                continue
            suffix_tokens = full_tokens[-suffix_count:]
            suffix_candidates = _variant_span_candidates(
                line=line,
                line_offset=line_offset,
                variant_tokens=suffix_tokens,
                mode="suffix",
                block_tokens=block_tokens,
                block_values=block_values,
                start_token=start_token,
                end_token=end_token,
            )
            if not suffix_candidates:
                continue

            for prefix in prefix_candidates[:6]:
                for suffix in suffix_candidates[:6]:
                    if suffix.token_start < prefix.token_end:
                        continue
                    if suffix.token_end > end_token or prefix.token_start < start_token:
                        continue

                    expected_middle = len(full_tokens) - prefix_count - suffix_count
                    actual_middle = max(0, suffix.token_start - prefix.token_end)
                    coverage = (prefix_count + suffix_count) / len(full_tokens)
                    gap_penalty = abs(actual_middle - expected_middle)
                    score = round(
                        0.45 * prefix.score
                        + 0.45 * suffix.score
                        + 18.0 * coverage
                        - 1.25 * gap_penalty,
                        4,
                    )
                    candidate = LineSpanCandidate(
                        line_offset=line_offset,
                        token_start=prefix.token_start,
                        token_end=suffix.token_end,
                        raw_start=prefix.raw_start,
                        raw_end=suffix.raw_end,
                        score=score,
                        mode="gapped_edge",
                    )
                    key = (candidate.token_start, candidate.token_end)
                    previous = by_span.get(key)
                    if previous is None or candidate.score > previous.score:
                        by_span[key] = candidate

    candidates = list(by_span.values())
    candidates.sort(
        key=lambda candidate: (
            -candidate.score,
            candidate.token_end - candidate.token_start,
            candidate.token_start,
        )
    )
    return candidates[:8]


def _window_block_regions(block_spans: list[MarkdownBlockSpan]) -> list[dict[str, Any]]:
    return [block_to_region(block_span.block) for block_span in block_spans]


def _window_markdown_text(document_markdown: str, block_spans: list[MarkdownBlockSpan]) -> str:
    if not block_spans:
        return ""
    return document_markdown[block_spans[0].start : block_spans[-1].end]


def _window_region_bounds(block_spans: list[MarkdownBlockSpan]) -> tuple[int, int]:
    return block_spans[0].start, block_spans[-1].end


def _fragment_owner_region(
    fragment_start: int,
    fragment_end: int,
    block_spans: list[MarkdownBlockSpan],
) -> dict[str, Any]:
    best_region = block_to_region(block_spans[0].block)
    best_overlap = -1
    for block_span in block_spans:
        overlap = max(0, min(fragment_end, block_span.end) - max(fragment_start, block_span.start))
        if overlap > best_overlap:
            best_overlap = overlap
            best_region = block_to_region(block_span.block)
    return best_region


def _window_alignment_is_weak(fragments: list[DocumentFragmentSpan]) -> bool:
    if not fragments:
        return True

    strong_anchors = 0
    fuzzy_anchors = 0
    for fragment in fragments:
        for line_region in fragment.line_regions:
            if not isinstance(line_region, dict):
                continue
            match_mode = line_region.get("match_mode")
            inference_reason = line_region.get("inference_reason")
            if match_mode == "direct" or inference_reason in {"edge_match", "gapped_edge"}:
                strong_anchors += 1
            elif inference_reason == "fuzzy_anchor":
                fuzzy_anchors += 1
    return strong_anchors == 0


def _variant_span_candidates(
    *,
    line: CandidateLine,
    line_offset: int,
    variant_tokens: list[str],
    mode: str,
    block_tokens: list[NormalizedToken],
    block_values: list[str],
    start_token: int,
    end_token: int,
) -> list[LineSpanCandidate]:
    if not variant_tokens:
        return []

    token_count = len(variant_tokens)
    by_span: dict[tuple[int, int], LineSpanCandidate] = {}

    for token_start, token_end in _find_token_sequence_matches(
        block_values,
        variant_tokens,
        start_token=start_token,
        end_token=end_token,
    ):
        raw_span = _candidate_region_for_tokens(
            block_tokens,
            token_start=token_start,
            token_end=token_end,
        )
        if raw_span is None:
            continue

        coverage_ratio = token_count / max(1, len(normalize_geometry_match_text(str(line.line.get("text") or "")).split()))
        span_penalty = max(0.0, (token_end - token_start) - token_count)
        base_score = 100.0 if mode == "full" else 72.0
        candidate = LineSpanCandidate(
            line_offset=line_offset,
            token_start=token_start,
            token_end=token_end,
            raw_start=raw_span[0],
            raw_end=raw_span[1],
            score=round(
                base_score
                + 18.0 * coverage_ratio
                + 8.0 * line.spatial_score
                - 1.5 * span_penalty,
                4,
            ),
            mode=mode,
        )
        by_span[(candidate.token_start, candidate.token_end)] = candidate

    for candidate in _fuzzy_line_span_candidates(
        line=line,
        line_offset=line_offset,
        variant_tokens=variant_tokens,
        mode=mode,
        block_tokens=block_tokens,
        block_values=block_values,
        start_token=start_token,
        end_token=end_token,
    ):
        key = (candidate.token_start, candidate.token_end)
        previous = by_span.get(key)
        if previous is None or candidate.score > previous.score:
            by_span[key] = candidate

    candidates = list(by_span.values())
    candidates.sort(
        key=lambda candidate: (
            -candidate.score,
            candidate.token_end - candidate.token_start,
            candidate.token_start,
        )
    )
    return candidates[:8]


def _line_span_candidates_for_window(
    line: CandidateLine,
    *,
    line_offset: int,
    block_tokens: list[NormalizedToken],
    block_values: list[str],
    start_token: int,
    end_token: int,
    include_gapped_edge: bool = False,
) -> list[LineSpanCandidate]:
    if not block_tokens or start_token >= end_token:
        return []

    variants = _line_token_variants(str(line.line.get("text") or ""))
    if not variants:
        return []

    candidates: list[LineSpanCandidate] = []
    by_span: dict[tuple[int, int], LineSpanCandidate] = {}

    for mode, variant_tokens, token_count in variants:
        for candidate in _variant_span_candidates(
            line=line,
            line_offset=line_offset,
            variant_tokens=variant_tokens,
            mode=mode,
            block_tokens=block_tokens,
            block_values=block_values,
            start_token=start_token,
            end_token=end_token,
        ):
            key = (candidate.token_start, candidate.token_end)
            previous = by_span.get(key)
            if previous is None or candidate.score > previous.score:
                by_span[key] = candidate

    if include_gapped_edge:
        for candidate in _gapped_edge_line_span_candidates(
            line=line,
            line_offset=line_offset,
            block_tokens=block_tokens,
            block_values=block_values,
            start_token=start_token,
            end_token=end_token,
        ):
            key = (candidate.token_start, candidate.token_end)
            previous = by_span.get(key)
            if previous is None or candidate.score > previous.score:
                by_span[key] = candidate

    candidates.extend(by_span.values())
    candidates.sort(
        key=lambda candidate: (
            -candidate.score,
            candidate.token_end - candidate.token_start,
            candidate.token_start,
        )
    )
    return candidates[:8]


def _select_monotonic_line_candidates(
    candidates_by_line: list[list[LineSpanCandidate]],
) -> list[LineSpanCandidate | None]:
    @lru_cache(maxsize=None)
    def solve(line_index: int, next_token: int) -> tuple[LineSpanCandidate | None, ...]:
        if line_index >= len(candidates_by_line):
            return ()

        best = (None,) + solve(line_index + 1, next_token)
        best_key = (
            sum(1 for item in best if item is not None),
            round(sum(item.score for item in best if item is not None), 4),
        )

        for candidate in candidates_by_line[line_index]:
            if candidate.token_start < next_token:
                continue
            sequence = (candidate,) + solve(line_index + 1, candidate.token_end)
            key = (
                sum(1 for item in sequence if item is not None),
                round(sum(item.score for item in sequence if item is not None), 4),
            )
            if key > best_key:
                best = sequence
                best_key = key

        return best

    return list(solve(0, 0))


def _line_region_from_candidate(
    line: CandidateLine,
    *,
    mode: str,
) -> dict[str, Any]:
    if mode == "full":
        return line_to_region(line.line, match_mode="direct", geometry_relation=line.geometry_relation)
    if mode in {"prefix", "suffix"}:
        return line_to_region(
            line.line,
            match_mode="inferred",
            inference_reason="edge_match",
            geometry_relation=line.geometry_relation,
        )
    if mode.startswith("fuzzy_"):
        return line_to_region(
            line.line,
            match_mode="inferred",
            inference_reason="fuzzy_anchor",
            geometry_relation=line.geometry_relation,
        )
    if mode == "gapped_edge":
        return line_to_region(
            line.line,
            match_mode="inferred",
            inference_reason="gapped_edge",
            geometry_relation=line.geometry_relation,
        )
    return line_to_region(
        line.line,
        match_mode="inferred",
        inference_reason="anchor_interpolation",
        geometry_relation=line.geometry_relation,
    )


def _interpolated_fragment_spans(
    *,
    block_start: int,
    block_end: int,
    block_spans: list[MarkdownBlockSpan],
    lines: list[CandidateLine],
    unresolved_line_indices: list[int],
    selected: list[LineSpanCandidate | None],
    block_tokens: list[NormalizedToken],
) -> list[DocumentFragmentSpan]:
    if not unresolved_line_indices:
        return []

    fragments: list[DocumentFragmentSpan] = []
    left_boundary = 0
    right_boundary = len(block_tokens)

    if unresolved_line_indices[0] > 0:
        previous = selected[unresolved_line_indices[0] - 1]
        if previous is not None:
            left_boundary = previous.token_end
    if unresolved_line_indices[-1] + 1 < len(selected):
        following = selected[unresolved_line_indices[-1] + 1]
        if following is not None:
            right_boundary = following.token_start

    if left_boundary >= right_boundary and block_tokens:
        left_boundary = max(0, min(left_boundary, len(block_tokens) - 1))
        right_boundary = max(left_boundary + 1, min(len(block_tokens), right_boundary))

    available_tokens = max(0, right_boundary - left_boundary)
    weights = [
        max(1, len(normalize_geometry_match_text(str(lines[index].line.get("text") or "")).split()))
        for index in unresolved_line_indices
    ]
    total_weight = max(1, sum(weights))
    consumed_weight = 0

    for unresolved_index, weight in zip(unresolved_line_indices, weights, strict=True):
        if block_tokens and available_tokens > 0:
            token_start = left_boundary + round(available_tokens * consumed_weight / total_weight)
            consumed_weight += weight
            token_end = left_boundary + round(available_tokens * consumed_weight / total_weight)
            token_end = max(token_start + 1, token_end)
            token_end = min(right_boundary, token_end)
            token_start = min(token_start, token_end - 1)
            raw_span = _candidate_region_for_tokens(
                block_tokens,
                token_start=token_start,
                token_end=token_end,
            )
            if raw_span is None:
                raw_start = block_start
                raw_end = block_end
            else:
                raw_start = block_start + raw_span[0]
                raw_end = block_start + raw_span[1]
        else:
            raw_start = block_start
            raw_end = block_end

        fragments.append(
            DocumentFragmentSpan(
                start=raw_start,
                end=raw_end,
                block_region=_fragment_owner_region(raw_start, raw_end, block_spans),
                line_regions=(_line_region_from_candidate(lines[unresolved_index], mode="interpolated"),),
            )
        )

    return fragments


def _resolve_unanchored_segment(
    *,
    lines: list[CandidateLine],
    segment_indices: list[int],
    block_tokens: list[NormalizedToken],
    block_values: list[str],
    left_boundary: int,
    right_boundary: int,
) -> list[LineSpanCandidate | None]:
    if not segment_indices or left_boundary >= right_boundary:
        return [None] * len(segment_indices)

    candidates_by_line = [
        _line_span_candidates_for_window(
            lines[line_index],
            line_offset=line_index,
            block_tokens=block_tokens,
            block_values=block_values,
            start_token=left_boundary,
            end_token=right_boundary,
            include_gapped_edge=True,
        )
        for line_index in segment_indices
    ]
    return _select_monotonic_line_candidates(candidates_by_line)


def _align_block_line_fragments(
    *,
    document_markdown: str,
    block_spans: list[MarkdownBlockSpan],
    pdf_line_index: dict[str, Any] | None,
) -> list[DocumentFragmentSpan]:
    if not pdf_line_index:
        return []

    if not block_spans:
        return []

    window_start, window_end = _window_region_bounds(block_spans)
    block_text = _window_markdown_text(document_markdown, block_spans)
    block_regions = _window_block_regions(block_spans)
    candidate_groups = _candidate_line_groups(pdf_line_index, block_regions)
    lines = [line for group in candidate_groups for line in group]
    if not lines:
        return []

    block_tokens = _normalize_tokens_with_spans(block_text)
    block_values = _token_values(block_tokens)
    if not block_tokens:
        return []

    candidates_by_line = [
        _line_span_candidates_for_window(
            line,
            line_offset=line_index,
            block_tokens=block_tokens,
            block_values=block_values,
            start_token=0,
            end_token=len(block_tokens),
        )
        for line_index, line in enumerate(lines)
    ]
    selected = _select_monotonic_line_candidates(candidates_by_line)

    segment_start = 0
    while segment_start < len(selected):
        if selected[segment_start] is not None:
            segment_start += 1
            continue
        segment_end = segment_start
        while segment_end < len(selected) and selected[segment_end] is None:
            segment_end += 1

        left_boundary = 0
        right_boundary = len(block_tokens)
        if segment_start > 0 and selected[segment_start - 1] is not None:
            left_boundary = selected[segment_start - 1].token_end
        if segment_end < len(selected) and selected[segment_end] is not None:
            right_boundary = selected[segment_end].token_start

        resolved_segment = _resolve_unanchored_segment(
            lines=lines,
            segment_indices=list(range(segment_start, segment_end)),
            block_tokens=block_tokens,
            block_values=block_values,
            left_boundary=left_boundary,
            right_boundary=right_boundary,
        )
        for line_index, candidate in zip(range(segment_start, segment_end), resolved_segment, strict=True):
            if candidate is not None:
                selected[line_index] = candidate
        segment_start = segment_end

    fragments: list[DocumentFragmentSpan] = []
    unresolved: list[int] = []
    for line_index, (line, candidate) in enumerate(zip(lines, selected, strict=True)):
        if candidate is None:
            unresolved.append(line_index)
            continue
        if unresolved:
            fragments.extend(
                _interpolated_fragment_spans(
                    block_start=window_start,
                    block_end=window_end,
                    block_spans=block_spans,
                    lines=lines,
                    unresolved_line_indices=unresolved,
                    selected=selected,
                    block_tokens=block_tokens,
                )
            )
            unresolved = []

        fragments.append(
            DocumentFragmentSpan(
                start=window_start + candidate.raw_start,
                end=window_start + candidate.raw_end,
                block_region=_fragment_owner_region(
                    window_start + candidate.raw_start,
                    window_start + candidate.raw_end,
                    block_spans,
                ),
                line_regions=(_line_region_from_candidate(line, mode=candidate.mode),),
            )
        )

    if unresolved:
        fragments.extend(
            _interpolated_fragment_spans(
                block_start=window_start,
                block_end=window_end,
                block_spans=block_spans,
                lines=lines,
                unresolved_line_indices=unresolved,
                selected=selected,
                block_tokens=block_tokens,
            )
        )

    if fragments:
        fragments.sort(key=lambda fragment: (fragment.start, fragment.end))
        return fragments

    return []


def _window_alignment_score(fragments: list[DocumentFragmentSpan]) -> tuple[int, int, int]:
    anchors = 0
    lines = 0
    covered_chars = 0
    for fragment in fragments:
        covered_chars += max(0, fragment.end - fragment.start)
        for line_region in fragment.line_regions:
            if not isinstance(line_region, dict):
                continue
            lines += 1
            match_mode = line_region.get("match_mode")
            inference_reason = line_region.get("inference_reason")
            if match_mode == "direct" or inference_reason in {"edge_match", "fuzzy_anchor", "gapped_edge"}:
                anchors += 1
    return anchors, lines, covered_chars


def _build_document_fragment_spans(
    document_markdown: str,
    bbox_index: dict[str, Any] | None,
    pdf_line_index: dict[str, Any] | None,
) -> list[DocumentFragmentSpan]:
    if not document_markdown or not bbox_index:
        return []

    block_spans: list[MarkdownBlockSpan] = []
    cursor = 0

    for block in bbox_index.get("blocks", []):
        if not isinstance(block, dict):
            continue
        content = block.get("content")
        if not isinstance(content, str) or not content.strip():
            continue

        block_span = find_statement_span(document_markdown, content, start_at=cursor)
        if block_span is None:
            block_span = find_statement_span(document_markdown, content)
        if block_span is None:
            continue

        start, end = block_span
        cursor = max(cursor, end)
        block_spans.append(MarkdownBlockSpan(block=block, start=start, end=end))

    fragments: list[DocumentFragmentSpan] = []
    page_to_positions: dict[int, list[int]] = {}
    for position, block_span in enumerate(block_spans):
        page_to_positions.setdefault(int(block_span.block["page_index"]), []).append(position)

    consumed_positions: set[int] = set()
    for page_index in sorted(page_to_positions):
        positions = page_to_positions[page_index]
        position_to_local = {position: idx for idx, position in enumerate(positions)}
        local_index = 0
        while local_index < len(positions):
            position = positions[local_index]
            if position in consumed_positions:
                local_index += 1
                continue

            single_window = [block_spans[position]]
            best_window = single_window
            best_fragments = _align_block_line_fragments(
                document_markdown=document_markdown,
                block_spans=single_window,
                pdf_line_index=pdf_line_index,
            )
            best_score = _window_alignment_score(best_fragments)
            single_score = best_score

            if _window_alignment_is_weak(best_fragments):
                candidate_windows: list[list[MarkdownBlockSpan]] = []
                for size in (2, 3):
                    for start_local in range(max(0, local_index - size + 1), min(local_index + 1, len(positions) - size + 1)):
                        end_local = start_local + size
                        if not (start_local <= local_index < end_local):
                            continue
                        window_positions = positions[start_local:end_local]
                        if any(window_position in consumed_positions for window_position in window_positions):
                            continue
                        candidate_windows.append([block_spans[window_position] for window_position in window_positions])

                for candidate_window in candidate_windows:
                    candidate_fragments = _align_block_line_fragments(
                        document_markdown=document_markdown,
                        block_spans=candidate_window,
                        pdf_line_index=pdf_line_index,
                    )
                    candidate_score = _window_alignment_score(candidate_fragments)
                    if candidate_score > best_score:
                        best_window = candidate_window
                        best_fragments = candidate_fragments
                        best_score = candidate_score

            use_expanded_window = len(best_window) > 1 and best_score > single_score
            if best_fragments and (not _window_alignment_is_weak(best_fragments) or use_expanded_window):
                fragments.extend(best_fragments)
                for block_span in best_window:
                    consumed_positions.add(block_spans.index(block_span))
                local_index = max(local_index + 1, position_to_local[block_spans.index(best_window[-1])] + 1)
                continue

            block_span = block_spans[position]
            block_region = block_to_region(block_span.block)
            content = block_span.block.get("content", "")
            fragments.append(
                DocumentFragmentSpan(
                    start=block_span.start,
                    end=block_span.end,
                    block_region=block_region,
                    line_regions=tuple(
                        match_text_to_line_regions(
                            str(content),
                            pdf_line_index,
                            bbox_regions=[block_region],
                            topk=1,
                        )
                    ),
                )
            )
            consumed_positions.add(position)
            local_index += 1

    return fragments


def _bbox_to_tuple(
    bbox: Any,
    *,
    page_width: float | None = None,
    page_height: float | None = None,
) -> tuple[float, float, float, float] | None:
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return None
    try:
        x0, y0, x1, y1 = (float(value) for value in bbox)
    except (TypeError, ValueError):
        return None

    if (
        page_width
        and page_height
        and page_width > 1.0
        and page_height > 1.0
        and max(abs(x0), abs(y0), abs(x1), abs(y1)) <= 1.5
    ):
        x0 *= page_width
        x1 *= page_width
        y0 *= page_height
        y1 *= page_height

    left, right = sorted((x0, x1))
    top, bottom = sorted((y0, y1))
    return left, top, right, bottom


def _expand_rect(
    rect: tuple[float, float, float, float],
    *,
    page_width: float,
    page_height: float,
    margin_ratio: float = LINE_REGION_MARGIN_RATIO,
) -> tuple[float, float, float, float]:
    margin_x = max(1.0, page_width * margin_ratio)
    margin_y = max(1.0, page_height * margin_ratio)
    return (
        max(0.0, rect[0] - margin_x),
        max(0.0, rect[1] - margin_y),
        min(page_width, rect[2] + margin_x),
        min(page_height, rect[3] + margin_y),
    )


def _containment_tolerance(*, page_width: float, page_height: float) -> tuple[float, float]:
    tol_x = max(LINE_REGION_CONTAINMENT_TOLERANCE_MIN, page_width * LINE_REGION_CONTAINMENT_TOLERANCE_RATIO)
    tol_y = max(LINE_REGION_CONTAINMENT_TOLERANCE_MIN, page_height * LINE_REGION_CONTAINMENT_TOLERANCE_RATIO)
    return tol_x, tol_y


def _rect_contains(
    container: tuple[float, float, float, float],
    rect: tuple[float, float, float, float],
    *,
    tolerance_x: float,
    tolerance_y: float,
) -> bool:
    return (
        rect[0] >= container[0] - tolerance_x
        and rect[2] <= container[2] + tolerance_x
        and rect[1] >= container[1] - tolerance_y
        and rect[3] <= container[3] + tolerance_y
    )


def _rect_intersection_area(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> float:
    ix0 = max(a[0], b[0])
    iy0 = max(a[1], b[1])
    ix1 = min(a[2], b[2])
    iy1 = min(a[3], b[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    return (ix1 - ix0) * (iy1 - iy0)


def _center_inside(
    rect: tuple[float, float, float, float],
    container: tuple[float, float, float, float],
) -> bool:
    cx = (rect[0] + rect[2]) / 2.0
    cy = (rect[1] + rect[3]) / 2.0
    return container[0] <= cx <= container[2] and container[1] <= cy <= container[3]


def _line_spatial_score(
    line_bbox: tuple[float, float, float, float],
    region_bbox: tuple[float, float, float, float],
) -> float:
    line_area = max((line_bbox[2] - line_bbox[0]) * (line_bbox[3] - line_bbox[1]), 1e-6)
    overlap = _rect_intersection_area(line_bbox, region_bbox)
    overlap_ratio = overlap / line_area
    center_bonus = 1.0 if _center_inside(line_bbox, region_bbox) else 0.0
    return max(overlap_ratio, center_bonus)


def _page_meta_by_index(pdf_line_index: dict[str, Any] | None) -> dict[int, dict[str, float]]:
    if not pdf_line_index:
        return {}
    return {
        int(page["page_index"]): {
            "width": float(page["width"]),
            "height": float(page["height"]),
        }
        for page in pdf_line_index.get("pages", [])
        if isinstance(page, dict)
        and isinstance(page.get("page_index"), int)
        and page.get("width") is not None
        and page.get("height") is not None
    }


def _best_geometry_relation(
    line_bbox: tuple[float, float, float, float],
    region_boxes: list[tuple[float, float, float, float]],
    expanded_region_boxes: list[tuple[float, float, float, float]],
    *,
    page_width: float,
    page_height: float,
) -> tuple[str | None, float]:
    best_spatial = 0.0
    for expanded_region_bbox in expanded_region_boxes:
        best_spatial = max(best_spatial, _line_spatial_score(line_bbox, expanded_region_bbox))

    if best_spatial < LINE_REGION_MIN_OVERLAP:
        return None, 0.0

    tol_x, tol_y = _containment_tolerance(page_width=page_width, page_height=page_height)
    if any(
        _rect_contains(region_bbox, line_bbox, tolerance_x=tol_x, tolerance_y=tol_y)
        for region_bbox in region_boxes
    ):
        return "contained", best_spatial

    return "overlap", best_spatial


def _split_sentence_like_units(line: str) -> list[str]:
    stripped = line.strip()
    if not stripped:
        return []
    if any(token in stripped for token in ("$$", "\\[", "\\]", "\\", "$")):
        return [stripped]
    parts = [part.strip() for part in SENTENCE_SPLIT_RE.split(stripped) if part.strip()]
    return parts or [stripped]


def _split_query_units(text: str) -> list[QueryUnit]:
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

        if DISPLAY_MATH_START_RE.search(stripped):
            block_lines = [stripped]
            idx += 1
            while idx < len(lines):
                block_line = lines[idx].strip()
                if block_line:
                    block_lines.append(block_line)
                if DISPLAY_MATH_END_RE.search(lines[idx].strip()):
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
                    merged_units.append(QueryUnit(text=combined_text, norm=combined_norm))
            else:
                merged_units.append(QueryUnit(text=pending_short, norm=pending_norm))

    return merged_units


def _line_span_match(
    query_norm: str,
    lines: list[CandidateLine],
) -> tuple[dict[str, float], float] | None:
    candidate_text = "\n".join(str(item.line.get("text") or "") for item in lines)
    candidate_norm = normalize_geometry_match_text(candidate_text)
    if not candidate_norm:
        return None

    scores = score_statements(query_norm, candidate_norm)
    if not (
        scores.token_set_ratio >= LINE_HIGHLIGHT_TOKEN_SET_MIN
        or scores.partial_ratio >= LINE_HIGHLIGHT_PARTIAL_MIN
        or scores.composite >= LINE_HIGHLIGHT_COMPOSITE_MIN
    ):
        return None

    match_score = scores.as_dict(precision=4)
    spatial_score = sum(item.spatial_score for item in lines) / len(lines)
    return match_score, spatial_score


def _line_anchor_candidates_for_unit(
    query_unit: QueryUnit,
    group: list[CandidateLine],
) -> list[AnchorCandidate]:
    query_token_count = max(1, len(query_unit.norm.split()))
    max_line_span = min(LINE_ANCHOR_MAX_SPAN, max(1, query_token_count // 6 + 2), len(group))
    candidates: list[AnchorCandidate] = []

    for start in range(len(group)):
        for span_len in range(1, min(max_line_span, len(group) - start) + 1):
            lines = group[start : start + span_len]
            line_match = _line_span_match(query_unit.norm, lines)
            if line_match is None:
                continue

            match_score, spatial_score = line_match
            contained_line_count = sum(1 for item in lines if item.geometry_relation == "contained")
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


def _candidate_line_groups(
    pdf_line_index: dict[str, Any] | None,
    bbox_regions: list[dict[str, Any]],
) -> list[list[CandidateLine]]:
    if not pdf_line_index or not bbox_regions:
        return []


    lines: list[dict[str, Any]] = pdf_line_index.get("lines", [])
    page_to_lines: dict[int, list[int]] = pdf_line_index.get("page_to_lines", {})
    page_meta = _page_meta_by_index(pdf_line_index)

    region_boxes_by_page: dict[int, list[tuple[float, float, float, float]]] = {}
    expanded_region_boxes_by_page: dict[int, list[tuple[float, float, float, float]]] = {}
    for region in bbox_regions:
        page_index = region.get("page_index")
        if not isinstance(page_index, int):
            continue
        page = page_meta.get(page_index)
        if page is None:
            continue
        raw_bbox = _bbox_to_tuple(
            region.get("bbox_2d"),
            page_width=page["width"],
            page_height=page["height"],
        )
        if raw_bbox is None:
            continue
        region_boxes_by_page.setdefault(page_index, []).append(raw_bbox)
        expanded_region_boxes_by_page.setdefault(page_index, []).append(
            _expand_rect(raw_bbox, page_width=page["width"], page_height=page["height"])
        )

    if not region_boxes_by_page:
        return []

    accepted_groups: list[list[CandidateLine]] = []

    for page_index in sorted(region_boxes_by_page):
        page_line_ids = page_to_lines.get(page_index, [])
        current_group: list[CandidateLine] = []
        previous_line_id: int | None = None
        page = page_meta.get(page_index)
        if page is None:
            continue

        for line_id in page_line_ids:
            line = lines[line_id]
            line_bbox = _bbox_to_tuple(line.get("bbox_2d"))
            if line_bbox is None:
                if current_group:
                    accepted_groups.append(current_group)
                    current_group = []
                previous_line_id = None
                continue

            geometry_relation, best_spatial = _best_geometry_relation(
                line_bbox,
                region_boxes_by_page[page_index],
                expanded_region_boxes_by_page[page_index],
                page_width=page["width"],
                page_height=page["height"],
            )
            if geometry_relation is None:
                if current_group:
                    accepted_groups.append(current_group)
                    current_group = []
                previous_line_id = None
                continue

            if previous_line_id is not None and line_id != previous_line_id + 1 and current_group:
                accepted_groups.append(current_group)
                current_group = []
            current_group.append(
                CandidateLine(
                    line=line,
                    group_index=len(accepted_groups),
                    line_index_in_group=len(current_group),
                    spatial_score=best_spatial,
                    geometry_relation=geometry_relation,
                )
            )
            previous_line_id = line_id

        if current_group:
            accepted_groups.append(current_group)

    return accepted_groups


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


def _select_anchor_sequence(group: list[CandidateLine], query_units: list[QueryUnit]) -> list[AnchorCandidate]:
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

    @lru_cache(maxsize=None)
    def solve(unit_index: int, next_start: int) -> tuple[AnchorCandidate, ...]:
        if unit_index >= len(candidates_by_unit):
            return ()

        best_sequence = solve(unit_index + 1, next_start)
        best_key = _sequence_sort_key(
            anchor_count=len(best_sequence),
            total_score=sum(anchor.anchor_score for anchor in best_sequence),
            contained_anchor_count=sum(1 for anchor in best_sequence if anchor.contained_line_count > 0),
            covered_span=(best_sequence[-1].end_index - best_sequence[0].start_index + 1) if best_sequence else 0,
        )

        for candidate in candidates_by_unit[unit_index]:
            if candidate.start_index < next_start:
                continue
            suffix = solve(unit_index + 1, candidate.end_index + 1)
            sequence = (candidate,) + suffix
            key = _sequence_sort_key(
                anchor_count=len(sequence),
                total_score=sum(anchor.anchor_score for anchor in sequence),
                contained_anchor_count=sum(1 for anchor in sequence if anchor.contained_line_count > 0),
                covered_span=sequence[-1].end_index - sequence[0].start_index + 1,
            )
            if key > best_key:
                best_sequence = sequence
                best_key = key

        return best_sequence

    return list(solve(0, 0))


def _regions_for_anchor_sequence(
    group: list[CandidateLine],
    anchors: list[AnchorCandidate],
) -> tuple[list[dict[str, Any]], float] | None:
    if not anchors:
        return None

    direct_indices: set[int] = set()
    for anchor in anchors:
        direct_indices.update(range(anchor.start_index, anchor.end_index + 1))

    if len(anchors) >= 2:
        start_index = min(anchor.start_index for anchor in anchors)
        end_index = max(anchor.end_index for anchor in anchors)
        regions = [
            line_to_region(
                item.line,
                match_mode="direct" if index in direct_indices else "inferred",
                inference_reason=None if index in direct_indices else "anchor_closure",
                geometry_relation=item.geometry_relation,
            )
            for index, item in enumerate(group[start_index : end_index + 1], start=start_index)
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
    pdf_line_index: dict[str, Any] | None,
    *,
    bbox_regions: list[dict[str, Any]],
    topk: int,
) -> list[dict[str, Any]]:
    if not pdf_line_index or not bbox_regions:
        return []

    query_norm = normalize_geometry_match_text(text)
    if not query_norm:
        return []

    candidate_groups = _candidate_line_groups(pdf_line_index, bbox_regions)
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
                final_score = 0.7 * match_score["composite"] + 30.0 * spatial_score - 1.5 * (len(lines) - 1)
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
    return merge_regions(candidate["regions"] for candidate in selected)


def match_text_to_line_regions(
    text: str,
    pdf_line_index: dict[str, Any] | None,
    *,
    bbox_regions: list[dict[str, Any]],
    topk: int,
) -> list[dict[str, Any]]:
    if not pdf_line_index or not bbox_regions:
        return []

    query_units = _split_query_units(text)
    if not query_units:
        return []

    candidate_groups = _candidate_line_groups(pdf_line_index, bbox_regions)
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
                "contained_anchor_count": sum(1 for anchor in anchors if anchor.contained_line_count > 0),
                "sequence_score": sequence_score,
                "covered_span": (
                    max(anchor.end_index for anchor in anchors) - min(anchor.start_index for anchor in anchors) + 1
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
            return merge_regions(candidate["regions"] for candidate in selected)

    return _match_text_to_line_regions_direct(
        text,
        pdf_line_index,
        bbox_regions=bbox_regions,
        topk=topk,
    )


def match_text_to_regions(
    text: str,
    bbox_index: dict[str, Any] | None,
    *,
    max_block_span: int,
    topk: int,
) -> list[dict[str, Any]]:
    if not bbox_index:
        return []

    query_norm = normalize_statement_text(text)
    if not query_norm:
        return []

    blocks: list[dict[str, Any]] = bbox_index["blocks"]
    page_to_blocks: dict[int, list[int]] = bbox_index["page_to_blocks"]
    candidates: list[dict[str, Any]] = []

    for page_index, block_indices in page_to_blocks.items():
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

                scores = score_statements(query_norm, candidate_norm)
                if not (
                    scores.token_set_ratio >= HIGHLIGHT_TOKEN_SET_MIN
                    or scores.partial_ratio >= HIGHLIGHT_PARTIAL_MIN
                    or scores.composite >= HIGHLIGHT_COMPOSITE_MIN
                ):
                    continue

                candidates.append(
                    {
                        "page_index": page_index,
                        "match_score": scores.as_dict(precision=4),
                        "regions": [block_to_region(blocks[idx]) for idx in span],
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


class LayoutRegionResolver:
    def __init__(
        self,
        *,
        document_markdown: str,
        bbox_index: dict[str, Any] | None,
        pdf_line_index: dict[str, Any] | None = None,
    ) -> None:
        self.document_markdown = document_markdown
        self.bbox_index = bbox_index
        self.pdf_line_index = pdf_line_index
        self.document_fragment_spans = _build_document_fragment_spans(
            document_markdown,
            bbox_index,
            pdf_line_index,
        )

    def regions_for_text(
        self,
        text: str,
        *,
        max_block_span: int,
        topk: int,
    ) -> list[dict[str, Any]]:
        return match_text_to_regions(
            text,
            self.bbox_index,
            max_block_span=max_block_span,
            topk=topk,
        )

    def regions_for_span(
        self,
        start: int | None,
        end: int | None,
        *,
        fallback_text: str = "",
        max_block_span: int,
        topk: int,
    ) -> list[dict[str, Any]]:
        if (
            isinstance(start, int)
            and isinstance(end, int)
            and 0 <= start < end <= len(self.document_markdown)
        ):
            overlapping = [
                item.block_region
                for item in self.document_fragment_spans
                if item.start < end and item.end > start
            ]
            if overlapping:
                return merge_regions([overlapping])

            if not fallback_text:
                fallback_text = self.document_markdown[start:end]

        if not fallback_text:
            return []

        return self.regions_for_text(
            fallback_text,
            max_block_span=max_block_span,
            topk=topk,
        )

    def line_regions_for_span(
        self,
        start: int | None,
        end: int | None,
        *,
        fallback_text: str = "",
        bbox_regions: list[dict[str, Any]] | None = None,
        topk: int = 1,
    ) -> list[dict[str, Any]]:
        if (
            isinstance(start, int)
            and isinstance(end, int)
            and 0 <= start < end <= len(self.document_markdown)
        ):
            overlapping_line_regions = merge_regions(
                fragment.line_regions
                for fragment in self.document_fragment_spans
                if fragment.start < end and fragment.end > start and fragment.line_regions
            )
            if overlapping_line_regions:
                return overlapping_line_regions

        if bbox_regions is None:
            bbox_regions = self.regions_for_span(
                start,
                end,
                fallback_text=fallback_text,
                max_block_span=1,
                topk=1,
            )

        if not bbox_regions:
            return []

        if not fallback_text and isinstance(start, int) and isinstance(end, int):
            if 0 <= start < end <= len(self.document_markdown):
                fallback_text = self.document_markdown[start:end]

        if not fallback_text:
            return []

        return match_text_to_line_regions(
            fallback_text,
            self.pdf_line_index,
            bbox_regions=bbox_regions,
            topk=topk,
        )
