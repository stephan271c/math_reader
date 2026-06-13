from __future__ import annotations

import re

from .layout_region_config import BLOCK_ALIGN_FUZZY_THRESHOLDS
from .layout_region_helpers import (
    accepted_score_match,
    sorted_top_line_span_candidates,
    upsert_best_line_span_candidate,
)
from .layout_region_types import CandidateLine, LineSpanCandidate
from .line_match_modes import (
    LineFuzzyCandidateMode,
)
from doc_processing.matching.tokens import (
    NormalizedToken,
    TokenVariantMode,
    find_token_sequence_matches,
    prefix_suffix_token_variants,
    raw_span_for_token_range,
)

# ---------------------------------------------------------------------------
# Candidate policy
# ---------------------------------------------------------------------------
#
# Ordinary block-window alignment emits exact, fuzzy, and compact candidates.
# Gapped-edge candidates are deliberately opt-in for the later bounded
# fragment-splitting pass, where geometry and earlier anchors have narrowed the
# search window enough to tolerate a noisy middle.

_FUZZY_WINDOW_MIN_SLACK = 2

_EXACT_BASE_SCORE_BY_VARIANT: dict[TokenVariantMode, float] = {
    "full": 100.0,
    "prefix": 72.0,
    "suffix": 72.0,
}
_EXACT_COVERAGE_WEIGHT = 18.0
_EXACT_SPATIAL_WEIGHT = 8.0
_EXACT_SPAN_PENALTY_WEIGHT = 1.5

_FUZZY_BASE_SCORE_BY_VARIANT: dict[TokenVariantMode, float] = {
    "full": 82.0,
    "prefix": 66.0,
    "suffix": 66.0,
}
_FUZZY_COMPOSITE_WEIGHT = 0.18
_FUZZY_TOKEN_SET_WEIGHT = 0.10
_FUZZY_SPATIAL_WEIGHT = 6.0
_FUZZY_SPAN_PENALTY_WEIGHT = 1.0

_COMPACT_LONG_TOKEN_MIN_CHARS = 16
_COMPACT_LINE_MIN_CHARS = 16
_COMPACT_BASE_SCORE = 104.0
_COMPACT_COVERAGE_WEIGHT = 18.0
_COMPACT_SPATIAL_WEIGHT = 8.0

_GAPPED_EDGE_COUNTS = (6, 4, 3, 2)
_GAPPED_EDGE_TOP_ANCHOR_LIMIT = 6
_GAPPED_EDGE_PREFIX_WEIGHT = 0.45
_GAPPED_EDGE_SUFFIX_WEIGHT = 0.45
_GAPPED_EDGE_COVERAGE_WEIGHT = 18.0
_GAPPED_EDGE_GAP_PENALTY_WEIGHT = 1.25

_FUZZY_CANDIDATE_MODE_BY_VARIANT: dict[TokenVariantMode, LineFuzzyCandidateMode] = {
    "full": "fuzzy_full",
    "prefix": "fuzzy_prefix",
    "suffix": "fuzzy_suffix",
}


def _window_length_bounds(expected_len: int, available_len: int) -> range:
    expected_len = max(1, expected_len)
    slack = max(_FUZZY_WINDOW_MIN_SLACK, expected_len // 2)
    lower = max(1, expected_len - slack)
    upper = min(available_len, expected_len + slack)
    return range(lower, upper + 1)


def _fuzzy_line_span_candidates(
    *,
    line: CandidateLine,
    line_offset: int,
    variant_tokens: list[str],
    mode: TokenVariantMode,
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
            accepted = accepted_score_match(
                query_norm,
                candidate_norm,
                thresholds=BLOCK_ALIGN_FUZZY_THRESHOLDS,
            )
            if accepted is None:
                continue
            scores, composite = accepted
            raw_span = raw_span_for_token_range(
                block_tokens,
                token_start=token_start,
                token_end=token_end,
            )
            if raw_span is None:
                continue
            span_penalty = abs(span_len - len(variant_tokens))
            score = round(
                _FUZZY_BASE_SCORE_BY_VARIANT[mode]
                + _FUZZY_COMPOSITE_WEIGHT * composite
                + _FUZZY_TOKEN_SET_WEIGHT * scores["token_set_ratio"]
                + _FUZZY_SPATIAL_WEIGHT * line.spatial_score
                - _FUZZY_SPAN_PENALTY_WEIGHT * span_penalty,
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
                    mode=_FUZZY_CANDIDATE_MODE_BY_VARIANT[mode],
                )
            )
    return candidates


def gapped_edge_line_span_candidates(
    *,
    line: CandidateLine,
    line_offset: int,
    block_tokens: list[NormalizedToken],
    block_values: list[str],
    start_token: int,
    end_token: int,
) -> list[LineSpanCandidate]:
    """Match a line by reliable prefix and suffix anchors around a noisy middle."""
    full_tokens = list(line.line_tokens)
    if len(full_tokens) < 5:
        return []

    edge_counts = [
        count for count in _GAPPED_EDGE_COUNTS if len(full_tokens) >= count * 2 + 1
    ]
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

            for prefix in prefix_candidates[:_GAPPED_EDGE_TOP_ANCHOR_LIMIT]:
                for suffix in suffix_candidates[:_GAPPED_EDGE_TOP_ANCHOR_LIMIT]:
                    if suffix.token_start < prefix.token_end:
                        continue
                    if suffix.token_end > end_token or prefix.token_start < start_token:
                        continue

                    expected_middle = len(full_tokens) - prefix_count - suffix_count
                    actual_middle = max(0, suffix.token_start - prefix.token_end)
                    coverage = (prefix_count + suffix_count) / len(full_tokens)
                    gap_penalty = abs(actual_middle - expected_middle)
                    score = round(
                        _GAPPED_EDGE_PREFIX_WEIGHT * prefix.score
                        + _GAPPED_EDGE_SUFFIX_WEIGHT * suffix.score
                        + _GAPPED_EDGE_COVERAGE_WEIGHT * coverage
                        - _GAPPED_EDGE_GAP_PENALTY_WEIGHT * gap_penalty,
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
                    upsert_best_line_span_candidate(by_span, candidate)

    return sorted_top_line_span_candidates(by_span.values())


def compact_line_span_candidates(
    *,
    line: CandidateLine,
    line_offset: int,
    block_tokens: list[NormalizedToken],
    block_values: list[str],
    start_token: int,
    end_token: int,
) -> list[LineSpanCandidate]:
    """Match rendered PDF lines that lost all inter-word spacing."""
    if not line.line_tokens or not block_tokens or start_token >= end_token:
        return []

    line_text = str(line.line.get("text") or "")
    line_has_rendered_spaces = bool(re.search(r"\s", line_text.strip()))
    has_long_compact_token = any(
        len(token) >= _COMPACT_LONG_TOKEN_MIN_CHARS for token in line.line_tokens
    )
    if line_has_rendered_spaces and not has_long_compact_token:
        return []

    compact_line = "".join(token.replace("-", "") for token in line.line_tokens)
    if len(compact_line) < _COMPACT_LINE_MIN_CHARS:
        return []

    compact_block_parts: list[str] = []
    compact_char_to_token: list[int] = []
    compact_token_starts: dict[int, int] = {}
    for token_index, value in enumerate(block_values):
        if token_index < start_token or token_index >= end_token:
            continue
        compact_value = value.replace("-", "")
        if not compact_value:
            continue
        compact_token_starts[token_index] = len(compact_char_to_token)
        compact_block_parts.append(compact_value)
        compact_char_to_token.extend([token_index] * len(compact_value))

    compact_block = "".join(compact_block_parts)
    if not compact_block or not compact_char_to_token:
        return []

    candidates: list[LineSpanCandidate] = []
    cursor = 0
    while True:
        compact_start = compact_block.find(compact_line, cursor)
        if compact_start < 0:
            break
        compact_end = compact_start + len(compact_line)
        token_start = compact_char_to_token[compact_start]
        token_end = compact_char_to_token[compact_end - 1] + 1
        if compact_start > compact_token_starts.get(token_start, compact_start):
            token_start += 1
        if token_start >= token_end:
            cursor = compact_start + 1
            continue
        raw_span = raw_span_for_token_range(
            block_tokens,
            token_start=token_start,
            token_end=token_end,
        )
        if raw_span is not None:
            coverage_ratio = len(compact_line) / max(1, len(compact_block))
            candidates.append(
                LineSpanCandidate(
                    line_offset=line_offset,
                    token_start=token_start,
                    token_end=token_end,
                    raw_start=raw_span[0],
                    raw_end=raw_span[1],
                    score=round(
                        _COMPACT_BASE_SCORE
                        + _COMPACT_COVERAGE_WEIGHT * coverage_ratio
                        + _COMPACT_SPATIAL_WEIGHT * line.spatial_score,
                        4,
                    ),
                    mode="compact_full",
                )
            )
        cursor = compact_start + 1

    return candidates


def _variant_span_candidates(
    *,
    line: CandidateLine,
    line_offset: int,
    variant_tokens: list[str],
    mode: TokenVariantMode,
    block_tokens: list[NormalizedToken],
    block_values: list[str],
    start_token: int,
    end_token: int,
) -> list[LineSpanCandidate]:
    """Generate exact and fuzzy candidates for one full/prefix/suffix variant."""
    if not variant_tokens:
        return []

    token_count = len(variant_tokens)
    by_span: dict[tuple[int, int], LineSpanCandidate] = {}

    for token_start, token_end in find_token_sequence_matches(
        block_values,
        variant_tokens,
        start_token=start_token,
        end_token=end_token,
    ):
        raw_span = raw_span_for_token_range(
            block_tokens,
            token_start=token_start,
            token_end=token_end,
        )
        if raw_span is None:
            continue

        coverage_ratio = token_count / max(1, len(line.line_tokens))
        span_penalty = max(0.0, (token_end - token_start) - token_count)
        candidate = LineSpanCandidate(
            line_offset=line_offset,
            token_start=token_start,
            token_end=token_end,
            raw_start=raw_span[0],
            raw_end=raw_span[1],
            score=round(
                _EXACT_BASE_SCORE_BY_VARIANT[mode]
                + _EXACT_COVERAGE_WEIGHT * coverage_ratio
                + _EXACT_SPATIAL_WEIGHT * line.spatial_score
                - _EXACT_SPAN_PENALTY_WEIGHT * span_penalty,
                4,
            ),
            mode=mode,
        )
        upsert_best_line_span_candidate(by_span, candidate)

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
        upsert_best_line_span_candidate(by_span, candidate)

    return sorted_top_line_span_candidates(by_span.values())


def line_span_candidates_for_window(
    line: CandidateLine,
    *,
    line_offset: int,
    block_tokens: list[NormalizedToken],
    block_values: list[str],
    start_token: int,
    end_token: int,
    include_gapped_edge: bool = False,
) -> list[LineSpanCandidate]:
    """Generate line-to-markdown token candidates for a bounded OCR window.

    Ordinary block-window alignment tries exact, fuzzy, and compact candidates.
    Later fragment-splitting passes may opt into gapped-edge candidates because
    geometry and earlier anchors have already narrowed the search window.
    """
    if not block_tokens or start_token >= end_token:
        return []

    variants = prefix_suffix_token_variants(line.line_tokens)
    if not variants:
        return []

    by_span: dict[tuple[int, int], LineSpanCandidate] = {}

    for mode, variant_tokens, _token_count in variants:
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
            upsert_best_line_span_candidate(by_span, candidate)

    for candidate in compact_line_span_candidates(
        line=line,
        line_offset=line_offset,
        block_tokens=block_tokens,
        block_values=block_values,
        start_token=start_token,
        end_token=end_token,
    ):
        upsert_best_line_span_candidate(by_span, candidate)

    if include_gapped_edge:
        for candidate in gapped_edge_line_span_candidates(
            line=line,
            line_offset=line_offset,
            block_tokens=block_tokens,
            block_values=block_values,
            start_token=start_token,
            end_token=end_token,
        ):
            upsert_best_line_span_candidate(by_span, candidate)

    return sorted_top_line_span_candidates(by_span.values())
