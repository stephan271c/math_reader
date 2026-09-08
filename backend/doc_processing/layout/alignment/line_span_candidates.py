from __future__ import annotations

import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

from ..layout_region_config import BLOCK_ALIGN_FUZZY_THRESHOLDS
from ..layout_region_helpers import (
    line_span_candidate_sort_key,
    sorted_top_line_span_candidates,
)
from ..layout_region_types import (
    CandidateLine,
    LineSpanCandidate,
)
from .line_match_modes import (
    LineFuzzyCandidateMode,
)
from doc_processing.matching.scoring import DEFAULT_COMPOSITE_WEIGHTS, similarity_ratios
from .line_candidate_selection import select_monotonic_line_candidates
from doc_processing.matching.tokens import (
    TokenWindow,
    TokenVariantMode,
    prefix_suffix_token_variants,
)

# ---------------------------------------------------------------------------
# Candidate generation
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


def _upsert_bounded_line_span_candidate(
    by_span: dict[tuple[int, int], LineSpanCandidate],
    candidate: LineSpanCandidate,
) -> None:
    """Keep best-per-span semantics while retaining only the canonical top eight."""
    span = (candidate.token_start, candidate.token_end)
    previous = by_span.get(span)
    if previous is not None:
        if candidate.score > previous.score:
            by_span[span] = candidate
        return
    if len(by_span) < 8:
        by_span[span] = candidate
        return

    worst_span, worst = max(
        by_span.items(),
        key=lambda item: line_span_candidate_sort_key(item[1]),
    )
    if line_span_candidate_sort_key(candidate) < line_span_candidate_sort_key(worst):
        del by_span[worst_span]
        by_span[span] = candidate


def _window_length_bounds(expected_len: int, available_len: int) -> range:
    expected_len = max(1, expected_len)
    slack = max(_FUZZY_WINDOW_MIN_SLACK, expected_len // 2)
    lower = max(1, expected_len - slack)
    upper = min(available_len, expected_len + slack)
    return range(lower, upper + 1)


class _FuzzyWindowEvidence:
    """Bounded reuse of window text and decision scores during one search.

    Alignment needs no recall/precision diagnostics. Retaining these mostly
    one-use pairs in the shared statement scorer outlives their useful scope.
    """

    def __init__(self, token_window: TokenWindow) -> None:
        self.token_window = token_window
        self.windows: dict[tuple[int, int], str] = {}
        self.scores: dict[tuple[str, str], tuple[float, float] | None] = {}

    def accepted(self, query: str, start: int, end: int) -> tuple[float, float] | None:
        span = (start, end)
        candidate = self.windows.get(span)
        if candidate is None:
            values = self.token_window.values_for(start, end)
            if values is None:
                return None
            candidate = " ".join(values)
            if len(self.windows) >= 4096:
                self.windows.clear()
            self.windows[span] = candidate
        key = (query, candidate)
        if key in self.scores:
            return self.scores[key]
        token_set, token_ratio, partial = similarity_ratios(query, candidate, True)
        composite = round(
            DEFAULT_COMPOSITE_WEIGHTS.composite(token_set, token_ratio, partial), 4
        )
        token_set = round(token_set, 4)
        partial = round(partial, 4)
        thresholds = BLOCK_ALIGN_FUZZY_THRESHOLDS
        result = (
            (token_set, composite)
            if token_set >= thresholds.token_set_ratio
            or partial >= thresholds.partial_ratio
            or composite >= thresholds.composite
            else None
        )
        if len(self.scores) >= 8192:
            self.scores.clear()
        self.scores[key] = result
        return result


def _fuzzy_line_span_candidates(
    *,
    line: CandidateLine,
    line_offset: int,
    variant_tokens: list[str],
    mode: TokenVariantMode,
    token_window: TokenWindow,
    evidence: _FuzzyWindowEvidence,
) -> Iterator[LineSpanCandidate]:
    available_len = token_window.token_count
    if not variant_tokens or available_len <= 0:
        return

    query_norm = " ".join(variant_tokens)
    for span_len in _window_length_bounds(len(variant_tokens), available_len):
        max_start = token_window.end_token - span_len
        for token_start in range(token_window.start_token, max_start + 1):
            token_end = token_start + span_len
            accepted = evidence.accepted(query_norm, token_start, token_end)
            if accepted is None:
                continue
            token_set_ratio, composite = accepted
            raw_span = token_window.raw_span_for_absolute_strict(token_start, token_end)
            if raw_span is None:
                continue
            span_penalty = abs(span_len - len(variant_tokens))
            score = round(
                _FUZZY_BASE_SCORE_BY_VARIANT[mode]
                + _FUZZY_COMPOSITE_WEIGHT * composite
                + _FUZZY_TOKEN_SET_WEIGHT * token_set_ratio
                + _FUZZY_SPATIAL_WEIGHT * line.spatial_score
                - _FUZZY_SPAN_PENALTY_WEIGHT * span_penalty,
                4,
            )
            yield LineSpanCandidate(
                line_offset=line_offset,
                token_start=token_start,
                token_end=token_end,
                raw_start=raw_span[0],
                raw_end=raw_span[1],
                score=score,
                mode=_FUZZY_CANDIDATE_MODE_BY_VARIANT[mode],
            )


def gapped_edge_line_span_candidates(
    *,
    line: CandidateLine,
    line_offset: int,
    token_window: TokenWindow,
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

    evidence = _FuzzyWindowEvidence(token_window)
    prefix_candidates_by_count = {
        prefix_count: _variant_span_candidates(
            line=line,
            line_offset=line_offset,
            evidence=evidence,
            variant_tokens=full_tokens[:prefix_count],
            mode="prefix",
            token_window=token_window,
        )
        for prefix_count in edge_counts
    }
    suffix_candidates_by_count = {
        suffix_count: _variant_span_candidates(
            line=line,
            line_offset=line_offset,
            evidence=evidence,
            variant_tokens=full_tokens[-suffix_count:],
            mode="suffix",
            token_window=token_window,
        )
        for suffix_count in edge_counts
    }

    by_span: dict[tuple[int, int], LineSpanCandidate] = {}
    for prefix_count in edge_counts:
        prefix_candidates = prefix_candidates_by_count[prefix_count]
        if not prefix_candidates:
            continue
        for suffix_count in edge_counts:
            if prefix_count + suffix_count >= len(full_tokens):
                continue
            suffix_candidates = suffix_candidates_by_count[suffix_count]
            if not suffix_candidates:
                continue

            for prefix in prefix_candidates[:_GAPPED_EDGE_TOP_ANCHOR_LIMIT]:
                for suffix in suffix_candidates[:_GAPPED_EDGE_TOP_ANCHOR_LIMIT]:
                    if suffix.token_start < prefix.token_end:
                        continue
                    if (
                        suffix.token_end > token_window.end_token
                        or prefix.token_start < token_window.start_token
                    ):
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
                    _upsert_bounded_line_span_candidate(by_span, candidate)

    return sorted_top_line_span_candidates(by_span.values())


def _compact_line_value(line: CandidateLine) -> str | None:
    if not line.line_tokens:
        return None
    line_text = line.line.text
    line_has_rendered_spaces = bool(re.search(r"\s", line_text.strip()))
    has_long_compact_token = any(
        len(token) >= _COMPACT_LONG_TOKEN_MIN_CHARS for token in line.line_tokens
    )
    if line_has_rendered_spaces and not has_long_compact_token:
        return None

    compact_line = "".join(token.replace("-", "") for token in line.line_tokens)
    if len(compact_line) < _COMPACT_LINE_MIN_CHARS:
        return None
    return compact_line


@dataclass(frozen=True, slots=True)
class _CompactWindowEvidence:
    compact_block: str
    compact_char_to_token: tuple[int, ...]
    compact_token_starts: tuple[int, ...]


def _build_compact_window_evidence(
    token_window: TokenWindow,
) -> _CompactWindowEvidence | None:
    if not token_window.has_tokens:
        return None

    compact_block_parts: list[str] = []
    compact_char_to_token: list[int] = []
    compact_token_starts: list[int] = []
    for token_index, value in token_window.iter_indexed_values():
        compact_value = value.replace("-", "")
        compact_token_starts.append(len(compact_char_to_token))
        if not compact_value:
            continue
        compact_block_parts.append(compact_value)
        compact_char_to_token.extend([token_index] * len(compact_value))

    compact_block = "".join(compact_block_parts)
    if not compact_block or not compact_char_to_token:
        return None
    return _CompactWindowEvidence(
        compact_block=compact_block,
        compact_char_to_token=tuple(compact_char_to_token),
        compact_token_starts=tuple(compact_token_starts),
    )


def _compact_line_span_candidates(
    *,
    line: CandidateLine,
    line_offset: int,
    token_window: TokenWindow,
    compact_line: str,
    evidence: _CompactWindowEvidence,
) -> Iterator[LineSpanCandidate]:
    compact_block = evidence.compact_block
    compact_char_to_token = evidence.compact_char_to_token

    cursor = 0
    while True:
        compact_start = compact_block.find(compact_line, cursor)
        if compact_start < 0:
            break
        compact_end = compact_start + len(compact_line)
        token_start = compact_char_to_token[compact_start]
        token_end = compact_char_to_token[compact_end - 1] + 1
        token_start_in_window = token_start - token_window.start_token
        if compact_start > evidence.compact_token_starts[token_start_in_window]:
            token_start += 1
        if token_start >= token_end:
            cursor = compact_start + 1
            continue
        raw_span = token_window.raw_span_for_absolute_strict(token_start, token_end)
        if raw_span is not None:
            coverage_ratio = len(compact_line) / max(1, len(compact_block))
            yield LineSpanCandidate(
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
        cursor = compact_start + 1


def compact_line_span_candidates(
    *,
    line: CandidateLine,
    line_offset: int,
    token_window: TokenWindow,
) -> list[LineSpanCandidate]:
    """Match rendered PDF lines that lost all inter-word spacing."""
    compact_line = _compact_line_value(line)
    if compact_line is None:
        return []
    evidence = _build_compact_window_evidence(token_window)
    if evidence is None:
        return []
    return list(
        _compact_line_span_candidates(
            line=line,
            line_offset=line_offset,
            token_window=token_window,
            compact_line=compact_line,
            evidence=evidence,
        )
    )


def _exact_variant_span_candidates(
    *,
    line: CandidateLine,
    line_offset: int,
    variant_tokens: list[str],
    mode: TokenVariantMode,
    token_window: TokenWindow,
) -> list[LineSpanCandidate]:
    """Generate bounded exact occurrences without scoring fuzzy windows."""
    if not variant_tokens:
        return []

    token_count = len(variant_tokens)
    by_span: dict[tuple[int, int], LineSpanCandidate] = {}

    for token_start, token_end in token_window.find_sequence_matches(variant_tokens):
        raw_span = token_window.raw_span_for_absolute_strict(token_start, token_end)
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
        _upsert_bounded_line_span_candidate(by_span, candidate)

    return sorted_top_line_span_candidates(by_span.values())


def _maximum_fuzzy_score(line: CandidateLine, mode: TokenVariantMode) -> float:
    return round(
        _FUZZY_BASE_SCORE_BY_VARIANT[mode]
        + 100 * (_FUZZY_COMPOSITE_WEIGHT + _FUZZY_TOKEN_SET_WEIGHT)
        + _FUZZY_SPATIAL_WEIGHT * line.spatial_score,
        4,
    )


def _variant_span_candidates(
    *,
    line: CandidateLine,
    line_offset: int,
    variant_tokens: list[str],
    mode: TokenVariantMode,
    token_window: TokenWindow,
    evidence: _FuzzyWindowEvidence | None = None,
) -> list[LineSpanCandidate]:
    by_span = {
        (candidate.token_start, candidate.token_end): candidate
        for candidate in _exact_variant_span_candidates(
            line=line,
            line_offset=line_offset,
            variant_tokens=variant_tokens,
            mode=mode,
            token_window=token_window,
        )
    }
    if len(by_span) == 8 and min(
        item.score for item in by_span.values()
    ) > _maximum_fuzzy_score(line, mode):
        return sorted_top_line_span_candidates(by_span.values())
    for candidate in _fuzzy_line_span_candidates(
        line=line,
        line_offset=line_offset,
        variant_tokens=variant_tokens,
        mode=mode,
        token_window=token_window,
        evidence=evidence or _FuzzyWindowEvidence(token_window),
    ):
        _upsert_bounded_line_span_candidate(by_span, candidate)

    return sorted_top_line_span_candidates(by_span.values())


def line_span_candidates_for_lines(
    lines: Sequence[CandidateLine],
    *,
    line_offsets: Sequence[int],
    token_window: TokenWindow,
    include_gapped_edge: bool = False,
) -> list[list[LineSpanCandidate]]:
    """Generate line candidates while sharing evidence local to one token window."""
    if len(lines) != len(line_offsets):
        raise ValueError("lines and line_offsets must have equal lengths")

    compact_lines = [_compact_line_value(line) for line in lines]
    compact_window_evidence = (
        _build_compact_window_evidence(token_window)
        if any(value is not None for value in compact_lines)
        else None
    )
    evidence = _FuzzyWindowEvidence(token_window)
    candidates_by_line: list[list[LineSpanCandidate]] = []
    for line, line_offset, compact_line in zip(
        lines, line_offsets, compact_lines, strict=True
    ):
        by_span: dict[tuple[int, int], LineSpanCandidate] = {}
        for mode, variant_tokens, token_count in prefix_suffix_token_variants(
            line.line_tokens
        ):
            # A full population whose scores strictly exceed every candidate
            # this variant can produce cannot change best-per-span or top-eight.
            maximum_exact_score = round(
                _EXACT_BASE_SCORE_BY_VARIANT[mode]
                + _EXACT_COVERAGE_WEIGHT * (token_count / max(1, len(line.line_tokens)))
                + _EXACT_SPATIAL_WEIGHT * line.spatial_score,
                4,
            )
            if len(by_span) == 8 and min(item.score for item in by_span.values()) > max(
                maximum_exact_score, _maximum_fuzzy_score(line, mode)
            ):
                continue
            for candidate in _variant_span_candidates(
                line=line,
                line_offset=line_offset,
                variant_tokens=variant_tokens,
                evidence=evidence,
                mode=mode,
                token_window=token_window,
            ):
                _upsert_bounded_line_span_candidate(by_span, candidate)

        if compact_line is not None and compact_window_evidence is not None:
            for candidate in _compact_line_span_candidates(
                line=line,
                line_offset=line_offset,
                token_window=token_window,
                compact_line=compact_line,
                evidence=compact_window_evidence,
            ):
                _upsert_bounded_line_span_candidate(by_span, candidate)

        if include_gapped_edge:
            for candidate in gapped_edge_line_span_candidates(
                line=line,
                line_offset=line_offset,
                token_window=token_window,
            ):
                _upsert_bounded_line_span_candidate(by_span, candidate)
        candidates_by_line.append(sorted_top_line_span_candidates(by_span.values()))

    return candidates_by_line


def try_exact_line_mapping(
    lines: Sequence[CandidateLine], *, token_window: TokenWindow
) -> list[LineSpanCandidate] | None:
    """Settle a full global mapping only when no fuzzy candidate can improve it.

    Every row must attain its independent exact/compact maximum in order, and
    that maximum must strictly exceed the fuzzy upper bound. Thus neither
    mapped count, total score, nor deterministic tie order can improve by
    adding fuzzy candidates. All exact occurrences retain the usual top-eight
    cap; conflicting or weaker mappings fall back to the exhaustive search.
    """
    compact_lines = [_compact_line_value(line) for line in lines]
    compact_evidence = (
        _build_compact_window_evidence(token_window)
        if any(value is not None for value in compact_lines)
        else None
    )
    rows: list[list[LineSpanCandidate]] = []
    for offset, (line, compact_line) in enumerate(
        zip(lines, compact_lines, strict=True)
    ):
        by_span: dict[tuple[int, int], LineSpanCandidate] = {}
        for mode, tokens, _ in prefix_suffix_token_variants(line.line_tokens):
            for candidate in _exact_variant_span_candidates(
                line=line,
                line_offset=offset,
                variant_tokens=tokens,
                mode=mode,
                token_window=token_window,
            ):
                _upsert_bounded_line_span_candidate(by_span, candidate)
        if compact_line is not None and compact_evidence is not None:
            for candidate in _compact_line_span_candidates(
                line=line,
                line_offset=offset,
                token_window=token_window,
                compact_line=compact_line,
                evidence=compact_evidence,
            ):
                _upsert_bounded_line_span_candidate(by_span, candidate)
        row = sorted_top_line_span_candidates(by_span.values())
        fuzzy_upper_bound = _maximum_fuzzy_score(line, "full")
        if not row or row[0].score <= fuzzy_upper_bound:
            return None
        rows.append(row)
    selected = select_monotonic_line_candidates(rows)
    result: list[LineSpanCandidate] = []
    for row, candidate in zip(rows, selected, strict=True):
        if candidate is None or candidate.score != row[0].score:
            return None
        result.append(candidate)
    return result


def line_span_candidates_for_window(
    line: CandidateLine,
    *,
    line_offset: int,
    token_window: TokenWindow,
    include_gapped_edge: bool = False,
) -> list[LineSpanCandidate]:
    """Generate scored line-to-Markdown candidates for a bounded token window."""
    return line_span_candidates_for_lines(
        [line],
        line_offsets=[line_offset],
        token_window=token_window,
        include_gapped_edge=include_gapped_edge,
    )[0]


__all__ = [
    "compact_line_span_candidates",
    "gapped_edge_line_span_candidates",
    "line_span_candidates_for_lines",
    "line_span_candidates_for_window",
    "try_exact_line_mapping",
]
