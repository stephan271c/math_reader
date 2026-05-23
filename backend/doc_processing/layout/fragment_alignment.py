from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache
import re
from typing import Any

from .candidate_lines import candidate_line_groups
from .layout_region_config import BLOCK_ALIGN_FUZZY_THRESHOLDS
from .layout_region_helpers import (
    accepted_score_match,
    sorted_top_line_span_candidates,
    upsert_best_line_span_candidate,
)
from .layout_region_types import (
    CandidateLine,
    DocumentFragmentSpan,
    LineSpanCandidate,
    MarkdownBlockSpan,
    block_to_region,
    line_to_region,
)
from .pdf_line_index import normalize_geometry_match_text
from doc_processing.extraction.statement_offsets import find_statement_span_near
from doc_processing.matching.tokens import (
    NormalizedToken,
    find_token_sequence_matches,
    normalize_tokens_with_spans,
    prefix_suffix_token_variants,
    raw_span_for_token_range,
    token_values,
)


def _window_length_bounds(expected_len: int, available_len: int) -> range:
    expected_len = max(1, expected_len)
    slack = max(2, expected_len // 2)
    lower = max(1, expected_len - slack)
    upper = min(available_len, expected_len + slack)
    return range(lower, upper + 1)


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
    full_tokens = list(line.line_tokens)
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
                    upsert_best_line_span_candidate(by_span, candidate)

    return sorted_top_line_span_candidates(by_span.values())


def _compact_line_span_candidates(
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
    has_long_compact_token = any(len(token) >= 16 for token in line.line_tokens)
    if line_has_rendered_spaces and not has_long_compact_token:
        return []

    compact_line = "".join(token.replace("-", "") for token in line.line_tokens)
    if len(compact_line) < 16:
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
                        104.0 + 18.0 * coverage_ratio + 8.0 * line.spatial_score, 4
                    ),
                    mode="compact_full",
                )
            )
        cursor = compact_start + 1

    return candidates


def _window_block_regions(block_spans: list[MarkdownBlockSpan]) -> list[dict[str, Any]]:
    return [block_to_region(block_span.block) for block_span in block_spans]


def _window_markdown_text(
    document_markdown: str, block_spans: list[MarkdownBlockSpan]
) -> str:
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
        overlap = max(
            0, min(fragment_end, block_span.end) - max(fragment_start, block_span.start)
        )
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
            if match_mode == "direct" or inference_reason in {
                "edge_match",
                "gapped_edge",
            }:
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

    for candidate in _compact_line_span_candidates(
        line=line,
        line_offset=line_offset,
        block_tokens=block_tokens,
        block_values=block_values,
        start_token=start_token,
        end_token=end_token,
    ):
        upsert_best_line_span_candidate(by_span, candidate)

    if include_gapped_edge:
        for candidate in _gapped_edge_line_span_candidates(
            line=line,
            line_offset=line_offset,
            block_tokens=block_tokens,
            block_values=block_values,
            start_token=start_token,
            end_token=end_token,
        ):
            upsert_best_line_span_candidate(by_span, candidate)

    return sorted_top_line_span_candidates(by_span.values())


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
    if mode in {"full", "compact_full"}:
        return line_to_region(
            line.line, match_mode="direct", geometry_relation=line.geometry_relation
        )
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
        max(1, len(lines[index].line_tokens)) for index in unresolved_line_indices
    ]
    total_weight = max(1, sum(weights))
    consumed_weight = 0

    for unresolved_index, weight in zip(unresolved_line_indices, weights, strict=True):
        if block_tokens and available_tokens > 0:
            token_start = left_boundary + round(
                available_tokens * consumed_weight / total_weight
            )
            consumed_weight += weight
            token_end = left_boundary + round(
                available_tokens * consumed_weight / total_weight
            )
            token_end = max(token_start + 1, token_end)
            token_end = min(right_boundary, token_end)
            token_start = min(token_start, token_end - 1)
            raw_span = raw_span_for_token_range(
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
                line_regions=(
                    _line_region_from_candidate(
                        lines[unresolved_index], mode="interpolated"
                    ),
                ),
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
    candidate_groups = candidate_line_groups(pdf_line_index, block_regions)
    lines = [line for group in candidate_groups for line in group]
    if not lines:
        return []

    block_tokens = normalize_tokens_with_spans(
        block_text, normalize_geometry_match_text
    )
    block_values = token_values(block_tokens)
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
        for line_index, candidate in zip(
            range(segment_start, segment_end), resolved_segment, strict=True
        ):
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


def _window_alignment_score(
    fragments: list[DocumentFragmentSpan],
) -> tuple[int, int, int]:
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
            if match_mode == "direct" or inference_reason in {
                "edge_match",
                "fuzzy_anchor",
                "gapped_edge",
            }:
                anchors += 1
    return anchors, lines, covered_chars


def _build_document_fragment_spans(
    document_markdown: str,
    bbox_index: dict[str, Any] | None,
    pdf_line_index: dict[str, Any] | None,
    *,
    line_region_matcher: Callable[[str, list[dict[str, Any]]], list[dict[str, Any]]]
    | None = None,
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

        block_span = find_statement_span_near(
            document_markdown,
            content,
            start_at=cursor,
        )
        if block_span is None:
            continue

        start, end = block_span
        cursor = max(cursor, end)
        block_spans.append(MarkdownBlockSpan(block=block, start=start, end=end))

    fragments: list[DocumentFragmentSpan] = []
    page_to_positions: dict[int, list[int]] = {}
    for position, block_span in enumerate(block_spans):
        page_to_positions.setdefault(int(block_span.block["page_index"]), []).append(
            position
        )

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
                    for start_local in range(
                        max(0, local_index - size + 1),
                        min(local_index + 1, len(positions) - size + 1),
                    ):
                        end_local = start_local + size
                        if not (start_local <= local_index < end_local):
                            continue
                        window_positions = positions[start_local:end_local]
                        if any(
                            window_position in consumed_positions
                            for window_position in window_positions
                        ):
                            continue
                        candidate_windows.append(
                            [
                                block_spans[window_position]
                                for window_position in window_positions
                            ]
                        )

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
            if best_fragments and (
                not _window_alignment_is_weak(best_fragments) or use_expanded_window
            ):
                fragments.extend(best_fragments)
                for block_span in best_window:
                    consumed_positions.add(block_spans.index(block_span))
                local_index = max(
                    local_index + 1,
                    position_to_local[block_spans.index(best_window[-1])] + 1,
                )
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
                        line_region_matcher(str(content), [block_region])
                        if line_region_matcher is not None
                        else ()
                    ),
                )
            )
            consumed_positions.add(position)
            local_index += 1

    return fragments


def _block_spans_for_page(
    *,
    document_markdown: str,
    bbox_index: dict[str, Any],
    page_index: int,
    start_cursor: int,
) -> tuple[list[MarkdownBlockSpan], int]:
    block_spans: list[MarkdownBlockSpan] = []
    cursor = start_cursor

    page_block_indices = bbox_index.get("page_to_blocks", {}).get(page_index, [])
    for local_block_index in page_block_indices:
        try:
            block = bbox_index["blocks"][local_block_index]
        except (IndexError, KeyError, TypeError):
            continue
        if not isinstance(block, dict):
            continue
        content = block.get("content")
        if not isinstance(content, str) or not content.strip():
            continue

        block_span = find_statement_span_near(
            document_markdown,
            content,
            start_at=cursor,
        )
        if block_span is None:
            continue

        start, end = block_span
        cursor = max(cursor, end)
        block_spans.append(MarkdownBlockSpan(block=block, start=start, end=end))

    return block_spans, cursor


def _build_page_fragment_spans_from_block_spans(
    *,
    document_markdown: str,
    block_spans: list[MarkdownBlockSpan],
    pdf_line_index: dict[str, Any] | None,
    line_region_matcher: Callable[[str, list[dict[str, Any]]], list[dict[str, Any]]]
    | None = None,
) -> list[DocumentFragmentSpan]:
    fragments: list[DocumentFragmentSpan] = []
    consumed_positions: set[int] = set()
    local_index = 0
    position_to_local = {position: position for position in range(len(block_spans))}

    while local_index < len(block_spans):
        position = local_index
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
                for start_local in range(
                    max(0, local_index - size + 1),
                    min(local_index + 1, len(block_spans) - size + 1),
                ):
                    end_local = start_local + size
                    if not (start_local <= local_index < end_local):
                        continue
                    window_positions = list(range(start_local, end_local))
                    if any(
                        window_position in consumed_positions
                        for window_position in window_positions
                    ):
                        continue
                    candidate_windows.append(
                        [
                            block_spans[window_position]
                            for window_position in window_positions
                        ]
                    )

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
        if best_fragments and (
            not _window_alignment_is_weak(best_fragments) or use_expanded_window
        ):
            fragments.extend(best_fragments)
            for block_span in best_window:
                consumed_positions.add(block_spans.index(block_span))
            local_index = max(
                local_index + 1,
                position_to_local[block_spans.index(best_window[-1])] + 1,
            )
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
                    line_region_matcher(str(content), [block_region])
                    if line_region_matcher is not None
                    else ()
                ),
            )
        )
        consumed_positions.add(position)
        local_index += 1

    return fragments


def build_document_fragment_spans_for_page(
    *,
    document_markdown: str,
    bbox_index: dict[str, Any] | None,
    pdf_line_index: dict[str, Any] | None,
    page_index: int,
    start_cursor: int,
    line_region_matcher: Callable[[str, list[dict[str, Any]]], list[dict[str, Any]]]
    | None = None,
) -> tuple[list[DocumentFragmentSpan], int]:
    if not document_markdown or not bbox_index:
        return [], start_cursor

    block_spans, next_cursor = _block_spans_for_page(
        document_markdown=document_markdown,
        bbox_index=bbox_index,
        page_index=page_index,
        start_cursor=start_cursor,
    )
    if not block_spans:
        return [], next_cursor

    return (
        _build_page_fragment_spans_from_block_spans(
            document_markdown=document_markdown,
            block_spans=block_spans,
            pdf_line_index=pdf_line_index,
            line_region_matcher=line_region_matcher,
        ),
        next_cursor,
    )


build_document_fragment_spans = _build_document_fragment_spans
build_page_fragment_spans = build_document_fragment_spans_for_page
compact_line_span_candidates = _compact_line_span_candidates
gapped_edge_line_span_candidates = _gapped_edge_line_span_candidates
line_region_from_candidate = _line_region_from_candidate
line_span_candidates_for_window = _line_span_candidates_for_window
select_monotonic_line_candidates = _select_monotonic_line_candidates
