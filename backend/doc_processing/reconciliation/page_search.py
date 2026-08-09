"""Shared SyncTeX page-window policy for statement and proof searches."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import Literal

from doc_processing.layout.artifacts.bbox_index import OcrPageMarkdownSpan
from doc_processing.text_spans import TextSpan

from .contracts import ReconciliationPolicy
from .location import OcrLocationDecision, OcrLocationIndex, locate_ocr_content
from .source_order import PairedLlmLocationHint, SourceOrderSearchBound


def _page_window_offsets(
    compiled_page_indices: tuple[int, ...],
    page_markdown_spans: Sequence[OcrPageMarkdownSpan],
    *,
    radius: int,
    search_bound: SourceOrderSearchBound,
) -> tuple[tuple[tuple[int, int], ...], bool]:
    offsets: list[tuple[int, int]] = []
    conflict = False
    for compiled_page_index in compiled_page_indices:
        selected = tuple(
            span
            for span in page_markdown_spans
            if abs(span.page_index - compiled_page_index) <= radius
        )
        if not selected:
            continue
        start = max(
            search_bound.lower_markdown_bound,
            min(span.start for span in selected),
        )
        end = min(
            search_bound.upper_markdown_bound,
            max(span.end for span in selected),
        )
        if search_bound.global_candidate_lower_bound is not None:
            start = max(start, search_bound.global_candidate_lower_bound)
        if search_bound.global_candidate_upper_bound is not None:
            end = min(end, search_bound.global_candidate_upper_bound)
        if start < end:
            offsets.append((start, end))
        else:
            conflict = True

    merged: list[tuple[int, int]] = []
    for start, end in sorted(set(offsets)):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return tuple(merged), conflict


def locate_with_page_hints(
    markdown_text: str,
    source_text: str,
    *,
    kind: Literal["statement", "proof"],
    compiled_page_indices: tuple[int, ...],
    page_markdown_spans: Sequence[OcrPageMarkdownSpan],
    search_bound: SourceOrderSearchBound,
    policy: ReconciliationPolicy,
    location_index: OcrLocationIndex,
    location_hint: PairedLlmLocationHint | None = None,
    accept_decision: Callable[[OcrLocationDecision], bool] | None = None,
    excluded_spans: Sequence[TextSpan] = (),
    outcome_counts: Counter[str] | None = None,
) -> OcrLocationDecision:
    """Locate content using bounded page hints before monotonic fallback."""

    if (
        location_hint is not None
        and location_hint.subject_id != search_bound.subject_id
    ):
        raise ValueError("paired LLM hint and search bound name different subjects")

    has_page_hints = bool(compiled_page_indices and page_markdown_spans)
    saw_bound_conflict = False
    previous_offsets: tuple[tuple[int, int], ...] | None = None
    if has_page_hints:
        if outcome_counts is not None:
            outcome_counts["hinted_searches"] += 1
        for radius in (1, 2):
            offsets, conflicted = _page_window_offsets(
                compiled_page_indices,
                page_markdown_spans,
                radius=radius,
                search_bound=search_bound,
            )
            saw_bound_conflict |= conflicted
            searchable_offsets = _subtract_excluded_spans(offsets, excluded_spans)
            if not searchable_offsets or searchable_offsets == previous_offsets:
                continue
            previous_offsets = searchable_offsets
            decision = locate_ocr_content(
                markdown_text,
                source_text,
                kind=kind,
                canonical_type=None,
                display_number=None,
                policy=policy,
                location_index=location_index,
                location_hint=location_hint,
                allowed_intervals=searchable_offsets,
            )
            if decision.accepted is not None and (
                accept_decision is None or accept_decision(decision)
            ):
                if outcome_counts is not None:
                    outcome_counts[
                        "page_window_matches"
                        if radius == 1
                        else "widened_window_matches"
                    ] += 1
                    if saw_bound_conflict:
                        outcome_counts["bound_conflicts"] += 1
                return decision

    if excluded_spans:
        fallback_offsets = _subtract_excluded_spans(
            (
                (
                    max(
                        search_bound.lower_markdown_bound,
                        0
                        if search_bound.global_candidate_lower_bound is None
                        else search_bound.global_candidate_lower_bound,
                    ),
                    min(
                        search_bound.upper_markdown_bound,
                        len(markdown_text)
                        if search_bound.global_candidate_upper_bound is None
                        else search_bound.global_candidate_upper_bound,
                    ),
                ),
            ),
            excluded_spans,
        )
        fallback = locate_ocr_content(
            markdown_text,
            source_text,
            kind=kind,
            canonical_type=None,
            display_number=None,
            policy=policy,
            location_index=location_index,
            location_hint=location_hint,
            allowed_intervals=fallback_offsets,
        )
    else:
        fallback = locate_ocr_content(
            markdown_text,
            source_text,
            kind=kind,
            canonical_type=None,
            display_number=None,
            policy=policy,
            location_index=location_index,
            search_bound=search_bound,
            location_hint=location_hint,
        )
    if outcome_counts is not None and has_page_hints:
        outcome_counts["monotonic_fallbacks"] += 1
        if saw_bound_conflict:
            outcome_counts["bound_conflicts"] += 1
    if (
        fallback.accepted is not None
        and accept_decision is not None
        and not accept_decision(fallback)
    ):
        return replace(
            fallback,
            accepted=None,
            reason="candidate_excluded",
            evidence_grade="none",
        )
    return fallback


def _subtract_excluded_spans(
    offsets: Sequence[tuple[int, int]],
    excluded_spans: Sequence[TextSpan],
) -> tuple[tuple[int, int], ...]:
    searchable: list[tuple[int, int]] = []
    for start, end in offsets:
        segments = [(start, end)]
        for excluded in sorted(excluded_spans, key=lambda span: (span.start, span.end)):
            next_segments: list[tuple[int, int]] = []
            for segment_start, segment_end in segments:
                if excluded.end <= segment_start or excluded.start >= segment_end:
                    next_segments.append((segment_start, segment_end))
                    continue
                if segment_start < excluded.start:
                    next_segments.append((segment_start, excluded.start))
                if excluded.end < segment_end:
                    next_segments.append((excluded.end, segment_end))
            segments = next_segments
        searchable.extend(
            (segment_start, segment_end)
            for segment_start, segment_end in segments
            if segment_start < segment_end
        )
    return tuple(searchable)


__all__ = ["locate_with_page_hints"]
