from __future__ import annotations

from time import perf_counter

from doc_processing.layout.alignment.line_candidate_selection import (
    select_monotonic_line_candidates,
)
from doc_processing.layout.layout_region_types import (
    LineCandidateMode,
    LineSpanCandidate,
)


def _candidate(
    token_start: int,
    token_end: int,
    score: float,
    *,
    line_offset: int = 0,
    mode: LineCandidateMode = "full",
) -> LineSpanCandidate:
    return LineSpanCandidate(
        line_offset=line_offset,
        token_start=token_start,
        token_end=token_end,
        raw_start=token_start * 10,
        raw_end=token_end * 10,
        score=score,
        mode=mode,
    )


def test_rejects_candidates_before_the_current_token_cursor() -> None:
    first = _candidate(2, 4, 1.0)
    overlapping = _candidate(3, 5, 100.0, line_offset=1)
    after_first = _candidate(4, 6, 2.0, line_offset=1)

    selected = select_monotonic_line_candidates([[first], [overlapping, after_first]])

    assert selected == [first, after_first]


def test_skipping_a_line_preserves_the_cursor_for_later_lines() -> None:
    early_line_late_span = _candidate(5, 6, 1.0)
    later_line_early_span = _candidate(1, 2, 2.0, line_offset=1)

    selected = select_monotonic_line_candidates(
        [[early_line_late_span], [later_line_early_span]]
    )

    assert selected == [None, later_line_early_span]


def test_mapped_line_count_outranks_total_score() -> None:
    high_scoring_hull = _candidate(0, 3, 100.0)
    first = _candidate(0, 1, 1.0)
    second = _candidate(1, 2, 1.0, line_offset=1)

    selected = select_monotonic_line_candidates([[high_scoring_hull, first], [second]])

    assert selected == [first, second]


def test_total_score_breaks_ties_after_mapped_line_count() -> None:
    lower = _candidate(0, 1, 1.0)
    higher = _candidate(1, 2, 2.0)

    selected = select_monotonic_line_candidates([[lower, higher]])

    assert selected == [higher]


def test_exact_equality_and_repeated_endpoints_keep_the_first_candidate() -> None:
    first = _candidate(0, 2, 1.0, mode="full")
    repeated_endpoint = _candidate(1, 2, 1.0, mode="prefix")

    selected = select_monotonic_line_candidates([[first, repeated_endpoint]])

    assert selected[0] is first


def test_empty_inputs_preserve_one_slot_per_line() -> None:
    assert select_monotonic_line_candidates([]) == []
    assert select_monotonic_line_candidates([[], []]) == [None, None]


def test_dense_monotonic_selection_finishes_within_bounded_runtime() -> None:
    """A dense 180-line selector input must remain practical for request-time use."""

    candidates_by_line = [
        [
            _candidate(
                line_index + shift,
                line_index + shift + 1,
                4.0 - shift,
                line_offset=line_index,
            )
            for shift in range(4)
        ]
        for line_index in range(180)
    ]

    started = perf_counter()
    selected = select_monotonic_line_candidates(candidates_by_line)
    elapsed = perf_counter() - started

    chosen = [candidate for candidate in selected if candidate is not None]
    assert len(chosen) == 180
    assert all(
        previous.token_end <= current.token_start
        for previous, current in zip(chosen, chosen[1:], strict=False)
    )
    assert elapsed < 1.0
