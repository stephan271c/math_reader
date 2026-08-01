from __future__ import annotations

import ast
from dataclasses import fields
import inspect
import textwrap
from typing import get_type_hints

from doc_processing.layout.alignment.line_candidate_selection import (
    _SelectionState,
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


def test_cached_line_states_do_not_retain_or_rescan_suffix_paths() -> None:
    tree = ast.parse(
        textwrap.dedent(inspect.getsource(select_monotonic_line_candidates))
    )
    solve = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "solve"
    )

    # Exact cached fields reject complete suffixes even when their construction uses
    # list(), tuple(), or a helper instead of a tuple literal inside solve.
    assert tuple(field.name for field in fields(_SelectionState)) == (
        "mapped_count",
        "total_score",
        "candidate",
        "next_token",
    )
    assert get_type_hints(_SelectionState) == {
        "mapped_count": int,
        "total_score": float,
        "candidate": LineSpanCandidate | None,
        "next_token": int,
    }
    assert ast.unparse(solve.returns) == "_SelectionState"
