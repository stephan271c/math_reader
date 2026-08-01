from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache

from ..layout_region_types import LineSpanCandidate


@dataclass(frozen=True, slots=True)
class _SelectionState:
    mapped_count: int
    total_score: float
    candidate: LineSpanCandidate | None
    next_token: int


def select_monotonic_line_candidates(
    candidates_by_line: Sequence[Sequence[LineSpanCandidate]],
) -> list[LineSpanCandidate | None]:
    """Choose the highest-scoring line mapping without reversing OCR order."""

    def sort_key(state: _SelectionState) -> tuple[int, float]:
        return state.mapped_count, round(state.total_score, 4)

    @lru_cache(maxsize=None)
    def solve(line_index: int, next_token: int) -> _SelectionState:
        if line_index >= len(candidates_by_line):
            return _SelectionState(0, 0.0, None, next_token)

        skip_suffix = solve(line_index + 1, next_token)
        best = _SelectionState(
            skip_suffix.mapped_count,
            skip_suffix.total_score,
            None,
            next_token,
        )
        best_key = sort_key(best)

        for candidate in candidates_by_line[line_index]:
            if candidate.token_start < next_token:
                continue
            suffix = solve(line_index + 1, candidate.token_end)
            alternative = _SelectionState(
                suffix.mapped_count + 1,
                candidate.score + suffix.total_score,
                candidate,
                candidate.token_end,
            )
            key = sort_key(alternative)
            if key > best_key:
                best = alternative
                best_key = key

        return best

    selected: list[LineSpanCandidate | None] = []
    next_token = 0
    for line_index in range(len(candidates_by_line)):
        state = solve(line_index, next_token)
        selected.append(state.candidate)
        next_token = state.next_token

    return selected


__all__ = ["select_monotonic_line_candidates"]
