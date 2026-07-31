from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache

from ..layout_region_types import LineSpanCandidate


def select_monotonic_line_candidates(
    candidates_by_line: Sequence[Sequence[LineSpanCandidate]],
) -> list[LineSpanCandidate | None]:
    """Choose the highest-scoring line mapping without reversing OCR order."""

    @lru_cache(maxsize=None)
    def solve(
        line_index: int,
        next_token: int,
    ) -> tuple[LineSpanCandidate | None, ...]:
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


__all__ = ["select_monotonic_line_candidates"]
