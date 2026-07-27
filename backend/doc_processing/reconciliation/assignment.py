"""Deterministic scored assignment policies for reconciliation candidates."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True, slots=True)
class ScoredAssignmentCandidate:
    source_index: int
    target_index: int
    score: float


type ScoredAssignmentStatus = Literal["matched", "tied", "nonreciprocal"]


@dataclass(frozen=True, slots=True)
class ScoredAssignment:
    """The observable reciprocal-best outcome for one source with candidates."""

    source_index: int
    status: ScoredAssignmentStatus
    candidate: ScoredAssignmentCandidate | None
    best_score: float
    runner_up_score: float | None


def _unique_best(
    candidates: list[ScoredAssignmentCandidate],
) -> ScoredAssignmentCandidate | None:
    ordered = sorted(
        candidates,
        key=lambda candidate: (
            -candidate.score,
            candidate.source_index,
            candidate.target_index,
        ),
    )
    if len(ordered) > 1 and ordered[0].score == ordered[1].score:
        return None
    return ordered[0]


def reciprocal_best_assignments(
    candidates: list[ScoredAssignmentCandidate],
) -> tuple[ScoredAssignment, ...]:
    """Assign only unique source/target reciprocal best candidates.

    Outcomes are emitted for every source that has at least one candidate.
    Equal best scores abstain, and a source best that is not also its target's
    unique best abstains as nonreciprocal.
    """

    by_source: dict[int, list[ScoredAssignmentCandidate]] = defaultdict(list)
    by_target: dict[int, list[ScoredAssignmentCandidate]] = defaultdict(list)
    for candidate in candidates:
        by_source[candidate.source_index].append(candidate)
        by_target[candidate.target_index].append(candidate)

    source_best = {
        source_index: _unique_best(options)
        for source_index, options in by_source.items()
    }
    target_best = {
        target_index: _unique_best(options)
        for target_index, options in by_target.items()
    }
    outcomes: list[ScoredAssignment] = []
    for source_index, options in sorted(by_source.items()):
        ranked = sorted(options, key=lambda candidate: candidate.score, reverse=True)
        best = source_best[source_index]
        runner_up = ranked[1].score if len(ranked) > 1 else None
        if best is None:
            outcomes.append(
                ScoredAssignment(
                    source_index=source_index,
                    status="tied",
                    candidate=None,
                    best_score=ranked[0].score,
                    runner_up_score=runner_up,
                )
            )
            continue
        outcomes.append(
            ScoredAssignment(
                source_index=source_index,
                status=(
                    "matched"
                    if target_best[best.target_index] == best
                    else "nonreciprocal"
                ),
                candidate=best,
                best_score=best.score,
                runner_up_score=runner_up,
            )
        )
    return tuple(outcomes)
