from doc_processing.reconciliation.assignment import (
    ScoredAssignmentCandidate,
    reciprocal_best_assignments,
)


def test_reciprocal_best_assignment_matches_mutual_unique_bests() -> None:
    outcomes = reciprocal_best_assignments(
        [
            ScoredAssignmentCandidate(0, 0, 0.95),
            ScoredAssignmentCandidate(0, 1, 0.80),
            ScoredAssignmentCandidate(1, 0, 0.90),
            ScoredAssignmentCandidate(1, 1, 0.85),
        ]
    )

    assert [(outcome.source_index, outcome.status) for outcome in outcomes] == [
        (0, "matched"),
        (1, "nonreciprocal"),
    ]
    assert outcomes[0].candidate == ScoredAssignmentCandidate(0, 0, 0.95)
    assert outcomes[0].runner_up_score == 0.80
    assert outcomes[1].candidate == ScoredAssignmentCandidate(1, 0, 0.90)


def test_reciprocal_best_assignment_abstains_on_an_exact_source_tie() -> None:
    outcomes = reciprocal_best_assignments(
        [
            ScoredAssignmentCandidate(0, 0, 0.90),
            ScoredAssignmentCandidate(0, 1, 0.90),
        ]
    )

    assert len(outcomes) == 1
    assert outcomes[0].status == "tied"
    assert outcomes[0].candidate is None
    assert outcomes[0].best_score == 0.90
    assert outcomes[0].runner_up_score == 0.90
