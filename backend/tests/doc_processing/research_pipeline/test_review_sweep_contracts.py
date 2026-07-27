from __future__ import annotations

import pytest

from doc_processing.research_pipeline.s06_analysis.review_sweep_contracts import (
    simplex_triplets,
)


def test_simplex_min_weight_is_a_true_lower_bound() -> None:
    weights = simplex_triplets(step=0.1, min_weight=0.25)

    assert weights
    assert all(component >= 0.25 for triplet in weights for component in triplet)
    assert (0.3, 0.3, 0.4) in weights


@pytest.mark.parametrize(
    "step",
    [0.3, 1 / 3, 0.0, -0.1, float("nan"), float("inf")],
)
def test_simplex_rejects_invalid_grid_steps(step: float) -> None:
    with pytest.raises(ValueError):
        simplex_triplets(step=step, min_weight=0.0)


@pytest.mark.parametrize("min_weight", [-0.1, float("nan"), float("inf")])
def test_simplex_rejects_invalid_minimums(min_weight: float) -> None:
    with pytest.raises(ValueError):
        simplex_triplets(step=0.1, min_weight=min_weight)


def test_simplex_is_deterministic_and_empty_when_minimum_cannot_fit() -> None:
    first = simplex_triplets(step=0.1, min_weight=0.4)
    second = simplex_triplets(step=0.1, min_weight=0.4)

    assert first == second == []
