from __future__ import annotations

import pytest

from doc_processing.latex_utils.statements.normalization import normalize_statement_text
from doc_processing.matching.scoring import (
    CompositeWeights,
    composite_upper_bound,
    score_statements,
)


def test_default_composite_scores_rank_exact_and_reordered_candidates() -> None:
    exact = score_statements(
        normalize_statement_text("alpha beta gamma delta epsilon"),
        normalize_statement_text("alpha beta gamma delta epsilon"),
    )
    reordered = score_statements(
        normalize_statement_text("alpha beta gamma delta epsilon"),
        normalize_statement_text("gamma delta epsilon alpha beta"),
    )
    noisy = score_statements(
        normalize_statement_text("alpha beta gamma delta epsilon"),
        normalize_statement_text("alpha beta unrelated unrelated"),
    )

    assert exact.composite == 100.0
    assert reordered.composite > noisy.composite
    assert reordered.composite < exact.composite
    assert reordered.token_recall == 1.0
    assert noisy.token_precision < reordered.token_precision


def test_alternate_composite_weights_preserve_upper_bound_invariants() -> None:
    weights = CompositeWeights(token_set=0.60, token_ratio=0.20, partial=0.20)
    reordered_quick = score_statements(
        normalize_statement_text("alpha beta gamma delta epsilon"),
        normalize_statement_text("gamma delta epsilon alpha beta"),
        include_partial=False,
        composite_weights=weights,
    )
    reordered_full = score_statements(
        normalize_statement_text("alpha beta gamma delta epsilon"),
        normalize_statement_text("gamma delta epsilon alpha beta"),
        composite_weights=weights,
    )
    exact_quick = score_statements(
        normalize_statement_text("alpha beta gamma"),
        normalize_statement_text("alpha beta gamma"),
        include_partial=False,
        composite_weights=weights,
    )
    exact_full = score_statements(
        normalize_statement_text("alpha beta gamma"),
        normalize_statement_text("alpha beta gamma"),
        composite_weights=weights,
    )

    assert (
        composite_upper_bound(reordered_quick, composite_weights=weights)
        > reordered_full.composite
    )
    assert (
        composite_upper_bound(exact_quick, composite_weights=weights)
        == exact_full.composite
    )


def test_invalid_composite_weights_are_rejected() -> None:
    with pytest.raises(ValueError):
        CompositeWeights(token_set=0.50, token_ratio=0.50, partial=0.50)
    with pytest.raises(ValueError):
        CompositeWeights(token_set=1.10, token_ratio=-0.10, partial=0.0)
