from __future__ import annotations

import pytest

from doc_processing.matching.content import (
    STATEMENT_PREPARATION_VERSION,
    PreparedStatementContent,
)
from doc_processing.matching.statement_identity import (
    STATEMENT_PAIR_EVIDENCE_VERSION,
    StatementPairEvidence,
    collect_statement_pair_evidence,
)


def _prepared(text: str) -> PreparedStatementContent:
    return PreparedStatementContent.from_text(text)


def test_shared_pair_evidence_collects_policy_free_identity_facts() -> None:
    evidence = collect_statement_pair_evidence(
        _prepared("alpha alpha beta gamma"),
        _prepared("alpha alpha gamma delta suffix"),
    )

    assert evidence.multiset_overlap_count == 3
    assert evidence.source_recall == 0.75
    assert evidence.candidate_precision == pytest.approx(0.6)
    assert 0 < evidence.ordered_similarity < 1
    assert evidence.containment_direction == "neither"
    assert evidence.shared_prefix_token_count == 2
    assert evidence.shared_suffix_token_count == 0
    assert evidence.to_payload() == {
        "evidence_version": STATEMENT_PAIR_EVIDENCE_VERSION,
        "exact_safe_equal": False,
        "multiset_overlap_count": 3,
        "source_recall": 0.75,
        "candidate_precision": pytest.approx(0.6),
        "ordered_similarity": pytest.approx(evidence.ordered_similarity),
        "containment_direction": "neither",
        "shared_prefix_token_count": 2,
        "shared_suffix_token_count": 0,
    }


def test_shared_pair_evidence_reports_containment_boundaries_and_exact_safety() -> None:
    exact = collect_statement_pair_evidence(
        _prepared(r"alpha \frac{x}{y} omega"),
        _prepared(r"alpha \dfrac{x}{y} omega"),
    )
    contained = collect_statement_pair_evidence(
        _prepared("alpha beta gamma"),
        _prepared("prefix alpha beta gamma suffix"),
    )
    unsafe = collect_statement_pair_evidence(
        _prepared(r"alpha \Unknown beta"),
        _prepared(r"alpha \Unknown beta"),
    )
    structurally_different = collect_statement_pair_evidence(
        _prepared(r"alpha \frac{x}{y} omega"),
        _prepared(r"alpha \binom{x}{y} omega"),
    )

    assert exact.exact_safe_equal is True
    assert exact.containment_direction == "equal"
    assert exact.shared_prefix_token_count == 4
    assert exact.shared_suffix_token_count == 4
    assert contained.containment_direction == "candidate_contains_source"
    assert unsafe.exact_safe_equal is False
    assert structurally_different.exact_safe_equal is False


def test_shared_preparation_and_evidence_contracts_are_versioned() -> None:
    assert PreparedStatementContent.preparation_version == STATEMENT_PREPARATION_VERSION
    assert StatementPairEvidence.evidence_version == STATEMENT_PAIR_EVIDENCE_VERSION
