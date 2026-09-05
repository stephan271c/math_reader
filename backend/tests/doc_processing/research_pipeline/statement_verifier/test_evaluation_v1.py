from __future__ import annotations

from doc_processing.research_pipeline.s06_analysis.statement_verifier.evaluation_v1 import (
    EVIDENCE_V1_EVALUATION_SCHEMA_VERSION,
    build_side_by_side_evaluation,
)
from doc_processing.research_pipeline.s06_analysis.statement_verifier.v1 import (
    DEFAULT_DIAGNOSTIC_ALTERNATIVE_LIMIT,
    PRODUCTION_BASELINE_POLICY_ID,
)


def test_empty_side_by_side_evaluation_is_valid_and_deterministic() -> None:
    first = build_side_by_side_evaluation([], [])
    second = build_side_by_side_evaluation([], [])

    assert first == second
    assert first["schema_version"] == EVIDENCE_V1_EVALUATION_SCHEMA_VERSION
    recall = first["labeled_metrics"][PRODUCTION_BASELINE_POLICY_ID][
        "candidate_recall_at_k"
    ]
    assert recall["retained_limit"] == DEFAULT_DIAGNOSTIC_ALTERNATIVE_LIMIT + 1
    assert recall["at_retained_limit"] is None
