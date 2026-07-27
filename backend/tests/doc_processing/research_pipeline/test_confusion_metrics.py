from __future__ import annotations

import json

import pytest

from doc_processing.research_pipeline.s06_analysis.confusion_metrics import (
    ConfusionMetrics,
)
from doc_processing.research_pipeline.s06_analysis.sweep_reference_fuzzy_params import (
    LabelRecord as ReferenceLabelRecord,
)
from doc_processing.research_pipeline.s06_analysis.sweep_reference_fuzzy_params import (
    compute_labeled_metrics as compute_reference_metrics,
)
from doc_processing.research_pipeline.s06_analysis.sweep_statement_fuzzy_params import (
    LabelRecord as StatementLabelRecord,
)
from doc_processing.research_pipeline.s06_analysis.sweep_statement_fuzzy_params import (
    compute_labeled_metrics as compute_statement_metrics,
)


@pytest.mark.parametrize(
    ("counts", "expected_rates"),
    [
        pytest.param((0, 0, 0), (None, None, None), id="no-evidence"),
        pytest.param((2, 0, 0), (1.0, 1.0, 1.0), id="true-positives"),
        pytest.param((0, 2, 0), (0.0, None, None), id="false-positives-only"),
        pytest.param((0, 0, 2), (None, 0.0, None), id="false-negatives-only"),
        pytest.param((0, 1, 1), (0.0, 0.0, 0.0), id="defined-zero"),
        pytest.param((2, 1, 2), (0.666667, 0.5, 0.571429), id="mixed"),
    ],
)
def test_confusion_metrics_persist_explicit_denominator_policy(
    counts: tuple[int, int, int],
    expected_rates: tuple[float | None, float | None, float | None],
) -> None:
    metrics = ConfusionMetrics.from_counts(
        true_positive=counts[0],
        false_positive=counts[1],
        false_negative=counts[2],
    )

    persisted = json.loads(json.dumps(metrics.to_summary_fields()))

    assert (
        persisted["labeled_precision"],
        persisted["labeled_recall"],
        persisted["labeled_f1"],
    ) == expected_rates
    assert (
        persisted["labeled_true_positive"],
        persisted["labeled_false_positive"],
        persisted["labeled_false_negative"],
    ) == counts


def test_statement_and_reference_reports_share_defined_zero_f1() -> None:
    statement_metrics = compute_statement_metrics(
        {
            "missed": StatementLabelRecord(
                case_id="missed",
                paper_id="paper",
                gold_index=1,
                candidate_global_index=1,
                label="should_match_different_candidate",
            ),
            "accepted-wrong": StatementLabelRecord(
                case_id="accepted-wrong",
                paper_id="paper",
                gold_index=2,
                candidate_global_index=2,
                label="bad_candidate",
            ),
        },
        {"accepted-wrong"},
    )
    reference_metrics = compute_reference_metrics(
        {
            "missed": ReferenceLabelRecord(
                case_id="missed",
                paper_id="paper",
                statement_index=1,
                structured_identity="theorem:1",
                programmatic_identity="theorem:2",
                label="should_pair_different_reference",
            ),
            "accepted-wrong": ReferenceLabelRecord(
                case_id="accepted-wrong",
                paper_id="paper",
                statement_index=2,
                structured_identity="lemma:1",
                programmatic_identity="lemma:2",
                label="bad_programmatic_reference",
            ),
        },
        {"accepted-wrong"},
    )

    assert statement_metrics.to_summary_fields() == (
        reference_metrics.to_summary_fields()
    )
    assert statement_metrics.to_summary_fields() == {
        "labeled_true_positive": 0,
        "labeled_false_positive": 1,
        "labeled_false_negative": 1,
        "labeled_precision": 0.0,
        "labeled_recall": 0.0,
        "labeled_f1": 0.0,
    }
