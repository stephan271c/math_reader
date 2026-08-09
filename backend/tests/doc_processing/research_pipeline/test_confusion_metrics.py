from __future__ import annotations

import json

import pytest

from doc_processing.research_pipeline.s06_analysis.confusion_metrics import (
    ConfusionMetrics,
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


@pytest.mark.parametrize(
    ("field", "value"),
    [
        pytest.param("true_positive", -1, id="negative"),
        pytest.param("false_positive", True, id="boolean"),
        pytest.param("false_negative", 1.5, id="non-integer"),
    ],
)
def test_confusion_metrics_reject_invalid_counts(field: str, value: object) -> None:
    counts: dict[str, object] = {
        "true_positive": 0,
        "false_positive": 0,
        "false_negative": 0,
    }
    counts[field] = value

    with pytest.raises(ValueError, match="non-negative integers"):
        ConfusionMetrics.from_counts(**counts)  # type: ignore[arg-type]
