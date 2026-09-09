from decimal import Decimal

import pytest

from doc_processing.llm_io.telemetry import LlmUsageMetrics


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"input_tokens": -1}, "input_tokens"),
        ({"duration_ms": True}, "duration_ms"),
        ({"cost": Decimal("NaN")}, "cost"),
        ({"cost": Decimal("Infinity")}, "cost"),
        ({"input_tokens": 10, "output_tokens": 6, "total_tokens": 15}, "total_tokens"),
    ],
)
def test_llm_metrics_reject_negative_non_finite_and_inconsistent_values(
    kwargs: dict[str, object],
    message: str,
) -> None:
    with pytest.raises((TypeError, ValueError), match=message):
        LlmUsageMetrics(**kwargs)


@pytest.mark.parametrize("cost", [Decimal("0.25"), 0.25, "0.25"])
def test_usage_metrics_normalize_cost_and_derive_only_known_token_totals(cost) -> None:
    metrics = LlmUsageMetrics(input_tokens=8, output_tokens=5, cost=cost)

    assert metrics.total_tokens == 13
    assert metrics.cost == Decimal("0.25")
    assert LlmUsageMetrics(input_tokens=8).total_tokens is None
