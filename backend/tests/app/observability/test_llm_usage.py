from __future__ import annotations

from decimal import Decimal
import logging
from typing import Any

import pytest

from app.observability.contracts import (
    CorrelationSnapshot,
    LlmUsageMetrics,
    LlmUsageRecord,
)
import app.observability.llm_usage as llm_usage
from app.observability.llm_usage import NormalizedLlmUsageRecorder
from app.observability.metrics import MetricSample
from tests.app.observability.logging_helpers import capture_app_logger


def _record(**overrides: Any) -> LlmUsageRecord:
    values: dict[str, Any] = {
        "operation": "pdf_chat",
        "success": True,
        "correlation": CorrelationSnapshot(
            request_id="high-card-request",
            llm_call_id="high-card-call",
        ),
        "metrics": LlmUsageMetrics(
            input_tokens=10,
            cached_input_tokens=4,
            output_tokens=6,
            reasoning_tokens=2,
            duration_ms=42,
            cost=Decimal("0.12345678"),
        ),
    }
    values.update(overrides)
    return LlmUsageRecord(**values)


async def test_llm_usage_emits_token_cost_duration_metrics_without_identity_labels(
    caplog, monkeypatch
) -> None:
    samples: list[MetricSample] = []
    monkeypatch.setattr(llm_usage, "emit_metric", samples.append)
    with capture_app_logger(caplog, logging.INFO, llm_usage.logger.name):
        await NormalizedLlmUsageRecorder().record(_record())

    log = next(record.getMessage() for record in caplog.records)
    assert '"event":"llm.usage"' in log
    assert '"outcome":"success"' in log
    assert "prompt, document" not in log
    assert "private-provider" not in log
    assert "private-model" not in log

    by_name = {sample.name: sample for sample in samples}
    assert by_name["math_reader_llm_calls_total"].value == 1
    assert by_name["math_reader_llm_input_tokens_total"].value == 10
    assert by_name["math_reader_llm_cached_input_tokens_total"].value == 4
    assert by_name["math_reader_llm_output_tokens_total"].value == 6
    assert by_name["math_reader_llm_reasoning_tokens_total"].value == 2
    assert by_name["math_reader_llm_cost_total"].value == Decimal("0.12345678")
    assert by_name["math_reader_llm_duration_ms"].value == 42
    assert {tuple(sample.labels) for sample in samples} == {("operation", "outcome")}


async def test_llm_cancellation_is_not_counted_as_provider_failure(
    caplog, monkeypatch
) -> None:
    samples: list[MetricSample] = []
    monkeypatch.setattr(llm_usage, "emit_metric", samples.append)
    cancelled = _record(
        success=False,
        cancelled=True,
        error_type="CancelledError",
        metrics=LlmUsageMetrics(duration_ms=19),
    )

    with capture_app_logger(caplog, logging.INFO, llm_usage.logger.name):
        await NormalizedLlmUsageRecorder().record(cancelled)

    log = next(record.getMessage() for record in caplog.records)
    assert '"outcome":"cancelled"' in log
    assert '"error_type":"CancelledError"' in log
    assert {sample.labels["outcome"] for sample in samples} == {"cancelled"}
    assert {sample.name for sample in samples} == {
        "math_reader_llm_calls_total",
        "math_reader_llm_duration_ms",
    }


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


async def test_llm_metric_failure_is_best_effort(caplog, monkeypatch) -> None:
    def broken_metric(_sample: MetricSample) -> None:
        raise RuntimeError("metrics unavailable")

    monkeypatch.setattr(llm_usage, "emit_metric", broken_metric)
    with capture_app_logger(caplog, logging.WARNING, llm_usage.logger.name):
        await NormalizedLlmUsageRecorder().record(_record())

    assert any(
        record.getMessage() == "Failed to emit normalized LLM usage telemetry."
        for record in caplog.records
    )
