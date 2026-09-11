from __future__ import annotations

from decimal import Decimal
import json
import logging
from typing import Any

import pytest

from app.observability.contracts import CorrelationSnapshot, LlmUsageRecord
import app.observability.llm_usage as llm_usage
from app.observability.llm_usage import NormalizedLlmUsageRecorder
from doc_processing.llm_io.telemetry import LlmUsageMetrics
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


async def test_llm_usage_emits_one_log_with_complete_usage_and_correlation(
    caplog,
) -> None:
    with capture_app_logger(caplog, logging.INFO, "app"):
        await NormalizedLlmUsageRecorder().record(_record())

    [record] = caplog.records
    assert json.loads(record.getMessage().removeprefix("diagnostic=")) == {
        "event": "llm.usage",
        "operation": "pdf_chat",
        "outcome": "success",
        "correlation": {
            "request_id": "high-card-request",
            "llm_call_id": "high-card-call",
        },
        "input_tokens": 10,
        "cached_input_tokens": 4,
        "output_tokens": 6,
        "reasoning_tokens": 2,
        "total_tokens": 16,
        "duration_ms": 42,
        "cost": "0.12345678",
    }


@pytest.mark.parametrize(
    ("metrics", "expected_usage"),
    [
        (LlmUsageMetrics(), {}),
        (
            LlmUsageMetrics(
                input_tokens=0,
                cached_input_tokens=0,
                output_tokens=0,
                reasoning_tokens=0,
                duration_ms=0,
                cost=Decimal("0.0000"),
            ),
            {
                "input_tokens": 0,
                "cached_input_tokens": 0,
                "output_tokens": 0,
                "reasoning_tokens": 0,
                "total_tokens": 0,
                "duration_ms": 0,
                "cost": "0.0000",
            },
        ),
        (LlmUsageMetrics(total_tokens=9), {"total_tokens": 9}),
    ],
    ids=["unavailable", "explicit-zeros", "total-only"],
)
async def test_usage_logging_preserves_zero_and_partial_accounting(
    caplog,
    metrics: LlmUsageMetrics,
    expected_usage: dict[str, object],
) -> None:
    with capture_app_logger(caplog, logging.INFO, "app"):
        await NormalizedLlmUsageRecorder().record(_record(metrics=metrics))

    [record] = caplog.records
    assert json.loads(record.getMessage().removeprefix("diagnostic=")) == {
        "event": "llm.usage",
        "operation": "pdf_chat",
        "outcome": "success",
        "correlation": {
            "request_id": "high-card-request",
            "llm_call_id": "high-card-call",
        },
        **expected_usage,
    }


@pytest.mark.parametrize(
    ("cancelled", "outcome", "error_type"),
    [(True, "cancelled", "CancelledError"), (False, "failure", "TimeoutError")],
)
async def test_unsuccessful_llm_usage_preserves_outcome_and_partial_accounting(
    caplog, cancelled: bool, outcome: str, error_type: str
) -> None:
    usage = _record(
        success=False,
        cancelled=cancelled,
        error_type=error_type,
        metrics=LlmUsageMetrics(input_tokens=10, duration_ms=19),
    )

    with capture_app_logger(caplog, logging.INFO, "app"):
        await NormalizedLlmUsageRecorder().record(usage)

    [record] = caplog.records
    assert json.loads(record.getMessage().removeprefix("diagnostic=")) == {
        "event": "llm.usage",
        "operation": "pdf_chat",
        "outcome": outcome,
        "error_type": error_type,
        "correlation": {
            "request_id": "high-card-request",
            "llm_call_id": "high-card-call",
        },
        "input_tokens": 10,
        "duration_ms": 19,
    }


async def test_llm_log_failure_is_best_effort(caplog, monkeypatch) -> None:
    def broken_log(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("logging unavailable")

    monkeypatch.setattr(llm_usage.logger, "info", broken_log)
    with capture_app_logger(caplog, logging.WARNING, llm_usage.logger.name):
        await NormalizedLlmUsageRecorder().record(_record())

    assert any(
        record.getMessage() == "Failed to emit normalized LLM usage telemetry."
        for record in caplog.records
    )
