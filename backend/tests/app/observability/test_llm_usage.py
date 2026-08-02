from __future__ import annotations

from decimal import Decimal
import logging
from typing import Any
from uuid import uuid4

import pytest
from sqlalchemy import select

from app.observability.contracts import (
    CorrelationSnapshot,
    LlmUsageMetrics,
    LlmUsageRecord,
)
from app.observability.llm_usage import NormalizedLlmUsageRecorder
from app.observability.models import LlmUsageEvent
from tests.app.observability.logging_helpers import capture_app_logger
from tests.app.observability.persistence_fakes import BrokenSessionFactory


def _record(**overrides: Any) -> LlmUsageRecord:
    values: dict[str, Any] = {
        "operation": "test_operation",
        "success": True,
        "correlation": CorrelationSnapshot(),
        "metrics": LlmUsageMetrics(),
    }
    values.update(overrides)
    return LlmUsageRecord(**values)


def test_normalized_metrics_derive_total_and_preserve_cost_precision() -> None:
    metrics = LlmUsageMetrics(
        input_tokens=10,
        cached_input_tokens=4,
        output_tokens=6,
        reasoning_tokens=2,
        duration_ms=42,
        cost="0.00000001",
    )

    assert metrics.total_tokens == 16
    assert metrics.cost == Decimal("0.00000001")
    assert metrics.to_db_kwargs() == {
        "input_tokens": 10,
        "cached_input_tokens": 4,
        "output_tokens": 6,
        "reasoning_tokens": 2,
        "total_tokens": 16,
        "duration_ms": 42,
        "cost": Decimal("0.00000001"),
    }


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"input_tokens": -1}, "input_tokens"),
        ({"duration_ms": True}, "duration_ms"),
        ({"cost": Decimal("NaN")}, "cost"),
        ({"input_tokens": 10, "output_tokens": 6, "total_tokens": 15}, "total_tokens"),
    ],
)
def test_normalized_metrics_reject_invalid_accounting(
    kwargs: dict[str, object],
    message: str,
) -> None:
    with pytest.raises((TypeError, ValueError), match=message):
        LlmUsageMetrics(**kwargs)


async def test_recorder_persists_normalized_success_failure_and_correlation(
    session_factory,
) -> None:
    document_id = uuid4()
    recorder = NormalizedLlmUsageRecorder(session_factory, enabled=True)

    await recorder.record(
        _record(
            operation="pdf_chat",
            correlation=CorrelationSnapshot(
                request_id="req_usage",
                document_id=document_id,
                pipeline_phase="chat",
                llm_call_id="call_success",
            ),
            metrics=LlmUsageMetrics(
                input_tokens=10,
                cached_input_tokens=4,
                output_tokens=6,
                reasoning_tokens=2,
                total_tokens=16,
                duration_ms=42,
                cost=Decimal("0.12345678"),
            ),
            provider="openai",
            model="test-model",
            cost_source="litellm_response",
        )
    )
    await recorder.record(
        _record(
            operation="statement_extraction",
            success=False,
            correlation=CorrelationSnapshot(
                request_id="req_failure",
                llm_call_id="call_failure",
            ),
            provider="openrouter",
            model="provider/model",
            error_type="ProviderUnavailableError",
            error_message="selected failure detail " + "x" * 2_000,
        )
    )

    async with session_factory() as session:
        rows = {
            row.operation: row for row in await session.scalars(select(LlmUsageEvent))
        }

    success = rows["pdf_chat"]
    assert success.success is True
    assert success.request_id == "req_usage"
    assert success.document_id == document_id
    assert success.pipeline_phase == "chat"
    assert success.llm_call_id == "call_success"
    assert success.provider == "openai"
    assert success.model == "test-model"
    assert success.input_tokens == 10
    assert success.cached_input_tokens == 4
    assert success.output_tokens == 6
    assert success.reasoning_tokens == 2
    assert success.total_tokens == 16
    assert success.duration_ms == 42
    assert success.cost == Decimal("0.12345678")
    assert success.cost_source == "litellm_response"

    failure = rows["statement_extraction"]
    assert failure.success is False
    assert failure.request_id == "req_failure"
    assert failure.provider == "openrouter"
    assert failure.model == "provider/model"
    assert failure.error_type == "ProviderUnavailableError"
    assert failure.error_message is not None
    assert len(failure.error_message) == 1_000
    assert failure.error_message.startswith("selected failure detail ")
    for retired_name in (
        "raw_usage_json",
        "raw_response_metadata_json",
        "observability_metadata_json",
    ):
        assert not hasattr(failure, retired_name)


async def test_disabled_recorder_does_no_session_work() -> None:
    await NormalizedLlmUsageRecorder(
        BrokenSessionFactory(),  # type: ignore[arg-type]
        enabled=False,
    ).record(_record())


async def test_persistence_failure_does_not_replace_provider_outcome(caplog) -> None:
    recorder = NormalizedLlmUsageRecorder(
        BrokenSessionFactory(),  # type: ignore[arg-type]
        enabled=True,
    )

    with capture_app_logger(
        caplog,
        logging.WARNING,
        "app.observability.llm_usage",
    ):
        await recorder.record(_record())

    assert [
        item.message
        for item in caplog.records
        if item.name == "app.observability.llm_usage"
    ] == ["Failed to record LLM usage event."]


async def test_internal_correlation_mapping_errors_remain_visible(
    session_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class MappingError(RuntimeError):
        pass

    def fail_mapping(self: CorrelationSnapshot) -> dict[str, Any]:
        raise MappingError("usage mapping bug")

    monkeypatch.setattr(CorrelationSnapshot, "to_llm_usage_db_kwargs", fail_mapping)

    with pytest.raises(MappingError, match="usage mapping bug"):
        await NormalizedLlmUsageRecorder(session_factory, enabled=True).record(
            _record()
        )
