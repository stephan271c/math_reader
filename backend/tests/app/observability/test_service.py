from __future__ import annotations

from contextlib import contextmanager
from decimal import Decimal
import logging
from typing import Any
from uuid import uuid4

import pytest
from sqlalchemy import select

from app.core.config import Settings
from app.observability.contracts import (
    CorrelationSnapshot,
    LlmUsageMetrics,
    LlmUsageRecord,
    LlmUsageTelemetry,
    ObservabilityEventRecord,
)
from app.observability.models import LlmUsageEvent, ObservabilityEvent
from app.observability.redaction import sanitize_observability_payload
from app.observability.service import ObservabilityService


@contextmanager
def capture_app_logger(caplog, level: int, logger_name: str):
    app_logger = logging.getLogger("app")
    app_logger.addHandler(caplog.handler)
    caplog.set_level(level, logger=logger_name)
    try:
        yield
    finally:
        app_logger.removeHandler(caplog.handler)


def _llm_usage_record(**overrides: Any) -> LlmUsageRecord:
    kwargs: dict[str, Any] = {
        "operation": "test_operation",
        "success": True,
        "correlation": CorrelationSnapshot(),
        "metrics": LlmUsageMetrics(),
    }
    kwargs.update(overrides)
    return LlmUsageRecord(**kwargs)


def _event_record(**overrides: Any) -> ObservabilityEventRecord:
    kwargs: dict[str, Any] = {
        "event_type": "test.event",
        "message": "Test event.",
        "correlation": CorrelationSnapshot(),
    }
    kwargs.update(overrides)
    return ObservabilityEventRecord(**kwargs)


def test_llm_usage_metrics_default_currency_is_usd() -> None:
    metrics = LlmUsageMetrics(cost_usd=Decimal("0.01"))

    assert metrics.currency == "USD"


def test_llm_usage_metrics_normalizes_lowercase_usd() -> None:
    metrics = LlmUsageMetrics(cost_usd=Decimal("0.01"), currency="usd")

    assert metrics.currency == "USD"


def test_llm_usage_record_accepts_canonical_metrics_boundary() -> None:
    metrics = LlmUsageMetrics(input_tokens=2, output_tokens=3, cost_usd="0.01")
    record = LlmUsageRecord(
        operation="test_operation",
        success=True,
        correlation=CorrelationSnapshot(),
        metrics=metrics,
    )

    assert record.metrics is metrics
    assert record.total_tokens == 5
    assert record.cost_usd == Decimal("0.01")


def test_llm_usage_telemetry_accepts_canonical_metrics_boundary() -> None:
    metrics = LlmUsageMetrics(input_tokens=2, output_tokens=3, cost_usd="0.01")
    telemetry = LlmUsageTelemetry(
        operation="test_operation",
        success=True,
        llm_call_id="llm_test",
        metrics=metrics,
    )

    assert telemetry.metrics is metrics
    assert telemetry.total_tokens == 5
    assert telemetry.cost_usd == Decimal("0.01")


async def test_observability_service_records_event_with_explicit_correlation(
    session_factory,
) -> None:
    service = ObservabilityService(session_factory, Settings(_env_file=None))
    document_id = uuid4()

    await service.record_event_record(
        _event_record(
            event_type="pipeline.step",
            message="Step completed.",
            level="info",
            correlation=CorrelationSnapshot(
                request_id="req_service",
                document_id=document_id,
                pipeline_phase="statement_extraction",
            ),
            payload_json={"step": "normalize"},
        )
    )

    async with session_factory() as session:
        event = (
            await session.scalars(
                select(ObservabilityEvent).where(
                    ObservabilityEvent.request_id == "req_service"
                )
            )
        ).one()

    assert event.document_id == document_id
    assert event.pipeline_phase == "statement_extraction"
    assert event.payload_json == {"step": "normalize"}


async def test_observability_service_redacts_event_secrets(
    session_factory,
) -> None:
    service = ObservabilityService(session_factory, Settings(_env_file=None))

    await service.record_event_record(
        _event_record(
            event_type="secret.event",
            message=(
                "Request failed with api_key=sk-secret12345678 and "
                "https://user:pass@example.test/path and "
                "Authorization: Basic dXNlcjpwYXNz and "
                "Authorization: Token token-secret"
            ),
            error_message=(
                "Authorization: Bearer secret-token-value and "
                "Authorization: ApiKey apikey-secret"
            ),
            error_type=(
                'ProviderAuthError {"Authorization": "Basic type-secret=="} '
                "api_key=type-secret-key"
            ),
            correlation=CorrelationSnapshot(),
            payload_json={
                "provider": "openai",
                "api_key": "plain-secret",
                "nested": {
                    "headers": {"Authorization": "Bearer nested-secret"},
                    "prompt_tokens": 15,
                    "total_tokens": 20,
                },
                "items": [
                    {
                        "url": "https://name:password@example.test/v1",
                        "status": "failed",
                    }
                ],
            },
        )
    )

    async with session_factory() as session:
        event = (
            await session.scalars(
                select(ObservabilityEvent).where(
                    ObservabilityEvent.event_type == "secret.event"
                )
            )
        ).one()

    serialized = str(
        {
            "message": event.message,
            "error_type": event.error_type,
            "error_message": event.error_message,
            "payload_json": event.payload_json,
        }
    )
    assert "sk-secret12345678" not in serialized
    assert "secret-token-value" not in serialized
    assert "plain-secret" not in serialized
    assert "dXNlcjpwYXNz" not in serialized
    assert "token-secret" not in serialized
    assert "apikey-secret" not in serialized
    assert "type-secret" not in serialized
    assert "type-secret-key" not in serialized
    assert "user:pass@" not in serialized
    assert "name:password@" not in serialized
    assert event.error_type == (
        'ProviderAuthError {"Authorization": "[redacted]"} api_key=[redacted]'
    )
    assert event.payload_json["provider"] == "openai"
    assert event.payload_json["nested"]["prompt_tokens"] == 15
    assert event.payload_json["nested"]["total_tokens"] == 20


async def test_observability_service_redacts_serialized_keyed_secrets_in_event_text(
    session_factory,
) -> None:
    service = ObservabilityService(session_factory, Settings(_env_file=None))

    await service.record_event_record(
        _event_record(
            event_type="serialized.secret.event",
            message=(
                'provider error {"Authorization": "Basic abc123==", '
                '"total_tokens": 42, "prompt_tokens": 21}'
            ),
            error_message=(
                "failed with {'api_key': 'plain-secret'} and "
                'headers={"apiToken":"plain-token-secret"}'
            ),
            correlation=CorrelationSnapshot(),
        )
    )

    async with session_factory() as session:
        event = (
            await session.scalars(
                select(ObservabilityEvent).where(
                    ObservabilityEvent.event_type == "serialized.secret.event"
                )
            )
        ).one()

    serialized = str({"message": event.message, "error_message": event.error_message})
    assert "abc123==" not in serialized
    assert "plain-secret" not in serialized
    assert "plain-token-secret" not in serialized
    assert '"Authorization": "[redacted]"' in event.message
    assert '"total_tokens": 42' in event.message
    assert '"prompt_tokens": 21' in event.message
    assert "'api_key': '[redacted]'" in event.error_message
    assert 'headers={"apiToken":"[redacted]"}' in event.error_message


async def test_observability_service_redacts_event_in_session(
    session_factory,
) -> None:
    service = ObservabilityService(session_factory, Settings(_env_file=None))

    async with session_factory() as session:
        async with session.begin():
            await service.record_event_record_in_session(
                session=session,
                record=_event_record(
                    event_type="secret.event.in_session",
                    message="Bearer in-session-token",
                    correlation=CorrelationSnapshot(),
                    error_type=(
                        'ProviderAuthError {"Authorization": "Basic session-secret=="}'
                    ),
                    payload_json={"extraction_api_key": "request-secret"},
                ),
            )

    async with session_factory() as session:
        event = (
            await session.scalars(
                select(ObservabilityEvent).where(
                    ObservabilityEvent.event_type == "secret.event.in_session"
                )
            )
        ).one()

    assert "in-session-token" not in event.message
    assert "session-secret" not in event.error_type
    assert event.error_type == 'ProviderAuthError {"Authorization": "[redacted]"}'
    assert event.payload_json == {"extraction_api_key": "[redacted]"}


async def test_observability_service_ignores_llm_call_id_for_generic_events(
    session_factory,
) -> None:
    service = ObservabilityService(session_factory, Settings(_env_file=None))

    await service.record_event_record(
        _event_record(
            event_type="generic.event",
            message="Generic event completed.",
            correlation=CorrelationSnapshot(
                request_id="req_event_llm",
                llm_call_id="call_2",
            ),
        )
    )

    async with session_factory() as session:
        event = (
            await session.scalars(
                select(ObservabilityEvent).where(
                    ObservabilityEvent.request_id == "req_event_llm"
                )
            )
        ).one()

    assert event.event_type == "generic.event"


async def test_observability_service_swallow_db_failures(caplog) -> None:
    class BrokenSessionFactory:
        def __call__(self):
            raise RuntimeError("database unavailable")

    service = ObservabilityService(BrokenSessionFactory(), Settings(_env_file=None))

    with capture_app_logger(caplog, logging.WARNING, "app.observability.service"):
        await service.record_event_record(
            _event_record(
                event_type="test.failure",
                message="Will not persist.",
                correlation=CorrelationSnapshot(),
            )
        )

    assert [
        record.message
        for record in caplog.records
        if record.name == "app.observability.service"
    ] == ["Failed to record observability event."]


async def test_observability_service_propagates_event_db_failures_with_flag() -> None:
    class BrokenSessionFactory:
        def __call__(self):
            raise RuntimeError("database unavailable")

    service = ObservabilityService(BrokenSessionFactory(), Settings(_env_file=None))

    with pytest.raises(RuntimeError, match="database unavailable"):
        await service.record_event_record(
            _event_record(
                event_type="test.failure",
                message="Will not persist.",
                correlation=CorrelationSnapshot(),
            ),
            raise_on_error=True,
        )


async def test_observability_service_propagates_event_mapping_errors_by_default(
    session_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class SentinelMappingError(RuntimeError):
        pass

    def fail_event_mapping(self: CorrelationSnapshot) -> dict[str, Any]:
        raise SentinelMappingError("event mapping bug")

    monkeypatch.setattr(
        CorrelationSnapshot,
        "to_event_db_kwargs",
        fail_event_mapping,
    )

    service = ObservabilityService(session_factory, Settings(_env_file=None))

    with pytest.raises(SentinelMappingError, match="event mapping bug"):
        await service.record_event_record(
            _event_record(
                event_type="test.mapping_failure",
                message="Mapping should fail.",
                correlation=CorrelationSnapshot(),
            ),
            raise_on_error=False,
        )


async def test_observability_service_records_llm_usage_with_nullable_usage_and_cost(
    session_factory,
) -> None:
    service = ObservabilityService(session_factory, Settings(_env_file=None))

    await service.record_llm_usage_record(
        _llm_usage_record(
            operation="pdf_chat",
            success=True,
            correlation=CorrelationSnapshot(request_id="req_llm", llm_call_id="call_1"),
            metrics=LlmUsageMetrics(cost_usd=Decimal("0.12345678")),
            provider="openai",
            model="test-model",
            cost_source="litellm_response",
            raw_usage_json={"total_tokens": None},
            observability_metadata_json={"safe": "metadata"},
        )
    )

    async with session_factory() as session:
        event = (
            await session.scalars(
                select(LlmUsageEvent).where(LlmUsageEvent.request_id == "req_llm")
            )
        ).one()

    assert event.llm_call_id == "call_1"
    assert event.operation == "pdf_chat"
    assert event.provider == "openai"
    assert event.model == "test-model"
    assert event.input_tokens is None
    assert event.output_tokens is None
    assert event.cost_usd == Decimal("0.12345678")
    assert event.cost_source == "litellm_response"
    assert event.raw_usage_json == {"total_tokens": None}
    assert event.observability_metadata_json == {"safe": "metadata"}


async def test_observability_service_redacts_llm_usage_payloads(
    session_factory,
) -> None:
    service = ObservabilityService(session_factory, Settings(_env_file=None))

    await service.record_llm_usage_record(
        _llm_usage_record(
            operation="statement_extraction",
            success=False,
            correlation=CorrelationSnapshot(),
            error_message="provider returned Bearer llm-secret-token",
            raw_usage_json={"prompt_tokens": 9, "total_tokens": 12},
            raw_response_metadata_json={
                "model": "test-model",
                "hidden_params": {"api_key": "hidden-secret"},
            },
            observability_metadata_json={
                "request": {
                    "authorization": "Bearer metadata-secret",
                    "base_url": "https://user:pass@example.test/v1",
                },
                "chunk_count": 3,
            },
        )
    )

    async with session_factory() as session:
        event = (
            await session.scalars(
                select(LlmUsageEvent).where(
                    LlmUsageEvent.operation == "statement_extraction"
                )
            )
        ).one()

    serialized = str(
        {
            "error_message": event.error_message,
            "raw_response_metadata_json": event.raw_response_metadata_json,
            "observability_metadata_json": event.observability_metadata_json,
        }
    )
    assert "llm-secret-token" not in serialized
    assert "hidden-secret" not in serialized
    assert "metadata-secret" not in serialized
    assert "user:pass@" not in serialized
    assert event.raw_usage_json == {"prompt_tokens": 9, "total_tokens": 12}
    assert event.raw_response_metadata_json["model"] == "test-model"
    assert event.observability_metadata_json["chunk_count"] == 3


async def test_observability_service_redacts_llm_usage_scalar_strings(
    session_factory,
) -> None:
    service = ObservabilityService(session_factory, Settings(_env_file=None))

    await service.record_llm_usage_record(
        _llm_usage_record(
            operation="statement_extraction api_key=operation-secret",
            success=False,
            correlation=CorrelationSnapshot(),
            provider="openai api_key=provider-secret",
            model="provider/model sk-modelsecret1234",
            cost_source='headers={"apiToken":"cost-source-secret"} total_tokens=13',
            error_type='ProviderAuthError {"Authorization": "Basic type-secret=="}',
        )
    )

    async with session_factory() as session:
        event = (
            await session.scalars(
                select(LlmUsageEvent).where(LlmUsageEvent.provider.like("openai%"))
            )
        ).one()

    serialized = str(
        {
            "operation": event.operation,
            "provider": event.provider,
            "model": event.model,
            "cost_source": event.cost_source,
            "error_type": event.error_type,
        }
    )
    assert "operation-secret" not in serialized
    assert "provider-secret" not in serialized
    assert "modelsecret1234" not in serialized
    assert "cost-source-secret" not in serialized
    assert "type-secret" not in serialized
    assert event.operation == "statement_extraction api_key=[redacted]"
    assert event.provider == "openai api_key=[redacted]"
    assert event.model == "provider/model sk-[redacted]"
    assert event.cost_source == 'headers={"apiToken":"[redacted]"} total_tokens=13'
    assert event.error_type == 'ProviderAuthError {"Authorization": "[redacted]"}'


async def test_observability_service_swallows_llm_usage_db_failures(caplog) -> None:
    class BrokenSessionFactory:
        def __call__(self):
            raise RuntimeError("database unavailable")

    service = ObservabilityService(BrokenSessionFactory(), Settings(_env_file=None))

    with capture_app_logger(caplog, logging.WARNING, "app.observability.service"):
        await service.record_llm_usage_record(
            _llm_usage_record(
                operation="test.failure",
                success=False,
                correlation=CorrelationSnapshot(),
            )
        )

    assert [
        record.message
        for record in caplog.records
        if record.name == "app.observability.service"
    ] == ["Failed to record LLM usage event."]


async def test_observability_service_propagates_llm_db_failures_with_flag() -> None:
    class BrokenSessionFactory:
        def __call__(self):
            raise RuntimeError("database unavailable")

    service = ObservabilityService(BrokenSessionFactory(), Settings(_env_file=None))

    with pytest.raises(RuntimeError, match="database unavailable"):
        await service.record_llm_usage_record(
            _llm_usage_record(
                operation="test.failure",
                success=False,
                correlation=CorrelationSnapshot(),
            ),
            raise_on_error=True,
        )


async def test_observability_service_propagates_llm_usage_mapping_errors_by_default(
    session_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class SentinelMappingError(RuntimeError):
        pass

    def fail_llm_usage_mapping(self: CorrelationSnapshot) -> dict[str, Any]:
        raise SentinelMappingError("llm usage mapping bug")

    monkeypatch.setattr(
        CorrelationSnapshot,
        "to_llm_usage_db_kwargs",
        fail_llm_usage_mapping,
    )

    service = ObservabilityService(session_factory, Settings(_env_file=None))

    with pytest.raises(SentinelMappingError, match="llm usage mapping bug"):
        await service.record_llm_usage_record(
            _llm_usage_record(
                operation="test.mapping_failure",
                success=False,
                correlation=CorrelationSnapshot(),
            ),
            raise_on_error=False,
        )


def test_sanitize_observability_payload_redacts_token_suffix_keys() -> None:
    payload = {
        "session_token": "session-secret",
        "authToken": "auth-secret",
        "apiToken": "api-secret",
        "prompt_tokens": 15,
        "total_tokens": 20,
        "cached_input_tokens": 7,
        "reasoning_tokens": 3,
        "message": "authToken=auth-secret apiToken=api-secret session_token=session-secret",
    }

    assert sanitize_observability_payload(payload) == {
        "session_token": "[redacted]",
        "authToken": "[redacted]",
        "apiToken": "[redacted]",
        "prompt_tokens": 15,
        "total_tokens": 20,
        "cached_input_tokens": 7,
        "reasoning_tokens": 3,
        "message": "authToken=[redacted] apiToken=[redacted] session_token=[redacted]",
    }


def test_sanitize_observability_payload_does_not_mutate_input() -> None:
    payload = {
        "safe": {"provider": "openai"},
        "nested": [{"api_key": "sk-secret12345678"}],
    }

    sanitized = sanitize_observability_payload(payload)

    assert sanitized == {
        "safe": {"provider": "openai"},
        "nested": [{"api_key": "[redacted]"}],
    }
    assert payload == {
        "safe": {"provider": "openai"},
        "nested": [{"api_key": "sk-secret12345678"}],
    }


def test_correlation_snapshot_merges_and_serializes_allowed_fields() -> None:
    document_id = uuid4()
    project_id = uuid4()
    thread_id = uuid4()

    snapshot = CorrelationSnapshot.from_mapping(
        {
            "request_id": "req-1",
            "parent_request_id": "parent-1",
            "project_id": project_id,
        }
    ).merge(
        {
            "document_id": document_id,
            "llm_call_id": "llm-1",
        },
        thread_id=thread_id,
        parent_request_id=None,
        pipeline_phase="statement_extraction",
    )

    assert snapshot.request_id == "req-1"
    assert snapshot.parent_request_id is None
    assert snapshot.document_id == document_id
    assert snapshot.project_id == project_id
    assert snapshot.thread_id == thread_id
    assert snapshot.pipeline_phase == "statement_extraction"
    assert snapshot.llm_call_id == "llm-1"

    assert snapshot.to_event_db_kwargs() == {
        "request_id": "req-1",
        "parent_request_id": None,
        "celery_task_id": None,
        "document_id": document_id,
        "project_id": project_id,
        "thread_id": thread_id,
        "chat_message_id": None,
        "chat_turn_id": None,
        "pipeline_phase": "statement_extraction",
    }
    assert snapshot.to_llm_usage_db_kwargs() == {
        **snapshot.to_event_db_kwargs(),
        "llm_call_id": "llm-1",
    }
    assert snapshot.to_logger_extra() == {
        "request_id": "req-1",
        "document_id": document_id,
        "project_id": project_id,
        "thread_id": thread_id,
        "pipeline_phase": "statement_extraction",
        "llm_call_id": "llm-1",
    }
    assert snapshot.to_payload_fields(
        allowed_fields=("request_id", "parent_request_id", "llm_call_id")
    ) == {"request_id": "req-1", "llm_call_id": "llm-1"}


def test_correlation_snapshot_rejects_unknown_and_invalid_values() -> None:
    with pytest.raises(KeyError, match="ignored"):
        CorrelationSnapshot.from_mapping({"ignored": "value"})

    with pytest.raises(TypeError, match="document_id"):
        CorrelationSnapshot(document_id="not-a-uuid")  # type: ignore[arg-type]

    snapshot = CorrelationSnapshot()
    with pytest.raises(TypeError, match="project_id"):
        snapshot.merge(project_id="not-a-uuid")


@pytest.mark.parametrize(
    "field_name",
    (
        "request_id",
        "parent_request_id",
        "celery_task_id",
        "pipeline_phase",
        "llm_call_id",
    ),
)
@pytest.mark.parametrize("value", ("", "   "))
def test_correlation_snapshot_rejects_blank_string_fields(
    field_name: str,
    value: str,
) -> None:
    with pytest.raises(ValueError, match=field_name):
        CorrelationSnapshot.from_mapping({field_name: value})

    snapshot = CorrelationSnapshot()
    with pytest.raises(ValueError, match=field_name):
        snapshot.merge(**{field_name: value})


@pytest.mark.parametrize(
    "field_name",
    (
        "document_id",
        "project_id",
        "thread_id",
        "chat_message_id",
        "chat_turn_id",
    ),
)
@pytest.mark.parametrize("value", ("not-a-uuid", {}, [], object()))
def test_correlation_snapshot_rejects_unparsed_uuid_fields(
    field_name: str,
    value: object,
) -> None:
    with pytest.raises(TypeError, match=field_name):
        CorrelationSnapshot.from_mapping({field_name: value})


def test_correlation_snapshot_has_no_empty_string_serialization_disagreement() -> None:
    with pytest.raises(ValueError, match="request_id"):
        CorrelationSnapshot(request_id="")

    snapshot = CorrelationSnapshot(request_id="req-consistent")
    assert snapshot.to_event_db_kwargs()["request_id"] == "req-consistent"
    assert snapshot.to_logger_extra()["request_id"] == "req-consistent"
    assert snapshot.to_payload_fields()["request_id"] == "req-consistent"


@pytest.mark.parametrize(
    "field_name",
    (
        "input_tokens",
        "cached_input_tokens",
        "output_tokens",
        "reasoning_tokens",
        "total_tokens",
    ),
)
@pytest.mark.parametrize("value", (-1, True, False, 1.2, "1"))
def test_llm_usage_record_rejects_invalid_token_counts(
    field_name: str,
    value: object,
) -> None:
    with pytest.raises((TypeError, ValueError), match=field_name):
        LlmUsageMetrics(**{field_name: value})


@pytest.mark.parametrize("value", (-1, True, False, 1.2, "1"))
def test_llm_usage_record_rejects_invalid_duration_ms(value: object) -> None:
    with pytest.raises((TypeError, ValueError), match="duration_ms"):
        LlmUsageMetrics(duration_ms=value)


@pytest.mark.parametrize("value", (Decimal("-0.01"), -1, "-0.01"))
def test_llm_usage_record_rejects_negative_cost(value: object) -> None:
    with pytest.raises(ValueError, match="cost_usd"):
        LlmUsageMetrics(cost_usd=value)


@pytest.mark.parametrize("currency", ("usd1", "US", "", "EUR"))
def test_llm_usage_record_rejects_invalid_currency(currency: str) -> None:
    with pytest.raises(ValueError, match="currency"):
        LlmUsageMetrics(cost_usd=Decimal("0.01"), currency=currency)


def test_llm_usage_record_normalizes_cost_currency_and_derived_total() -> None:
    metrics = LlmUsageMetrics(
        input_tokens=10,
        output_tokens=6,
        cost_usd="0.0012",
        currency="usd",
    )

    record = _llm_usage_record(metrics=metrics)
    assert record.total_tokens == 16
    assert record.metrics.total_tokens == 16
    assert record.cost_usd == Decimal("0.0012")
    assert record.metrics.cost_usd == Decimal("0.0012")
    assert record.currency == "USD"
    assert record.metrics.currency == "USD"


def test_llm_usage_record_rejects_total_less_than_input_output_components() -> None:
    with pytest.raises(ValueError, match="total_tokens"):
        LlmUsageMetrics(input_tokens=10, output_tokens=6, total_tokens=15)


def test_llm_usage_record_allows_provider_total_with_detail_token_fields() -> None:
    metrics = LlmUsageMetrics(
        input_tokens=10,
        cached_input_tokens=7,
        output_tokens=6,
        reasoning_tokens=5,
        total_tokens=16,
    )
    record = _llm_usage_record(metrics=metrics)

    assert record.total_tokens == 16
    assert record.metrics.cached_input_tokens == 7
    assert record.metrics.reasoning_tokens == 5


async def test_observability_service_persists_typed_event_record_with_redaction(
    session_factory,
) -> None:
    service = ObservabilityService(session_factory, Settings(_env_file=None))
    document_id = uuid4()

    await service.record_event_record(
        ObservabilityEventRecord(
            event_type="typed.event",
            message="Typed event failed with Bearer event-secret-token",
            level="warning",
            logger_name="tests.observability",
            correlation=CorrelationSnapshot(
                request_id="req_typed_event",
                document_id=document_id,
                pipeline_phase="statement_extraction",
            ),
            status="failed",
            duration_ms=42,
            error_type='ProviderAuthError {"Authorization": "Basic secret=="}',
            error_message="api_key=event-error-secret",
            payload_json={
                "stage": "typed",
                "headers": {"Authorization": "Bearer payload-secret"},
            },
        )
    )

    async with session_factory() as session:
        event = (
            await session.scalars(
                select(ObservabilityEvent).where(
                    ObservabilityEvent.request_id == "req_typed_event"
                )
            )
        ).one()

    assert event.event_type == "typed.event"
    assert event.document_id == document_id
    assert event.pipeline_phase == "statement_extraction"
    assert event.status == "failed"
    assert event.duration_ms == 42
    serialized = str(
        {
            "message": event.message,
            "error_type": event.error_type,
            "error_message": event.error_message,
            "payload_json": event.payload_json,
        }
    )
    assert "event-secret-token" not in serialized
    assert "secret==" not in serialized
    assert "event-error-secret" not in serialized
    assert "payload-secret" not in serialized
    assert event.payload_json == {
        "stage": "typed",
        "headers": {"Authorization": "[redacted]"},
    }


async def test_observability_service_persists_typed_llm_usage_record_with_redaction(
    session_factory,
) -> None:
    service = ObservabilityService(session_factory, Settings(_env_file=None))
    document_id = uuid4()

    await service.record_llm_usage_record(
        LlmUsageRecord(
            operation="statement_extraction api_key=operation-secret",
            success=False,
            correlation=CorrelationSnapshot(
                request_id="req_typed_llm",
                document_id=document_id,
                pipeline_phase="statement_extraction",
                llm_call_id="llm_typed",
            ),
            metrics=LlmUsageMetrics(
                input_tokens=10,
                output_tokens=6,
                total_tokens=16,
                cost_usd=Decimal("0.00000001"),
                currency="usd",
            ),
            provider="openrouter api_key=provider-secret",
            model="provider/model sk-modelsecret1234",
            cost_source='headers={"apiToken":"cost-secret"} total_tokens=16',
            error_message="Authorization: Bearer llm-error-secret",
            raw_usage_json={"prompt_tokens": 10, "total_tokens": 16},
            raw_response_metadata_json={"api_key": "raw-response-secret"},
            observability_metadata_json={
                "chunk": {"chunk_id": "chunk_001"},
                "authorization": "Bearer metadata-secret",
            },
        )
    )

    async with session_factory() as session:
        event = (
            await session.scalars(
                select(LlmUsageEvent).where(LlmUsageEvent.request_id == "req_typed_llm")
            )
        ).one()

    assert event.document_id == document_id
    assert event.pipeline_phase == "statement_extraction"
    assert event.llm_call_id == "llm_typed"
    assert event.input_tokens == 10
    assert event.output_tokens == 6
    assert event.total_tokens == 16
    assert event.cost_usd == Decimal("0.00000001")
    assert event.currency == "USD"
    assert event.raw_usage_json == {"prompt_tokens": 10, "total_tokens": 16}
    serialized = str(
        {
            "operation": event.operation,
            "provider": event.provider,
            "model": event.model,
            "cost_source": event.cost_source,
            "error_message": event.error_message,
            "raw_response_metadata_json": event.raw_response_metadata_json,
            "observability_metadata_json": event.observability_metadata_json,
        }
    )
    assert "operation-secret" not in serialized
    assert "provider-secret" not in serialized
    assert "modelsecret1234" not in serialized
    assert "cost-secret" not in serialized
    assert "llm-error-secret" not in serialized
    assert "raw-response-secret" not in serialized
    assert "metadata-secret" not in serialized
    assert event.observability_metadata_json["chunk"] == {"chunk_id": "chunk_001"}


async def test_observability_service_respects_db_logging_disabled(
    session_factory,
) -> None:
    service = ObservabilityService(
        session_factory,
        Settings(_env_file=None, db_logging_enabled=False),
    )

    await service.record_event_record(
        _event_record(
            event_type="disabled",
            message="Ignored.",
            correlation=CorrelationSnapshot(),
        )
    )

    async with session_factory() as session:
        events = (await session.scalars(select(ObservabilityEvent))).all()

    assert events == []
