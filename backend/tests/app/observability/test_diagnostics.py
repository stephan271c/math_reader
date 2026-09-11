from __future__ import annotations

from dataclasses import fields
import logging
from typing import Any
from uuid import uuid4

from app.observability.contracts import CorrelationSnapshot, DiagnosticEvent
import app.observability.diagnostics as diagnostics
from app.observability.diagnostics import DiagnosticRecorder
from tests.app.observability.logging_helpers import capture_app_logger


def _event(**overrides: Any) -> DiagnosticEvent:
    values: dict[str, Any] = {
        "event_name": "document_pipeline.ocr.parse.completed",
        "correlation": CorrelationSnapshot(
            request_id="req_diagnostic",
            document_id=uuid4(),
            pipeline_phase="ocr",
        ),
        "status": "completed",
        "duration_ms": 17,
    }
    values.update(overrides)
    return DiagnosticEvent(**values)


async def test_diagnostic_intent_emits_one_complete_safe_log(caplog) -> None:
    with capture_app_logger(caplog, logging.INFO, "app"):
        await DiagnosticRecorder().record(_event())

    [record] = caplog.records
    log = record.getMessage()
    assert '"event":"document_pipeline.ocr.parse.completed"' in log
    assert '"outcome":"completed"' in log
    assert '"duration_ms":17' in log
    assert '"request_id":"req_diagnostic"' in log
    assert set(_diagnostic_payload(log)) == {
        "correlation",
        "duration_ms",
        "event",
        "outcome",
    }


async def test_unexpected_diagnostic_logs_traceback_and_bounded_failure_identity(
    caplog,
) -> None:
    observed_failure: RuntimeError | None = None
    try:
        raise RuntimeError("internal diagnostic defect")
    except RuntimeError as failure:
        observed_failure = failure
        event = _event(
            level="error",
            status="failed",
            error_type="RuntimeError",
            failure_stage="agent_chunk_mapping",
            failure_code="unexpected_exception",
        )
        with capture_app_logger(caplog, logging.ERROR, diagnostics.logger.name):
            await DiagnosticRecorder().record(event, exception=failure)

    [record] = caplog.records
    payload = _diagnostic_payload(record.getMessage())
    assert payload["error_type"] == "RuntimeError"
    assert payload["failure_stage"] == "agent_chunk_mapping"
    assert payload["failure_code"] == "unexpected_exception"
    assert record.exc_info is not None
    assert observed_failure is not None
    assert record.exc_info[1] is observed_failure
    assert record.exc_info[2] is observed_failure.__traceback__


def test_diagnostic_contract_rejects_wide_payload_vocabulary() -> None:
    forbidden = {
        "message": "private prompt",
        "error_message": "private provider response",
        "fields": {"api_key": "secret"},
        "payload_json": {"prompt": "private prompt"},
        "provider": "private-provider",
        "model": "private-model",
    }
    for name, value in forbidden.items():
        try:
            DiagnosticEvent(**(_event_kwargs() | {name: value}))
        except TypeError:
            continue
        raise AssertionError(f"DiagnosticEvent unexpectedly accepted {name}")

    assert {field.name for field in fields(DiagnosticEvent)} == {
        "event_name",
        "correlation",
        "level",
        "status",
        "duration_ms",
        "error_type",
        "failure_stage",
        "failure_code",
    }


async def test_telemetry_sink_failure_is_best_effort(caplog, monkeypatch) -> None:
    def broken_log(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("logging unavailable")

    monkeypatch.setattr(diagnostics.logger, "log", broken_log)
    with capture_app_logger(caplog, logging.WARNING, diagnostics.logger.name):
        await DiagnosticRecorder().record(_event())

    assert any(
        record.getMessage().startswith("Failed to emit diagnostic log for")
        for record in caplog.records
    )


async def test_diagnostic_and_fallback_logging_can_fail_without_escaping(
    monkeypatch,
) -> None:
    def fail_sink(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("diagnostic sink unavailable")

    monkeypatch.setattr(diagnostics.logger, "log", fail_sink)
    monkeypatch.setattr(diagnostics.logger, "warning", fail_sink)

    await DiagnosticRecorder().record(_event())


def _event_kwargs() -> dict[str, object]:
    event = _event()
    return {
        "event_name": event.event_name,
        "correlation": event.correlation,
        "level": event.level,
        "status": event.status,
        "duration_ms": event.duration_ms,
        "error_type": event.error_type,
        "failure_stage": event.failure_stage,
        "failure_code": event.failure_code,
    }


def _diagnostic_payload(message: str) -> dict[str, object]:
    import json

    return json.loads(message.removeprefix("diagnostic="))
