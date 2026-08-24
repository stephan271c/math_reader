from __future__ import annotations

from dataclasses import fields
import logging
from typing import Any
from uuid import uuid4

from app.observability.contracts import CorrelationSnapshot, DiagnosticEvent
import app.observability.diagnostics as diagnostics
from app.observability.diagnostics import DiagnosticRecorder
from app.observability.metrics import MetricSample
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


async def test_diagnostic_intent_emits_safe_log_and_low_cardinality_metrics(
    caplog, monkeypatch
) -> None:
    samples: list[MetricSample] = []
    monkeypatch.setattr(diagnostics, "emit_metric", samples.append)

    with capture_app_logger(caplog, logging.INFO, diagnostics.logger.name):
        await DiagnosticRecorder().record(_event())

    log = next(record.getMessage() for record in caplog.records)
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

    assert [sample.name for sample in samples] == [
        "math_reader_operations_total",
        "math_reader_operation_duration_ms",
    ]
    for sample in samples:
        assert sample.labels["operation"] == ("document_pipeline.ocr.parse.completed")
        assert sample.labels["outcome"] == "completed"
        assert not {
            "request_id",
            "document_id",
            "project_id",
            "thread_id",
            "message_id",
            "url",
            "prompt",
            "exception",
        }.intersection(sample.labels)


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
    }


async def test_telemetry_sink_failure_is_best_effort(caplog, monkeypatch) -> None:
    def broken_metric(_sample: MetricSample) -> None:
        raise RuntimeError("metrics unavailable")

    monkeypatch.setattr(diagnostics, "emit_metric", broken_metric)
    with capture_app_logger(caplog, logging.WARNING, diagnostics.logger.name):
        await DiagnosticRecorder().record(_event())

    assert any(
        record.getMessage().startswith("Failed to emit diagnostic for")
        for record in caplog.records
    )


def _event_kwargs() -> dict[str, object]:
    event = _event()
    return {
        "event_name": event.event_name,
        "correlation": event.correlation,
        "level": event.level,
        "status": event.status,
        "duration_ms": event.duration_ms,
        "error_type": event.error_type,
    }


def _diagnostic_payload(message: str) -> dict[str, object]:
    import json

    return json.loads(message.removeprefix("diagnostic="))
