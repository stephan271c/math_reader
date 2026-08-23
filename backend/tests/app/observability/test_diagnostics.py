from __future__ import annotations

import asyncio
import logging
from typing import Any
from uuid import uuid4

from app.observability.contracts import CorrelationSnapshot, DiagnosticEvent
import app.observability.diagnostics as diagnostics
from app.observability.diagnostics import DiagnosticRecorder
from app.observability.metrics import MetricSample
from tests.app.observability.logging_helpers import capture_app_logger


class RecordingMetrics:
    def __init__(self) -> None:
        self.samples: list[MetricSample] = []

    def emit(self, sample: MetricSample) -> None:
        self.samples.append(sample)


def _event(**overrides: Any) -> DiagnosticEvent:
    values: dict[str, Any] = {
        "event_name": "document_pipeline.ocr.parse.completed",
        "message": "secret prompt that must not be logged",
        "correlation": CorrelationSnapshot(
            request_id="req_diagnostic",
            document_id=uuid4(),
            pipeline_phase="ocr",
        ),
        "status": "completed",
        "duration_ms": 17,
        "error_message": "provider payload must not be logged",
        "fields": {
            "page_count": 3,
            "document_text": "private document text",
            "api_key": "secret-token",
        },
    }
    values.update(overrides)
    return DiagnosticEvent(**values)


async def test_diagnostic_intent_emits_safe_log_and_low_cardinality_metrics(
    caplog,
) -> None:
    metrics = RecordingMetrics()

    with capture_app_logger(caplog, logging.INFO, diagnostics.logger.name):
        await DiagnosticRecorder(metrics).record(_event())

    log = next(record.getMessage() for record in caplog.records)
    assert '"event":"document_pipeline.ocr.parse.completed"' in log
    assert '"outcome":"completed"' in log
    assert '"duration_ms":17' in log
    assert '"request_id":"req_diagnostic"' in log
    assert "secret prompt" not in log
    assert "provider payload" not in log
    assert "private document text" not in log
    assert "secret-token" not in log

    assert [sample.name for sample in metrics.samples] == [
        "math_reader_operations_total",
        "math_reader_operation_duration_ms",
    ]
    for sample in metrics.samples:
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


async def test_pipeline_progress_uses_completed_total_histograms() -> None:
    metrics = RecordingMetrics()
    recorder = DiagnosticRecorder(metrics)

    await recorder.record_pipeline_progress(phase="embedding", completed=2, total=5)
    await recorder.record_pipeline_progress(phase="embedding", completed=5, total=5)

    assert [
        (sample.kind, sample.value, sample.labels) for sample in metrics.samples
    ] == [
        ("histogram", 2, {"phase": "embedding", "measure": "completed"}),
        ("histogram", 5, {"phase": "embedding", "measure": "total"}),
        ("histogram", 5, {"phase": "embedding", "measure": "completed"}),
        ("histogram", 5, {"phase": "embedding", "measure": "total"}),
    ]


async def test_concurrent_documents_emit_independent_aggregate_progress_observations() -> (
    None
):
    metrics = RecordingMetrics()
    recorders = (DiagnosticRecorder(metrics), DiagnosticRecorder(metrics))

    await asyncio.gather(
        recorders[0].record_pipeline_progress(
            phase="statement_extraction", completed=1, total=4
        ),
        recorders[1].record_pipeline_progress(
            phase="statement_extraction", completed=3, total=7
        ),
    )

    assert all(sample.kind == "histogram" for sample in metrics.samples)
    assert [(sample.labels["measure"], sample.value) for sample in metrics.samples] == [
        ("completed", 1),
        ("total", 4),
        ("completed", 3),
        ("total", 7),
    ]
    assert all(
        sample.labels["phase"] == "statement_extraction" for sample in metrics.samples
    )
    assert all("document_id" not in sample.labels for sample in metrics.samples)


async def test_telemetry_sink_failure_is_best_effort(caplog) -> None:
    class BrokenMetrics:
        def emit(self, sample: MetricSample) -> None:
            del sample
            raise RuntimeError("metrics unavailable")

    with capture_app_logger(caplog, logging.WARNING, diagnostics.logger.name):
        await DiagnosticRecorder(BrokenMetrics()).record(_event())

    assert any(
        record.getMessage().startswith("Failed to emit diagnostic metrics")
        for record in caplog.records
    )
