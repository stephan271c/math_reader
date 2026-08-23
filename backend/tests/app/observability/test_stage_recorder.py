from __future__ import annotations

from typing import Any
from uuid import uuid4

import pytest
from app.core.config import PipelineDiagnosticDetail, Settings
from app.observability.contracts import CorrelationSnapshot, DiagnosticFields
from app.observability.diagnostics import DiagnosticRecorder
from app.observability.metrics import MetricSample
from app.observability.stage_recorder import (
    ObservedStageExceptionStatus,
    PipelineStageRecorder,
    run_observed_stage,
)


class _RecordingMetrics:
    def __init__(self) -> None:
        self.samples: list[MetricSample] = []

    def emit(self, sample: MetricSample) -> None:
        self.samples.append(sample)


def _recorder(
    session_factory=None,
    *,
    settings: Settings | None = None,
    metrics: _RecordingMetrics | None = None,
):
    del session_factory
    document_id = uuid4()
    resolved_settings = settings or Settings(_env_file=None)
    return PipelineStageRecorder(
        DiagnosticRecorder(metrics or _RecordingMetrics()),
        detail=resolved_settings.pipeline_diagnostic_detail,
        document_id=document_id,
        correlation=CorrelationSnapshot(
            request_id="req_stage",
            document_id=document_id,
        ),
        pipeline_phase="ocr",
        event_name_prefix="document_pipeline.ocr",
        static_fields={"provider": "test"},
    )


async def test_stage_recorder_emits_canonical_stage_metrics() -> None:
    metrics = _RecordingMetrics()
    recorder = _recorder(
        settings=Settings(_env_file=None),
        metrics=metrics,
    )

    await recorder.record(
        stage="parse",
        status="completed",
        message="OCR parse completed.",
        duration_ms=8,
        fields={"page_count": 2},
    )

    assert [sample.name for sample in metrics.samples] == [
        "math_reader_operations_total",
        "math_reader_operation_duration_ms",
    ]

    await recorder.record_progress(completed=2, total=5)
    assert [sample.name for sample in metrics.samples[-2:]] == [
        "math_reader_pipeline_progress_units",
        "math_reader_pipeline_progress_units",
    ]
    assert metrics.samples[-2].kind == "histogram"
    assert metrics.samples[-2].labels == {"phase": "ocr", "measure": "completed"}
    assert metrics.samples[-1].labels == {"phase": "ocr", "measure": "total"}


async def test_stage_recorder_off_returns_before_event_or_session_work() -> None:
    class RejectSessionFactory:
        def __call__(self):
            raise AssertionError("disabled stage must not create a session")

    recorder = _recorder(
        RejectSessionFactory(),
        settings=Settings(
            _env_file=None,
            pipeline_diagnostic_detail=PipelineDiagnosticDetail.OFF,
        ),
    )
    await recorder.record(
        stage="bad stage",
        status="completed",
        message="not selected",
    )


@pytest.mark.parametrize(
    "fields",
    (
        {"stage": "other"},
        {"status": "other"},
        {"duration_ms": 1},
        {"error_type": "Other"},
        {"error_message": "other"},
    ),
)
async def test_stage_recorder_isolates_reserved_fields(
    session_factory,
    fields: DiagnosticFields,
) -> None:
    await _recorder(session_factory).record(
        stage="parse",
        status="completed",
        message="invalid",
        fields=fields,
    )


async def test_metric_failure_cannot_replace_stage_operation_failure() -> None:
    class BrokenMetrics:
        def emit(self, sample: MetricSample) -> None:
            del sample
            raise RuntimeError("metrics unavailable")

    expected = RuntimeError("operation failed")

    async def operation() -> None:
        raise expected

    recorder = _recorder(
        settings=Settings(_env_file=None),
        metrics=BrokenMetrics(),  # type: ignore[arg-type]
    )
    with pytest.raises(RuntimeError) as exc_info:
        await run_observed_stage(
            recorder=recorder,
            stage="parse",
            started_message="OCR parse started.",
            completed_message="OCR parse completed.",
            operation=operation,
        )
    assert exc_info.value is expected


class _CallRecorder:
    detail = PipelineDiagnosticDetail.VERBOSE

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def event_enabled(self, *, status: str) -> bool:
        del status
        return True

    async def record(self, **kwargs: Any) -> None:
        self.calls.append(kwargs)


async def test_run_observed_stage_preserves_success_result_and_events() -> None:
    recorder = _CallRecorder()

    result = await run_observed_stage(
        recorder=recorder,  # type: ignore[arg-type]
        stage="parse",
        started_message="started",
        completed_message="completed",
        operation=lambda: 42,
        completed_fields=lambda value: {"value": value},
    )

    assert result == 42
    assert [call["status"] for call in recorder.calls] == ["started", "completed"]
    assert recorder.calls[-1]["fields"] == {"value": 42}


async def test_run_observed_stage_preserves_exception_status_policy() -> None:
    class ExpectedSkip(Exception):
        pass

    recorder = _CallRecorder()
    expected = ExpectedSkip("not applicable")

    def operation() -> None:
        raise expected

    with pytest.raises(ExpectedSkip) as exc_info:
        await run_observed_stage(
            recorder=recorder,  # type: ignore[arg-type]
            stage="parse",
            started_message="started",
            completed_message="completed",
            operation=operation,
            exception_statuses=(
                ObservedStageExceptionStatus(
                    exception_type=ExpectedSkip,
                    status="skipped",
                    message="skipped",
                ),
            ),
        )
    assert exc_info.value is expected
    assert [call["status"] for call in recorder.calls] == ["started", "skipped"]


async def test_run_observed_stage_keeps_failure_text_in_traceback_only() -> None:
    recorder = _CallRecorder()
    expected = RuntimeError("provider-owned failure detail")

    def operation() -> None:
        raise expected

    with pytest.raises(RuntimeError) as exc_info:
        await run_observed_stage(
            recorder=recorder,  # type: ignore[arg-type]
            stage="parse",
            started_message="started",
            completed_message="completed",
            operation=operation,
        )

    assert exc_info.value is expected
    failed = recorder.calls[-1]
    assert failed["status"] == "failed"
    assert failed["error_type"] == "RuntimeError"
    assert "error_message" not in failed
    assert failed["exception"] is expected


async def test_completed_field_projection_failure_preserves_domain_success() -> None:
    recorder = _CallRecorder()

    def fail_projection(_value: int):
        raise ValueError("private projection failure")

    result = await run_observed_stage(
        recorder=recorder,  # type: ignore[arg-type]
        stage="parse",
        started_message="started",
        completed_message="completed",
        operation=lambda: 42,
        completed_fields=fail_projection,
    )

    assert result == 42
    assert [call["status"] for call in recorder.calls] == ["started"]


async def test_failure_field_projection_preserves_original_exception() -> None:
    class ExpectedSkip(Exception):
        pass

    recorder = _CallRecorder()
    expected = ExpectedSkip("domain failure")

    def operation() -> None:
        raise expected

    def fail_projection(_exc: Exception):
        raise ValueError("private projection failure")

    with pytest.raises(ExpectedSkip) as raised:
        await run_observed_stage(
            recorder=recorder,  # type: ignore[arg-type]
            stage="parse",
            started_message="started",
            completed_message="completed",
            operation=operation,
            exception_statuses=(
                ObservedStageExceptionStatus(
                    exception_type=ExpectedSkip,
                    status="skipped",
                    message="skipped",
                    fields=fail_projection,
                ),
            ),
        )

    assert raised.value is expected
    assert [call["status"] for call in recorder.calls] == ["started"]


async def test_invalid_stage_event_validation_is_best_effort() -> None:
    recorder = _recorder()
    await recorder.record(
        stage="private stage text",
        status="completed",
        message="invalid telemetry only",
    )


async def test_started_event_failure_does_not_prevent_domain_operation() -> None:
    class BrokenRecorder(_CallRecorder):
        async def record(self, **kwargs: Any) -> None:
            del kwargs
            raise ValueError("private telemetry failure")

    called = False

    def operation() -> int:
        nonlocal called
        called = True
        return 42

    result = await run_observed_stage(
        recorder=BrokenRecorder(),  # type: ignore[arg-type]
        stage="parse",
        started_message="started",
        completed_message="completed",
        operation=operation,
    )

    assert called is True
    assert result == 42
