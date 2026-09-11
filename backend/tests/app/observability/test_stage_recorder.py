from __future__ import annotations

import json
import logging
from typing import Any
from uuid import uuid4

import pytest

from app.core.config import PipelineDiagnosticDetail, Settings
from app.observability.contracts import CorrelationSnapshot
from app.observability.diagnostics import DiagnosticRecorder
import app.observability.diagnostics as diagnostics
from app.observability.stage_recorder import (
    ObservedStageExceptionStatus,
    PipelineStageRecorder,
    run_observed_stage,
)
from tests.app.observability.logging_helpers import capture_app_logger


def _recorder(*, settings: Settings | None = None) -> PipelineStageRecorder:
    document_id = uuid4()
    resolved_settings = settings or Settings(_env_file=None)
    return PipelineStageRecorder(
        DiagnosticRecorder(),
        detail=resolved_settings.pipeline_diagnostic_detail,
        document_id=document_id,
        correlation=CorrelationSnapshot(request_id="req_stage"),
        pipeline_phase="ocr",
        event_name_prefix="document_pipeline.ocr",
    )


async def test_stage_recorder_emits_one_canonical_event(caplog) -> None:
    recorder = _recorder()
    with capture_app_logger(caplog, logging.INFO, "app"):
        await recorder.record(stage="parse", status="completed", duration_ms=8)

    [record] = caplog.records
    assert json.loads(record.getMessage().removeprefix("diagnostic=")) == {
        "event": "document_pipeline.ocr.parse.completed",
        "outcome": "completed",
        "duration_ms": 8,
        "correlation": {
            "request_id": "req_stage",
            "document_id": str(recorder.document_id),
            "pipeline_phase": "ocr",
        },
    }


async def test_stage_recorder_off_still_validates_trusted_event_vocabulary() -> None:
    recorder = _recorder(
        settings=Settings(
            _env_file=None,
            pipeline_diagnostic_detail=PipelineDiagnosticDetail.OFF,
        )
    )
    with pytest.raises(ValueError, match="stage"):
        await recorder.record(stage="bad stage", status="completed")


def test_invalid_trusted_recorder_configuration_fails_directly() -> None:
    with pytest.raises(ValueError, match="event_name_prefix"):
        PipelineStageRecorder(
            DiagnosticRecorder(),
            detail=PipelineDiagnosticDetail.STANDARD,
            document_id=uuid4(),
            correlation=CorrelationSnapshot(),
            pipeline_phase="ocr",
            event_name_prefix="private prefix with spaces",
        )


@pytest.mark.parametrize(
    "invalid_config",
    [
        {"stage": "bad stage"},
        {"completed_status": "bad status"},
        {"started_status": "bad status"},
    ],
)
@pytest.mark.parametrize(
    "detail",
    [PipelineDiagnosticDetail.OFF, PipelineDiagnosticDetail.STANDARD],
)
async def test_invalid_stage_configuration_fails_before_domain_operation(
    invalid_config: dict[str, str],
    detail: PipelineDiagnosticDetail,
) -> None:
    operation_called = False
    config = {
        "stage": "parse",
        "completed_status": "completed",
        "started_status": "started",
    }
    config.update(invalid_config)

    def operation() -> int:
        nonlocal operation_called
        operation_called = True
        return 42

    with pytest.raises(ValueError):
        await run_observed_stage(
            recorder=_recorder(
                settings=Settings(_env_file=None, pipeline_diagnostic_detail=detail)
            ),
            operation=operation,
            **config,  # type: ignore[arg-type]
        )

    assert operation_called is False


@pytest.mark.parametrize(
    "policy_kwargs",
    [
        {"exception_type": "RuntimeError", "status": "skipped"},
        {"exception_type": RuntimeError, "status": "bad status"},
        {"exception_type": RuntimeError, "status": "skipped", "level": "fatal"},
    ],
)
def test_invalid_exception_policy_fails_when_configured(
    policy_kwargs: dict[str, object],
) -> None:
    with pytest.raises((TypeError, ValueError)):
        ObservedStageExceptionStatus(**policy_kwargs)  # type: ignore[arg-type]


async def test_invalid_exception_policy_fails_before_off_detail_gate() -> None:
    operation_called = False

    def operation() -> int:
        nonlocal operation_called
        operation_called = True
        return 42

    with pytest.raises(TypeError, match="exception_statuses"):
        await run_observed_stage(
            recorder=_recorder(
                settings=Settings(
                    _env_file=None,
                    pipeline_diagnostic_detail=PipelineDiagnosticDetail.OFF,
                )
            ),
            stage="parse",
            operation=operation,
            exception_statuses=(object(),),  # type: ignore[arg-type]
        )

    assert operation_called is False


async def test_invalid_error_type_vocabulary_cannot_replace_domain_exception() -> None:
    unusual_error_type = type("provider error detail", (Exception,), {})
    expected = unusual_error_type("provider-owned failure detail")

    def operation() -> None:
        raise expected

    with pytest.raises(unusual_error_type) as exc_info:
        await run_observed_stage(
            recorder=_recorder(),
            stage="parse",
            operation=operation,
        )

    assert exc_info.value is expected


async def test_log_failure_cannot_replace_stage_operation_failure(
    monkeypatch,
) -> None:
    def broken_log(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("logging unavailable")

    monkeypatch.setattr(diagnostics.logger, "log", broken_log)
    expected = RuntimeError("operation failed")

    async def operation() -> None:
        raise expected

    with pytest.raises(RuntimeError) as exc_info:
        await run_observed_stage(
            recorder=_recorder(),
            stage="parse",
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
        operation=lambda: 42,
    )

    assert result == 42
    assert [call["status"] for call in recorder.calls] == ["started", "completed"]
    assert set(recorder.calls[-1]) == {"stage", "status", "duration_ms"}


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
            operation=operation,
            exception_statuses=(
                ObservedStageExceptionStatus(
                    exception_type=ExpectedSkip,
                    status="skipped",
                ),
            ),
        )
    assert exc_info.value is expected
    assert [call["status"] for call in recorder.calls] == ["started", "skipped"]


async def test_run_observed_stage_keeps_failure_text_out_of_event() -> None:
    recorder = _CallRecorder()
    expected = RuntimeError("provider-owned failure detail")

    def operation() -> None:
        raise expected

    with pytest.raises(RuntimeError) as exc_info:
        await run_observed_stage(
            recorder=recorder,  # type: ignore[arg-type]
            stage="parse",
            operation=operation,
        )

    assert exc_info.value is expected
    failed = recorder.calls[-1]
    assert failed["status"] == "failed"
    assert failed["error_type"] == "RuntimeError"
    assert failed["exception"] is expected
    assert failed["failure_stage"] == "parse"
    assert failed["failure_code"] == "unexpected_exception"
    assert "error_message" not in failed
