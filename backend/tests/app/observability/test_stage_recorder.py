from __future__ import annotations

from typing import Any
from uuid import uuid4

import pytest
from sqlalchemy import select
from sqlalchemy.exc import OperationalError

from app.core.config import PipelineDiagnosticDetail, Settings
from app.observability.contracts import CorrelationSnapshot, DiagnosticFields
from app.observability.diagnostics import DiagnosticRecorder
from app.observability.models import ObservabilityEvent
from app.observability.stage_recorder import (
    ObservedStageExceptionStatus,
    PipelineStageRecorder,
    run_observed_stage,
)


def _recorder(session_factory, *, settings: Settings | None = None):
    document_id = uuid4()
    resolved_settings = settings or Settings(_env_file=None)
    return PipelineStageRecorder(
        DiagnosticRecorder(
            session_factory,
            resolved_settings,
        ),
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


async def test_stage_recorder_logs_and_persists_canonical_stage_event(
    session_factory,
) -> None:
    recorder = _recorder(
        session_factory,
        settings=Settings(
            _env_file=None,
            diagnostic_event_persistence_enabled=True,
        ),
    )

    await recorder.record(
        stage="parse",
        status="completed",
        message="OCR parse completed.",
        duration_ms=8,
        fields={"page_count": 2},
    )

    async with session_factory() as session:
        row = (
            await session.scalars(
                select(ObservabilityEvent).where(
                    ObservabilityEvent.event_type
                    == "document_pipeline.ocr.parse.completed"
                )
            )
        ).one()
    assert row.status == "completed"
    assert row.duration_ms == 8
    assert row.payload_json == {
        "stage": "parse",
        "provider": "test",
        "page_count": 2,
    }
    assert row.correlation_json["request_id"] == "req_stage"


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
async def test_stage_recorder_rejects_reserved_fields(
    session_factory,
    fields: DiagnosticFields,
) -> None:
    with pytest.raises(ValueError, match="reserved field"):
        await _recorder(session_factory).record(
            stage="parse",
            status="completed",
            message="invalid",
            fields=fields,
        )


async def test_database_failure_cannot_replace_stage_operation_failure() -> None:
    class BrokenSessionFactory:
        def __call__(self):
            raise OperationalError("connect", {}, RuntimeError("unavailable"))

    expected = RuntimeError("operation failed")

    async def operation() -> None:
        raise expected

    recorder = _recorder(
        BrokenSessionFactory(),
        settings=Settings(
            _env_file=None,
            diagnostic_event_persistence_enabled=True,
        ),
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
