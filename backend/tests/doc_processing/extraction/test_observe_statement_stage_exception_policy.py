from __future__ import annotations

from dataclasses import asdict

import pytest

from doc_processing.extraction.observability import (
    StatementPipelineTelemetryRecord,
    StatementTelemetryStage,
    StatementTelemetryStatus,
    observe_statement_stage,
)


class _RecordingObserver:
    def __init__(self) -> None:
        self.events: list[dict[str, object]] = []

    async def record(self, record: StatementPipelineTelemetryRecord):
        self.events.append(asdict(record))


class _FailingObserver:
    async def record(self, _record: StatementPipelineTelemetryRecord) -> None:
        raise TypeError("bad telemetry contract")


async def test_observe_statement_stage_operation_failure_records_failed_event() -> None:
    observer = _RecordingObserver()
    original_error = RuntimeError("operation failed")
    payload = {"chunk_id": "chunk_001"}

    def operation() -> str:
        raise original_error

    with pytest.raises(RuntimeError) as exc_info:
        await observe_statement_stage(
            observer,
            stage=StatementTelemetryStage.EXTRACTION_PIPELINE,
            fields=payload,
            operation=operation,
            emit_started=False,
        )

    assert exc_info.value is original_error
    assert len(observer.events) == 1
    failed_event = observer.events[0]
    assert failed_event["stage"] == StatementTelemetryStage.EXTRACTION_PIPELINE
    assert failed_event["status"] == StatementTelemetryStatus.FAILED
    assert failed_event["level"] == "error"
    assert failed_event["error_type"] == "RuntimeError"
    # Framework-neutral callbacks no longer carry exception text.
    assert failed_event["error_message"] is None
    assert failed_event["fields"] == payload
    assert isinstance(failed_event["duration_ms"], int)


async def test_observe_statement_stage_failed_observer_failure_keeps_operation_error() -> (
    None
):
    original_error = RuntimeError("operation failed")

    def operation() -> str:
        raise original_error

    with pytest.raises(RuntimeError) as exc_info:
        await observe_statement_stage(
            _FailingObserver(),
            stage=StatementTelemetryStage.EXTRACTION_PIPELINE,
            fields={"chunk_id": "chunk_001"},
            operation=operation,
            emit_started=False,
        )

    assert exc_info.value is original_error
    notes = getattr(exc_info.value, "__notes__", [])
    assert notes == [
        "Statement telemetry failed while recording failed stage: "
        "TypeError: bad telemetry contract"
    ]


async def test_observe_statement_stage_started_observer_failure_skips_operation() -> (
    None
):
    operation_called = False

    def operation() -> str:
        nonlocal operation_called
        operation_called = True
        return "done"

    with pytest.raises(TypeError, match="bad telemetry contract"):
        await observe_statement_stage(
            _FailingObserver(),
            stage=StatementTelemetryStage.EXTRACTION_PIPELINE,
            fields={"chunk_id": "chunk_001"},
            operation=operation,
            emit_started=True,
        )

    assert operation_called is False


async def test_observe_statement_stage_completed_observer_failure_propagates() -> None:
    operation_called = False

    def operation() -> str:
        nonlocal operation_called
        operation_called = True
        return "done"

    with pytest.raises(TypeError, match="bad telemetry contract"):
        await observe_statement_stage(
            _FailingObserver(),
            stage=StatementTelemetryStage.EXTRACTION_PIPELINE,
            fields={"chunk_id": "chunk_001"},
            operation=operation,
            emit_started=False,
        )

    assert operation_called is True
