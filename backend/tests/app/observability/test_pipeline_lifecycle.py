from __future__ import annotations

from types import SimpleNamespace
import logging
from uuid import uuid4

import pytest

from app.core.config import PipelineDiagnosticDetail, Settings
from app.document_pipeline.publication import (
    EnqueuedPipelineTask,
    PARENT_REQUEST_ID_HEADER,
)
from app.observability.contracts import CorrelationSnapshot
import app.observability.pipeline as pipeline
from app.observability.pipeline import PipelineTaskOutcome, run_pipeline_task_lifecycle
from tests.app.observability.pipeline_helpers import _request


def test_celery_request_metadata_is_bounded_and_typed() -> None:
    request = SimpleNamespace(id="task-id")
    assert pipeline.celery_task_id(request) == "task-id"
    with pytest.raises(TypeError, match="Celery task id"):
        pipeline.celery_task_id(SimpleNamespace(id=123))


def test_parent_request_id_is_best_effort() -> None:
    assert (
        pipeline.celery_parent_request_id(
            SimpleNamespace(headers={PARENT_REQUEST_ID_HEADER: "req_parent"})
        )
        == "req_parent"
    )
    assert pipeline.celery_parent_request_id(SimpleNamespace(headers=[])) is None


async def test_malformed_parent_headers_do_not_block_domain_operation() -> None:
    correlations: list[CorrelationSnapshot] = []

    async def operation(correlation: CorrelationSnapshot) -> PipelineTaskOutcome:
        correlations.append(correlation)
        return PipelineTaskOutcome.COMPLETED

    outcome = await run_pipeline_task_lifecycle(
        document_id=uuid4(),
        pipeline_phase="ocr",
        celery_request=SimpleNamespace(id="task-id", retries=0, headers=[]),
        operation=operation,
        settings=Settings(
            _env_file=None,
            pipeline_diagnostic_detail=PipelineDiagnosticDetail.OFF,
        ),
    )

    assert outcome is PipelineTaskOutcome.COMPLETED
    assert correlations[0].parent_request_id is None


async def test_standard_lifecycle_emits_only_terminal_outcome(monkeypatch) -> None:
    calls: list[dict[str, object]] = []

    async def capture(**kwargs) -> None:
        calls.append(kwargs)

    monkeypatch.setattr(pipeline, "record_pipeline_lifecycle_event", capture)
    document_id = uuid4()
    captured: list[CorrelationSnapshot] = []

    async def operation(correlation: CorrelationSnapshot) -> PipelineTaskOutcome:
        captured.append(correlation)
        return PipelineTaskOutcome.COMPLETED

    outcome = await run_pipeline_task_lifecycle(
        document_id=document_id,
        pipeline_phase="ocr",
        celery_request=_request(
            task_id="task-id", retries=2, parent_request_id="req_parent"
        ),
        operation=operation,
        settings=Settings(_env_file=None),
    )

    assert outcome is PipelineTaskOutcome.COMPLETED
    assert [call["status"] for call in calls] == ["completed"]
    assert captured == [
        CorrelationSnapshot(
            document_id=document_id,
            celery_task_id="task-id",
            parent_request_id="req_parent",
            pipeline_phase="ocr",
        )
    ]


async def test_verbose_lifecycle_emits_started_and_completed(monkeypatch) -> None:
    statuses: list[str] = []

    async def capture(**kwargs) -> None:
        statuses.append(kwargs["status"])

    monkeypatch.setattr(pipeline, "record_pipeline_lifecycle_event", capture)

    async def operation(_correlation: CorrelationSnapshot) -> PipelineTaskOutcome:
        return PipelineTaskOutcome.COMPLETED

    await run_pipeline_task_lifecycle(
        document_id=uuid4(),
        pipeline_phase="rag",
        celery_request=_request(task_id="task-id", retries=0, parent_request_id=None),
        operation=operation,
        settings=Settings(
            _env_file=None,
            pipeline_diagnostic_detail=PipelineDiagnosticDetail.VERBOSE,
        ),
    )

    assert statuses == ["started", "completed"]


async def test_lifecycle_failure_is_observed_and_original_exception_propagates(
    monkeypatch,
) -> None:
    calls: list[dict[str, object]] = []

    async def capture(**kwargs) -> None:
        calls.append(kwargs)

    monkeypatch.setattr(pipeline, "record_pipeline_lifecycle_event", capture)
    expected = RuntimeError("provider-owned detail")

    async def operation(_correlation: CorrelationSnapshot) -> PipelineTaskOutcome:
        raise expected

    with pytest.raises(RuntimeError) as raised:
        await run_pipeline_task_lifecycle(
            document_id=uuid4(),
            pipeline_phase="rag",
            celery_request=_request(
                task_id="task-id", retries=1, parent_request_id=None
            ),
            operation=operation,
            settings=Settings(_env_file=None),
        )

    assert raised.value is expected
    assert [call["status"] for call in calls] == ["failed"]
    assert calls[0]["error_type"] == "RuntimeError"
    assert calls[0]["exception"] is expected
    assert calls[0]["failure_stage"] == "rag"
    assert calls[0]["failure_code"] == "unexpected_exception"


@pytest.mark.parametrize(
    "outcome",
    (
        PipelineTaskOutcome.SKIPPED,
        PipelineTaskOutcome.SKIPPED_STALE_GENERATION,
        PipelineTaskOutcome.REJECTED_MISSING_GENERATION,
    ),
)
async def test_lifecycle_preserves_typed_non_success_outcomes(
    monkeypatch, outcome: PipelineTaskOutcome
) -> None:
    statuses: list[str] = []

    async def capture(**kwargs) -> None:
        statuses.append(kwargs["status"])

    monkeypatch.setattr(pipeline, "record_pipeline_lifecycle_event", capture)

    async def operation(_correlation: CorrelationSnapshot) -> PipelineTaskOutcome:
        return outcome

    result = await run_pipeline_task_lifecycle(
        document_id=uuid4(),
        pipeline_phase="rag",
        celery_request=_request(task_id="task-id", retries=0, parent_request_id=None),
        operation=operation,
        settings=Settings(_env_file=None),
    )

    assert result is outcome
    assert statuses == [outcome.value]


async def test_invalid_lifecycle_outcome_is_observed_and_rejected(monkeypatch) -> None:
    calls: list[dict[str, object]] = []

    async def capture(**kwargs) -> None:
        calls.append(kwargs)

    monkeypatch.setattr(pipeline, "record_pipeline_lifecycle_event", capture)

    async def operation(_correlation: CorrelationSnapshot):
        return "completed"

    with pytest.raises(TypeError, match="PipelineTaskOutcome"):
        await run_pipeline_task_lifecycle(
            document_id=uuid4(),
            pipeline_phase="rag",
            celery_request=_request(
                task_id="task-id", retries=0, parent_request_id=None
            ),
            operation=operation,
            settings=Settings(_env_file=None),
        )

    assert [call["status"] for call in calls] == ["failed"]
    assert calls[0]["error_type"] == "TypeError"


async def test_off_lifecycle_runs_without_diagnostic_attempt(monkeypatch) -> None:
    async def unexpected(**_kwargs) -> None:
        raise AssertionError("diagnostic must not be attempted")

    monkeypatch.setattr(pipeline, "record_pipeline_lifecycle_event", unexpected)

    async def operation(_correlation: CorrelationSnapshot) -> PipelineTaskOutcome:
        return PipelineTaskOutcome.SKIPPED

    outcome = await run_pipeline_task_lifecycle(
        document_id=uuid4(),
        pipeline_phase="ocr",
        celery_request=_request(task_id="task-id", retries=0, parent_request_id=None),
        operation=operation,
        settings=Settings(
            _env_file=None,
            pipeline_diagnostic_detail=PipelineDiagnosticDetail.OFF,
        ),
    )
    assert outcome is PipelineTaskOutcome.SKIPPED


async def test_off_lifecycle_failure_log_is_safe_and_preserves_exception(
    caplog,
) -> None:
    expected = RuntimeError("internal worker defect")

    async def operation(_correlation: CorrelationSnapshot) -> PipelineTaskOutcome:
        raise expected

    caplog.set_level(logging.ERROR, logger="app.observability.pipeline")
    with pytest.raises(RuntimeError) as raised:
        await run_pipeline_task_lifecycle(
            document_id=uuid4(),
            pipeline_phase="ocr",
            celery_request=_request(
                task_id="task-id", retries=0, parent_request_id=None
            ),
            operation=operation,
            settings=Settings(
                _env_file=None,
                pipeline_diagnostic_detail=PipelineDiagnosticDetail.OFF,
            ),
        )

    assert raised.value is expected
    record = next(
        record
        for record in caplog.records
        if record.name == "app.observability.pipeline"
    )
    assert record.exc_info is not None
    assert record.exc_info[1] is expected
    assert "error_type=RuntimeError" in record.getMessage()
    assert "failure_stage=ocr" in record.getMessage()
    assert "failure_code=unexpected_exception" in record.getMessage()


async def test_off_lifecycle_logging_failure_preserves_original_exception(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expected = RuntimeError("internal worker defect")

    async def operation(_correlation: CorrelationSnapshot) -> PipelineTaskOutcome:
        raise expected

    def fail_log(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("logging unavailable")

    monkeypatch.setattr(pipeline.logger, "error", fail_log)

    with pytest.raises(RuntimeError) as raised:
        await run_pipeline_task_lifecycle(
            document_id=uuid4(),
            pipeline_phase="ocr",
            celery_request=_request(
                task_id="task-id", retries=0, parent_request_id=None
            ),
            operation=operation,
            settings=Settings(
                _env_file=None,
                pipeline_diagnostic_detail=PipelineDiagnosticDetail.OFF,
            ),
        )

    assert raised.value is expected


async def test_enqueue_event_uses_task_correlation(monkeypatch) -> None:
    records = []

    async def capture(_self, event, **_kwargs) -> None:
        records.append(event)

    monkeypatch.setattr(pipeline.DiagnosticRecorder, "record", capture)
    document_id = uuid4()
    await pipeline.async_record_pipeline_enqueue_event(
        EnqueuedPipelineTask(
            pipeline_phase="ocr",
            document_id=document_id,
            celery_task_id="task-id",
            parent_request_id="req-parent",
        ),
        settings=Settings(_env_file=None),
    )

    assert len(records) == 1
    assert records[0].event_name == "document_pipeline.ocr.enqueued"
    assert records[0].correlation.document_id == document_id
    assert records[0].correlation.celery_task_id == "task-id"
    assert not hasattr(records[0], "fields")


async def test_lifecycle_requires_task_id_before_domain_operation() -> None:
    called = False

    async def operation(_correlation: CorrelationSnapshot) -> PipelineTaskOutcome:
        nonlocal called
        called = True
        return PipelineTaskOutcome.COMPLETED

    with pytest.raises(ValueError, match="Celery request id"):
        await run_pipeline_task_lifecycle(
            document_id=uuid4(),
            pipeline_phase="ocr",
            celery_request=SimpleNamespace(id=None, retries=0, headers={}),
            operation=operation,
            settings=Settings(_env_file=None),
        )
    assert called is False
