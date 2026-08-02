from __future__ import annotations

import asyncio
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest
from kombu.exceptions import OperationalError as KombuOperationalError
from sqlalchemy import select

from app.core.config import PipelineDiagnosticDetail, Settings
from app.document_pipeline.exceptions import DocumentPipelineDispatchError
import app.document_pipeline.tasks as pipeline_tasks
from app.observability.contracts import CorrelationSnapshot
from app.observability.models import ObservabilityEvent
import app.observability.pipeline as pipeline
from app.observability.pipeline import (
    EnqueuedPipelineTask,
    PARENT_REQUEST_ID_HEADER,
    PipelineTaskOutcome,
    RAG_RUN_TOKEN_HEADER,
    run_pipeline_task_lifecycle,
)
from tests.app.apply_async_capture import ApplyAsyncCapture
from tests.app.observability.pipeline_helpers import _request


def _publisher(session_factory):
    return pipeline_tasks.build_celery_document_pipeline_publisher(
        session_factory,
        pipeline_tasks.settings,
    )


def _persistent_settings(
    detail: PipelineDiagnosticDetail = PipelineDiagnosticDetail.STANDARD,
) -> Settings:
    return Settings(
        _env_file=None,
        pipeline_diagnostic_detail=detail,
        diagnostic_event_persistence_enabled=True,
    )


@pytest.mark.parametrize(
    ("celery_request", "expected_task_id", "expected_retry_attempt"),
    (
        (SimpleNamespace(id=None), None, None),
        (SimpleNamespace(id=""), None, None),
        (SimpleNamespace(id="task-id", retries=0), "task-id", 0),
    ),
)
def test_celery_request_metadata_accepts_optional_task_id_and_retry_attempt(
    celery_request,
    expected_task_id,
    expected_retry_attempt,
) -> None:
    assert pipeline.celery_task_id(celery_request) == expected_task_id
    assert pipeline.celery_retry_attempt(celery_request) == expected_retry_attempt


def test_celery_request_metadata_rejects_malformed_task_id() -> None:
    with pytest.raises(TypeError, match="Celery task id"):
        pipeline.celery_task_id(SimpleNamespace(id=123))


@pytest.mark.parametrize("retries", ["1", None, True])
def test_celery_retry_attempt_rejects_malformed_present_values(retries) -> None:
    with pytest.raises(TypeError, match="retry attempt"):
        pipeline.celery_retry_attempt(SimpleNamespace(retries=retries))


@pytest.mark.parametrize(
    ("headers", "expected"),
    (
        (None, None),
        ({}, None),
        ({PARENT_REQUEST_ID_HEADER: "req_parent"}, "req_parent"),
    ),
)
def test_celery_parent_request_id_reads_valid_headers(headers, expected) -> None:
    assert (
        pipeline.celery_parent_request_id(SimpleNamespace(headers=headers)) == expected
    )


@pytest.mark.parametrize(
    ("headers", "expected_error", "match"),
    (
        ([], TypeError, "headers"),
        ({PARENT_REQUEST_ID_HEADER: 123}, TypeError, "parent_request_id"),
        ({PARENT_REQUEST_ID_HEADER: ""}, ValueError, "parent_request_id"),
        ({PARENT_REQUEST_ID_HEADER: "   "}, ValueError, "parent_request_id"),
    ),
)
def test_celery_parent_request_id_rejects_invalid_headers(
    headers,
    expected_error,
    match,
) -> None:
    with pytest.raises(expected_error, match=match):
        pipeline.celery_parent_request_id(SimpleNamespace(headers=headers))


@pytest.mark.parametrize(
    ("parent_request_id", "expected_error"),
    [
        (123, TypeError),
        ("", ValueError),
        ("   ", ValueError),
    ],
)
async def test_lifecycle_rejects_malformed_parent_header_before_operation(
    parent_request_id: object,
    expected_error: type[Exception],
) -> None:
    operation_called = False

    async def operation(_correlation: CorrelationSnapshot) -> PipelineTaskOutcome:
        nonlocal operation_called
        operation_called = True
        return PipelineTaskOutcome.COMPLETED

    with pytest.raises(expected_error, match="parent_request_id"):
        await run_pipeline_task_lifecycle(
            document_id=uuid4(),
            pipeline_phase="ocr",
            celery_request=SimpleNamespace(
                id="task-id",
                retries=0,
                headers={PARENT_REQUEST_ID_HEADER: parent_request_id},
            ),
            operation=operation,
            settings=pipeline_tasks.settings,
        )

    assert operation_called is False


async def _events_for_document(session_factory, document_id: UUID):
    async with session_factory() as session:
        return (
            await session.scalars(
                select(ObservabilityEvent).where(
                    ObservabilityEvent.correlation_json["document_id"].as_string()
                    == str(document_id)
                )
            )
        ).all()


async def test_enqueue_records_after_success_with_parent_request_header(
    session_factory,
    monkeypatch,
) -> None:
    document_id = uuid4()
    calls: list[object] = []
    apply_async = ApplyAsyncCapture()
    captured: dict[str, object] = {}

    async def fake_record_enqueue(
        *,
        enqueued_task,
        settings,
        retry_attempt=None,
        session_factory=None,
    ):
        calls.append("record_enqueue")
        captured["enqueued_task"] = enqueued_task
        captured["record_settings"] = settings
        captured["retry_attempt"] = retry_attempt
        captured["session_factory"] = session_factory

    monkeypatch.setattr(
        pipeline_tasks.process_document_ocr_task,
        "apply_async",
        apply_async,
    )
    monkeypatch.setattr(
        pipeline, "async_record_pipeline_enqueue_event", fake_record_enqueue
    )

    extraction_config_reference = {"kind": "database", "config_id": str(uuid4())}
    result = await _publisher(session_factory).dispatch_ocr(
        document_id,
        extraction_config_reference,
        parent_request_id="req_current",
    )

    assert apply_async.calls + calls == ["apply_async", "record_enqueue"]
    assert apply_async.headers == {PARENT_REQUEST_ID_HEADER: "req_current"}
    assert isinstance(result, EnqueuedPipelineTask)
    assert result.document_id == document_id
    assert result.celery_task_id == apply_async.task_id
    assert result.parent_request_id == "req_current"
    assert result.pipeline_phase == "ocr"
    assert captured["enqueued_task"] is result


async def test_enqueue_failure_does_not_record_enqueued_event(
    session_factory,
    monkeypatch,
) -> None:
    calls: list[str] = []
    apply_async = ApplyAsyncCapture(error=KombuOperationalError("redis unavailable"))

    async def record_enqueue(**_kwargs):
        calls.append("record_enqueue")

    monkeypatch.setattr(
        pipeline_tasks.process_document_ocr_task,
        "apply_async",
        apply_async,
    )
    monkeypatch.setattr(pipeline, "async_record_pipeline_enqueue_event", record_enqueue)

    with pytest.raises(
        DocumentPipelineDispatchError,
        match="Document OCR task could not be dispatched.",
    ) as exc_info:
        await _publisher(session_factory).dispatch_ocr(
            uuid4(),
            None,
            parent_request_id=None,
        )

    assert isinstance(exc_info.value.__cause__, KombuOperationalError)
    assert apply_async.calls + calls == ["apply_async"]


@pytest.mark.parametrize(
    ("phase", "task_path"),
    [
        (
            "ocr",
            pipeline_tasks.process_document_ocr_task,
        ),
        (
            "statement_extraction",
            pipeline_tasks.process_document_statements_task,
        ),
        (
            "rag",
            pipeline_tasks.process_document_rag_task,
        ),
    ],
)
async def test_malformed_document_id_fails_before_enqueue_dispatch(
    session_factory,
    monkeypatch,
    phase,
    task_path,
) -> None:
    calls: list[str] = []
    apply_async = ApplyAsyncCapture()

    async def fake_record_enqueue(**_kwargs):
        calls.append("record_enqueue")

    monkeypatch.setattr(task_path, "apply_async", apply_async)
    monkeypatch.setattr(
        pipeline, "async_record_pipeline_enqueue_event", fake_record_enqueue
    )

    with pytest.raises(ValueError, match="Invalid document_id UUID"):
        if phase == "ocr":
            await _publisher(session_factory).dispatch_ocr(
                "not-a-uuid",
                None,
                parent_request_id=None,
            )
        elif phase == "statement_extraction":
            await _publisher(session_factory).dispatch_statements(
                "not-a-uuid",
                {"kind": "database", "config_id": str(uuid4())},
                force_refresh=False,
                parent_request_id=None,
            )
        else:
            await _publisher(session_factory).dispatch_rag(
                "not-a-uuid",
                run_token=uuid4(),
                parent_request_id=None,
            )

    assert apply_async.calls + calls == []


@pytest.mark.parametrize(
    ("task", "args", "phase"),
    [
        (
            pipeline_tasks.process_document_ocr_task,
            ("not-a-uuid", None),
            "ocr",
        ),
        (
            pipeline_tasks.process_document_statements_task,
            ("not-a-uuid", None),
            "statement_extraction",
        ),
        (
            pipeline_tasks.process_document_rag_task,
            ("not-a-uuid",),
            "rag",
        ),
    ],
)
def test_malformed_document_id_task_fails_before_lifecycle_recording(
    session_factory,
    task,
    args,
    phase,
) -> None:
    celery_task_id = f"{phase}-bad-document-id-task"
    task.push_request(
        id=celery_task_id,
        retries=3,
        headers={PARENT_REQUEST_ID_HEADER: "req_parent"},
    )
    try:
        with pytest.raises(ValueError):
            task.run(*args)
    finally:
        task.pop_request()

    async def load_events() -> list[ObservabilityEvent]:
        async with session_factory() as session:
            return (
                await session.scalars(
                    select(ObservabilityEvent).where(
                        ObservabilityEvent.correlation_json[
                            "celery_task_id"
                        ].as_string()
                        == celery_task_id
                    )
                )
            ).all()

    assert asyncio.run(load_events()) == []


async def test_async_enqueue_event_records_inside_running_loop(
    session_factory,
) -> None:
    document_id = uuid4()

    await pipeline.async_record_pipeline_enqueue_event(
        EnqueuedPipelineTask(
            pipeline_phase="rag",
            document_id=document_id,
            celery_task_id="celery-result-id",
            parent_request_id="req_original",
        ),
        settings=_persistent_settings(),
        session_factory=session_factory,
    )

    events = await _events_for_document(session_factory, document_id)
    assert len(events) == 1
    event = events[0]
    assert event.event_type == "document_pipeline.rag.enqueued"
    assert event.status == "enqueued"
    assert event.correlation_json == {
        "celery_task_id": "celery-result-id",
        "document_id": str(document_id),
        "parent_request_id": "req_original",
        "pipeline_phase": "rag",
    }
    assert event.payload_json == {}


async def test_rag_publication_returns_before_enqueue_observation(
    session_factory,
    monkeypatch,
) -> None:
    document_id = uuid4()
    run_token = uuid4()
    apply_async = ApplyAsyncCapture()
    captured: dict[str, object] = {}

    async def fake_async_recording(
        *,
        enqueued_task,
        settings,
        retry_attempt=None,
        session_factory=None,
    ):
        captured["enqueued_task"] = enqueued_task
        captured["record_settings"] = settings
        captured["retry_attempt"] = retry_attempt

    monkeypatch.setattr(
        pipeline_tasks.process_document_rag_task,
        "apply_async",
        apply_async,
    )
    monkeypatch.setattr(
        pipeline,
        "async_record_pipeline_enqueue_event",
        fake_async_recording,
    )

    result = await _publisher(session_factory).dispatch_rag(
        document_id,
        run_token=run_token,
        parent_request_id="req_current",
    )

    assert apply_async.args == [str(document_id)]
    assert apply_async.queue == "math_reader.ocr"
    assert apply_async.headers == {
        PARENT_REQUEST_ID_HEADER: "req_current",
        RAG_RUN_TOKEN_HEADER: str(run_token),
    }
    assert isinstance(result, EnqueuedPipelineTask)
    assert result.document_id == document_id
    assert result.celery_task_id == apply_async.task_id
    assert result.parent_request_id == "req_current"
    assert result.pipeline_phase == "rag"
    assert captured == {}


async def test_standard_lifecycle_records_only_completed_event(session_factory) -> None:
    document_id = uuid4()
    request = _request(
        task_id="celery-task-id",
        retries=2,
        parent_request_id="req_parent",
    )
    captured: dict[str, object] = {}

    async def operation(correlation: CorrelationSnapshot) -> PipelineTaskOutcome:
        captured["correlation"] = correlation
        return PipelineTaskOutcome.COMPLETED

    outcome = await run_pipeline_task_lifecycle(
        document_id=document_id,
        pipeline_phase="ocr",
        celery_request=request,
        operation=operation,
        settings=_persistent_settings(),
    )

    assert outcome == PipelineTaskOutcome.COMPLETED
    assert captured["correlation"] == CorrelationSnapshot(
        document_id=document_id,
        celery_task_id="celery-task-id",
        parent_request_id="req_parent",
        pipeline_phase="ocr",
    )
    events = await _events_for_document(session_factory, document_id)
    statuses = {event.status: event for event in events}
    assert set(statuses) == {"completed"}
    assert statuses["completed"].duration_ms is not None
    assert statuses["completed"].payload_json == {"retry_attempt": 2}
    for event in events:
        assert event.correlation_json["celery_task_id"] == "celery-task-id"
        assert event.correlation_json["parent_request_id"] == "req_parent"
        assert event.correlation_json["pipeline_phase"] == "ocr"


async def test_verbose_lifecycle_records_started_and_completed_events(
    session_factory,
) -> None:
    document_id = uuid4()

    async def operation(_correlation: CorrelationSnapshot) -> PipelineTaskOutcome:
        return PipelineTaskOutcome.COMPLETED

    outcome = await run_pipeline_task_lifecycle(
        document_id=document_id,
        pipeline_phase="ocr",
        celery_request=_request(
            task_id="verbose-celery-task-id",
            retries=2,
            parent_request_id="req_parent",
        ),
        operation=operation,
        settings=Settings(
            _env_file=None,
            pipeline_diagnostic_detail=PipelineDiagnosticDetail.VERBOSE,
            diagnostic_event_persistence_enabled=True,
        ),
    )

    assert outcome == PipelineTaskOutcome.COMPLETED
    events = await _events_for_document(session_factory, document_id)
    assert {event.status for event in events} == {"started", "completed"}


@pytest.mark.parametrize(
    "celery_request",
    [
        SimpleNamespace(retries=0, headers={}),
        SimpleNamespace(id=None, retries=0, headers={}),
        SimpleNamespace(id="", retries=0, headers={}),
        SimpleNamespace(id="   ", retries=0, headers={}),
    ],
)
async def test_lifecycle_requires_celery_request_id_before_operation(
    monkeypatch,
    celery_request,
) -> None:
    recorded_statuses: list[str] = []
    operation_called = False

    async def capture_lifecycle_event(**kwargs) -> None:
        recorded_statuses.append(kwargs["status"])

    async def operation(_correlation: CorrelationSnapshot) -> PipelineTaskOutcome:
        nonlocal operation_called
        operation_called = True
        return PipelineTaskOutcome.COMPLETED

    monkeypatch.setattr(
        pipeline,
        "record_pipeline_lifecycle_event",
        capture_lifecycle_event,
    )

    with pytest.raises(ValueError, match="Celery request id"):
        await run_pipeline_task_lifecycle(
            document_id=uuid4(),
            pipeline_phase="ocr",
            celery_request=celery_request,
            operation=operation,
            settings=pipeline_tasks.settings,
        )

    assert operation_called is False
    assert recorded_statuses == []


async def test_standard_lifecycle_records_skipped_event(session_factory) -> None:
    document_id = uuid4()
    request = _request(
        task_id="skipped-task",
        retries=0,
        parent_request_id="req_parent",
    )

    async def operation(_correlation: CorrelationSnapshot) -> PipelineTaskOutcome:
        return PipelineTaskOutcome.SKIPPED

    outcome = await run_pipeline_task_lifecycle(
        document_id=document_id,
        pipeline_phase="rag",
        celery_request=request,
        operation=operation,
        settings=_persistent_settings(),
    )

    assert outcome == PipelineTaskOutcome.SKIPPED
    events = await _events_for_document(session_factory, document_id)
    statuses = {event.status: event for event in events}
    assert set(statuses) == {"skipped"}
    assert statuses["skipped"].event_type == "document_pipeline.rag.skipped"
    assert statuses["skipped"].payload_json == {"retry_attempt": 0}


@pytest.mark.parametrize("invalid_outcome", (None, "skipped"))
async def test_lifecycle_invalid_outcome_records_failed_and_propagates(
    session_factory,
    invalid_outcome,
) -> None:
    document_id = uuid4()
    task_id_suffix = "none" if invalid_outcome is None else "string"
    request = _request(
        task_id=f"invalid-outcome-task-{task_id_suffix}",
        retries=0,
        parent_request_id="req_parent",
    )

    async def operation(_correlation: CorrelationSnapshot) -> PipelineTaskOutcome:
        return invalid_outcome  # type: ignore[return-value]

    with pytest.raises(TypeError, match="Pipeline lifecycle operation"):
        await run_pipeline_task_lifecycle(
            document_id=document_id,
            pipeline_phase="ocr",
            celery_request=request,
            operation=operation,
            settings=_persistent_settings(),
        )

    events = await _events_for_document(session_factory, document_id)
    statuses = {event.status: event for event in events}
    assert set(statuses) == {"failed"}
    assert statuses["failed"].level == "error"
    assert statuses["failed"].error_type == "TypeError"
    assert statuses["failed"].error_message is None


@pytest.mark.parametrize(
    ("pipeline_phase", "operation"),
    [
        (
            "ocr",
            lambda document_id, correlation: pipeline_tasks._run_document_ocr_task(
                str(document_id),
                correlation=correlation,
            ),
        ),
        (
            "statement_extraction",
            lambda document_id, correlation: (
                pipeline_tasks._run_document_statements_task(
                    str(document_id),
                    None,
                    correlation=correlation,
                )
            ),
        ),
        (
            "rag",
            lambda document_id, correlation: pipeline_tasks._run_document_rag_task(
                str(document_id),
                correlation=correlation,
            ),
        ),
    ],
)
async def test_lifecycle_records_skipped_for_missing_documents(
    session_factory,
    pipeline_phase,
    operation,
) -> None:
    document_id = uuid4()
    request = _request(
        task_id=f"{pipeline_phase}-task",
        retries=0,
        parent_request_id="req_parent",
    )

    outcome = await run_pipeline_task_lifecycle(
        document_id=document_id,
        pipeline_phase=pipeline_phase,
        celery_request=request,
        operation=lambda correlation: operation(document_id, correlation),
        settings=_persistent_settings(),
    )

    assert outcome == PipelineTaskOutcome.SKIPPED
    events = await _events_for_document(session_factory, document_id)
    statuses = {event.status: event for event in events}
    assert set(statuses) == {"skipped"}
    assert statuses["skipped"].event_type == (
        f"document_pipeline.{pipeline_phase}.skipped"
    )
    assert statuses["skipped"].duration_ms is not None


async def test_lifecycle_records_failure_and_propagates(session_factory) -> None:
    document_id = uuid4()
    request = _request(
        task_id="failing-task",
        retries=1,
        parent_request_id="req_parent",
    )

    async def operation(_correlation: CorrelationSnapshot) -> PipelineTaskOutcome:
        raise RuntimeError("pipeline failed")

    with pytest.raises(RuntimeError, match="pipeline failed"):
        await run_pipeline_task_lifecycle(
            document_id=document_id,
            pipeline_phase="rag",
            celery_request=request,
            operation=operation,
            settings=_persistent_settings(),
        )

    events = await _events_for_document(session_factory, document_id)
    statuses = {event.status: event for event in events}
    assert set(statuses) == {"failed"}
    assert statuses["failed"].level == "error"
    assert statuses["failed"].error_type == "RuntimeError"
    assert statuses["failed"].error_message is None
    assert statuses["failed"].payload_json == {"retry_attempt": 1}
