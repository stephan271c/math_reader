from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest
from kombu.exceptions import OperationalError as KombuOperationalError
from sqlalchemy import select

import app.document_pipeline.dispatch as pipeline_dispatch
import app.document_pipeline.tasks as pipeline_tasks
from app.observability.contracts import CorrelationSnapshot
from app.observability.models import ObservabilityEvent
import app.observability.pipeline as pipeline
from app.observability.pipeline import (
    EnqueuedPipelineTask,
    PARENT_REQUEST_ID_HEADER,
    PipelineTaskOutcome,
    run_pipeline_task_lifecycle,
)
from tests.app.apply_async_capture import ApplyAsyncCapture


def _request(
    *,
    task_id: str = "celery-task-id",
    retries: int = 2,
    parent_request_id: str = "req_parent",
) -> SimpleNamespace:
    return SimpleNamespace(
        id=task_id,
        retries=retries,
        headers={PARENT_REQUEST_ID_HEADER: parent_request_id},
    )


@pytest.mark.parametrize("parent_request_id", [None])
def test_pipeline_task_headers_omits_absent_parent_request_id(
    parent_request_id,
) -> None:
    assert pipeline.pipeline_task_headers(parent_request_id) == {}


def test_pipeline_task_headers_rejects_malformed_parent_request_id() -> None:
    with pytest.raises(TypeError, match="parent_request_id"):
        pipeline.pipeline_task_headers(123)


@pytest.mark.parametrize("parent_request_id", ["", "   "])
def test_pipeline_task_headers_rejects_empty_parent_request_id(
    parent_request_id,
) -> None:
    with pytest.raises(ValueError, match="parent_request_id"):
        pipeline.pipeline_task_headers(parent_request_id)


@pytest.mark.parametrize("task_id", [None, ""])
def test_celery_task_id_returns_none_for_absent_values(task_id) -> None:
    assert pipeline.celery_task_id(SimpleNamespace(id=task_id)) is None


def test_celery_task_id_rejects_malformed_values() -> None:
    with pytest.raises(TypeError, match="Celery task id"):
        pipeline.celery_task_id(SimpleNamespace(id=123))


def test_celery_retry_attempt_returns_none_for_missing_retries() -> None:
    assert pipeline.celery_retry_attempt(SimpleNamespace()) is None


def test_celery_retry_attempt_returns_present_integer() -> None:
    assert pipeline.celery_retry_attempt(SimpleNamespace(retries=0)) == 0


@pytest.mark.parametrize("retries", ["1", None, True])
def test_celery_retry_attempt_rejects_malformed_present_values(retries) -> None:
    with pytest.raises(TypeError, match="retry attempt"):
        pipeline.celery_retry_attempt(SimpleNamespace(retries=retries))


def _dispatch_result(celery_result: object) -> EnqueuedPipelineTask:
    def apply_async(*, args, queue, headers):
        return celery_result

    return pipeline.PipelineTaskDispatcher().dispatch(
        spec=pipeline.PipelineTaskDispatchSpec(
            pipeline_phase="ocr",
            task=SimpleNamespace(apply_async=apply_async),
            queue="document-pipeline",
        ),
        document_id=uuid4(),
        args=["document-id"],
        parent_request_id=None,
    )


@pytest.mark.parametrize(
    ("celery_result", "error_type"),
    [
        (SimpleNamespace(), ValueError),
        (SimpleNamespace(id=None), ValueError),
        (SimpleNamespace(id=""), ValueError),
        (SimpleNamespace(id="   "), ValueError),
        (SimpleNamespace(id=123), TypeError),
    ],
)
def test_dispatch_rejects_malformed_apply_async_result_id(
    celery_result,
    error_type,
) -> None:
    with pytest.raises(error_type, match="dispatch result id"):
        _dispatch_result(celery_result)


@pytest.mark.parametrize("task_id", ["celery-result-id", " celery-result-id "])
def test_dispatch_returns_apply_async_result_id(task_id) -> None:
    dispatch = _dispatch_result(SimpleNamespace(id=task_id))

    assert dispatch.celery_task_id == task_id


@pytest.mark.parametrize("headers", [None, {}])
def test_celery_parent_request_id_returns_none_for_absent_headers(headers) -> None:
    assert pipeline.celery_parent_request_id(SimpleNamespace(headers=headers)) is None


def test_celery_parent_request_id_rejects_malformed_headers() -> None:
    with pytest.raises(TypeError, match="headers"):
        pipeline.celery_parent_request_id(SimpleNamespace(headers=[]))


def test_celery_parent_request_id_rejects_malformed_header_values() -> None:
    request = SimpleNamespace(headers={PARENT_REQUEST_ID_HEADER: 123})

    with pytest.raises(TypeError, match="parent_request_id"):
        pipeline.celery_parent_request_id(request)


@pytest.mark.parametrize("parent_request_id", ["", "   "])
def test_celery_parent_request_id_rejects_empty_header_values(
    parent_request_id,
) -> None:
    request = SimpleNamespace(headers={PARENT_REQUEST_ID_HEADER: parent_request_id})

    with pytest.raises(ValueError, match="parent_request_id"):
        pipeline.celery_parent_request_id(request)


def test_log_correlation_requires_correlation_snapshot() -> None:
    with pytest.raises(TypeError, match="CorrelationSnapshot"):
        pipeline._log_correlation({"document_id": uuid4()})


async def _events_for_document(session_factory, document_id: UUID):
    async with session_factory() as session:
        return (
            await session.scalars(
                select(ObservabilityEvent).where(
                    ObservabilityEvent.document_id == document_id
                )
            )
        ).all()


def test_enqueue_records_after_success_with_parent_request_header(monkeypatch) -> None:
    document_id = uuid4()
    calls: list[object] = []
    apply_async = ApplyAsyncCapture()
    captured: dict[str, object] = {}

    def fake_record_enqueue(
        *,
        pipeline_phase,
        document_id,
        celery_task_id,
        parent_request_id,
        settings,
        retry_attempt=None,
    ):
        calls.append("record_enqueue")
        captured["pipeline_phase"] = pipeline_phase
        captured["document_id"] = document_id
        captured["celery_task_id"] = celery_task_id
        captured["parent_request_id"] = parent_request_id
        captured["record_settings"] = settings
        captured["retry_attempt"] = retry_attempt

    monkeypatch.setattr(
        pipeline_tasks.process_document_ocr_task,
        "apply_async",
        apply_async,
    )
    monkeypatch.setattr(pipeline, "record_pipeline_enqueue_event", fake_record_enqueue)

    extraction_config_reference = {"kind": "database", "config_id": str(uuid4())}
    result = pipeline_dispatch.enqueue_document_ocr(
        document_id,
        extraction_config_reference,
        parent_request_id="req_current",
    )

    assert apply_async.calls + calls == ["apply_async", "record_enqueue"]
    assert apply_async.headers == {PARENT_REQUEST_ID_HEADER: "req_current"}
    assert isinstance(result, EnqueuedPipelineTask)
    assert result.document_id == document_id
    assert result.celery_task_id == "celery-result-id"
    assert result.parent_request_id == "req_current"
    assert result.pipeline_phase == "ocr"
    assert captured["document_id"] == document_id
    assert captured["celery_task_id"] == "celery-result-id"
    assert captured["parent_request_id"] == "req_current"
    assert captured["pipeline_phase"] == "ocr"


def test_enqueue_failure_does_not_record_enqueued_event(monkeypatch) -> None:
    calls: list[str] = []
    apply_async = ApplyAsyncCapture(error=KombuOperationalError("redis unavailable"))

    def record_enqueue(**_kwargs):
        calls.append("record_enqueue")

    monkeypatch.setattr(
        pipeline_tasks.process_document_ocr_task,
        "apply_async",
        apply_async,
    )
    monkeypatch.setattr(pipeline, "record_pipeline_enqueue_event", record_enqueue)

    with pytest.raises(
        pipeline_dispatch.DocumentPipelineDispatchError,
        match="Document OCR task could not be dispatched.",
    ) as exc_info:
        pipeline_dispatch.enqueue_document_ocr(
            uuid4(),
            None,
            parent_request_id=None,
        )

    assert isinstance(exc_info.value.__cause__, KombuOperationalError)
    assert apply_async.calls + calls == ["apply_async"]


@pytest.mark.parametrize(
    ("enqueue", "task_path"),
    [
        (
            lambda document_id: pipeline_dispatch.enqueue_document_ocr(
                document_id,
                parent_request_id=None,
            ),
            pipeline_tasks.process_document_ocr_task,
        ),
        (
            lambda document_id: pipeline_dispatch.enqueue_document_statements(
                document_id,
                {"kind": "database", "config_id": str(uuid4())},
                parent_request_id=None,
            ),
            pipeline_tasks.process_document_statements_task,
        ),
        (
            lambda document_id: pipeline_dispatch.enqueue_document_rag(
                document_id,
                parent_request_id=None,
            ),
            pipeline_tasks.process_document_rag_task,
        ),
    ],
)
def test_malformed_document_id_fails_before_enqueue_dispatch(
    monkeypatch,
    enqueue,
    task_path,
) -> None:
    calls: list[str] = []
    apply_async = ApplyAsyncCapture()

    def fake_record_enqueue(**_kwargs):
        calls.append("record_enqueue")

    monkeypatch.setattr(task_path, "apply_async", apply_async)
    monkeypatch.setattr(pipeline, "record_pipeline_enqueue_event", fake_record_enqueue)

    with pytest.raises(ValueError, match="Invalid document_id UUID"):
        enqueue("not-a-uuid")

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
                        ObservabilityEvent.celery_task_id == celery_task_id
                    )
                )
            ).all()

    assert asyncio.run(load_events()) == []


async def test_async_enqueue_event_records_inside_running_loop(
    session_factory,
) -> None:
    document_id = uuid4()

    await pipeline.async_record_pipeline_enqueue_event(
        pipeline_phase="rag",
        document_id=document_id,
        celery_task_id="celery-result-id",
        parent_request_id="req_original",
    )

    events = await _events_for_document(session_factory, document_id)
    assert len(events) == 1
    event = events[0]
    assert event.event_type == "document_pipeline.rag.enqueued"
    assert event.status == "enqueued"
    assert event.parent_request_id == "req_original"
    assert event.request_id is None
    assert event.celery_task_id == "celery-result-id"
    assert event.payload_json["parent_request_id"] == "req_original"


async def test_sync_enqueue_event_recording_raises_inside_running_loop() -> None:
    with pytest.raises(RuntimeError, match="async_record_pipeline_enqueue_event"):
        pipeline.record_pipeline_enqueue_event(
            pipeline_phase="rag",
            document_id=uuid4(),
            celery_task_id="task-id",
            parent_request_id="req_parent",
        )


@pytest.mark.parametrize(
    ("enqueue", "task_path", "helper_name"),
    [
        (
            lambda document_id: pipeline_dispatch.enqueue_document_ocr(
                document_id,
                None,
                parent_request_id=None,
            ),
            pipeline_tasks.process_document_ocr_task,
            "enqueue_document_ocr",
        ),
        (
            lambda document_id: pipeline_dispatch.enqueue_document_statements(
                document_id,
                {"kind": "database", "config_id": str(uuid4())},
                parent_request_id=None,
            ),
            pipeline_tasks.process_document_statements_task,
            "enqueue_document_statements",
        ),
        (
            lambda document_id: pipeline_dispatch.enqueue_document_rag(
                document_id,
                parent_request_id=None,
            ),
            pipeline_tasks.process_document_rag_task,
            "enqueue_document_rag",
        ),
    ],
)
async def test_sync_enqueue_helpers_raise_before_dispatch_inside_running_loop(
    monkeypatch,
    enqueue,
    task_path,
    helper_name,
) -> None:
    calls: list[str] = []
    apply_async = ApplyAsyncCapture()

    def fake_record_enqueue(**_kwargs):
        calls.append("record_enqueue")

    monkeypatch.setattr(task_path, "apply_async", apply_async)
    monkeypatch.setattr(pipeline, "record_pipeline_enqueue_event", fake_record_enqueue)

    with pytest.raises(RuntimeError) as exc_info:
        enqueue(uuid4())

    message = str(exc_info.value)
    assert helper_name in message
    assert "async enqueue helper" in message
    assert apply_async.calls + calls == []


async def test_async_enqueue_helper_uses_async_recording_path(monkeypatch) -> None:
    document_id = uuid4()
    apply_async = ApplyAsyncCapture()
    captured: dict[str, object] = {}

    def fail_sync_recording(**_kwargs):
        raise AssertionError("sync enqueue recording should not be used")

    async def fake_async_recording(
        *,
        pipeline_phase,
        document_id,
        celery_task_id,
        parent_request_id,
        settings,
        retry_attempt=None,
    ):
        captured["pipeline_phase"] = pipeline_phase
        captured["document_id"] = document_id
        captured["celery_task_id"] = celery_task_id
        captured["parent_request_id"] = parent_request_id
        captured["record_settings"] = settings
        captured["retry_attempt"] = retry_attempt

    monkeypatch.setattr(
        pipeline_tasks.process_document_rag_task,
        "apply_async",
        apply_async,
    )
    monkeypatch.setattr(pipeline, "record_pipeline_enqueue_event", fail_sync_recording)
    monkeypatch.setattr(
        pipeline,
        "async_record_pipeline_enqueue_event",
        fake_async_recording,
    )

    result = await pipeline_dispatch.async_enqueue_document_rag(
        document_id,
        parent_request_id="req_current",
    )

    assert apply_async.args == [str(document_id)]
    assert apply_async.queue == "math_reader.ocr"
    assert apply_async.headers == {PARENT_REQUEST_ID_HEADER: "req_current"}
    assert isinstance(result, EnqueuedPipelineTask)
    assert result.document_id == document_id
    assert result.celery_task_id == "celery-result-id"
    assert result.parent_request_id == "req_current"
    assert result.pipeline_phase == "rag"
    assert captured["document_id"] == document_id
    assert captured["celery_task_id"] == "celery-result-id"
    assert captured["parent_request_id"] == "req_current"
    assert captured["pipeline_phase"] == "rag"


async def test_async_ocr_enqueue_helper_uses_async_recording_path(
    monkeypatch,
) -> None:
    document_id = uuid4()
    extraction_config_id = str(uuid4())
    extraction_config_reference = {
        "kind": "database",
        "config_id": extraction_config_id,
    }
    apply_async = ApplyAsyncCapture()
    captured: dict[str, object] = {}

    def fail_sync_recording(**_kwargs):
        raise AssertionError("sync enqueue recording should not be used")

    async def fake_async_recording(
        *,
        pipeline_phase,
        document_id,
        celery_task_id,
        parent_request_id,
        settings,
        retry_attempt=None,
    ):
        captured["pipeline_phase"] = pipeline_phase
        captured["document_id"] = document_id
        captured["celery_task_id"] = celery_task_id
        captured["parent_request_id"] = parent_request_id
        captured["record_settings"] = settings
        captured["retry_attempt"] = retry_attempt

    monkeypatch.setattr(
        pipeline_tasks.process_document_ocr_task,
        "apply_async",
        apply_async,
    )
    monkeypatch.setattr(pipeline, "record_pipeline_enqueue_event", fail_sync_recording)
    monkeypatch.setattr(
        pipeline,
        "async_record_pipeline_enqueue_event",
        fake_async_recording,
    )

    result = await pipeline_dispatch.async_enqueue_document_ocr(
        document_id,
        extraction_config_reference,
        parent_request_id="req_current",
    )

    assert apply_async.args == [str(document_id), extraction_config_reference]
    assert "key" not in str(apply_async.args)
    assert apply_async.queue == "math_reader.ocr"
    assert apply_async.headers == {PARENT_REQUEST_ID_HEADER: "req_current"}
    assert isinstance(result, EnqueuedPipelineTask)
    assert result.document_id == document_id
    assert result.celery_task_id == "celery-result-id"
    assert result.parent_request_id == "req_current"
    assert result.pipeline_phase == "ocr"
    assert captured["document_id"] == document_id
    assert captured["celery_task_id"] == "celery-result-id"
    assert captured["parent_request_id"] == "req_current"
    assert captured["pipeline_phase"] == "ocr"


async def test_async_statement_enqueue_helper_preserves_force_refresh(
    monkeypatch,
) -> None:
    document_id = uuid4()
    extraction_config_id = str(uuid4())
    extraction_config_reference = {
        "kind": "database",
        "config_id": extraction_config_id,
    }
    apply_async = ApplyAsyncCapture()
    captured: dict[str, object] = {}

    def fail_sync_recording(**_kwargs):
        raise AssertionError("sync enqueue recording should not be used")

    async def fake_async_recording(
        *,
        pipeline_phase,
        document_id,
        celery_task_id,
        parent_request_id,
        settings,
        retry_attempt=None,
    ):
        captured["pipeline_phase"] = pipeline_phase
        captured["document_id"] = document_id
        captured["celery_task_id"] = celery_task_id
        captured["parent_request_id"] = parent_request_id
        captured["record_settings"] = settings
        captured["retry_attempt"] = retry_attempt

    monkeypatch.setattr(
        pipeline_tasks.process_document_statements_task,
        "apply_async",
        apply_async,
    )
    monkeypatch.setattr(pipeline, "record_pipeline_enqueue_event", fail_sync_recording)
    monkeypatch.setattr(
        pipeline,
        "async_record_pipeline_enqueue_event",
        fake_async_recording,
    )

    result = await pipeline_dispatch.async_enqueue_document_statements(
        document_id,
        extraction_config_reference,
        force_refresh=True,
        parent_request_id="req_current",
    )

    assert apply_async.args == [str(document_id), extraction_config_reference, True]
    assert "key" not in str(apply_async.args)
    assert apply_async.queue == "math_reader.ocr"
    assert apply_async.headers == {PARENT_REQUEST_ID_HEADER: "req_current"}
    assert isinstance(result, EnqueuedPipelineTask)
    assert result.document_id == document_id
    assert result.celery_task_id == "celery-result-id"
    assert result.parent_request_id == "req_current"
    assert result.pipeline_phase == "statement_extraction"
    assert captured["document_id"] == document_id
    assert captured["celery_task_id"] == "celery-result-id"
    assert captured["parent_request_id"] == "req_current"
    assert captured["pipeline_phase"] == "statement_extraction"


async def test_enqueue_event_rejects_malformed_document_correlation(
    session_factory,
) -> None:
    with pytest.raises(ValueError, match="Invalid document_id UUID"):
        await pipeline.async_record_pipeline_enqueue_event(
            pipeline_phase="rag",
            document_id="not-a-uuid",
            celery_task_id="task-id",
            parent_request_id="req_parent",
        )

    async with session_factory() as session:
        events = (
            await session.scalars(
                select(ObservabilityEvent).where(
                    ObservabilityEvent.event_type == "document_pipeline.rag.enqueued",
                    ObservabilityEvent.celery_task_id == "task-id",
                )
            )
        ).all()

    assert events == []


async def test_lifecycle_records_started_and_completed_events(session_factory) -> None:
    document_id = uuid4()
    request = _request()
    captured: dict[str, object] = {}

    async def operation(correlation: CorrelationSnapshot) -> PipelineTaskOutcome:
        captured["correlation"] = correlation
        return PipelineTaskOutcome.COMPLETED

    outcome = await run_pipeline_task_lifecycle(
        document_id=document_id,
        pipeline_phase="ocr",
        celery_request=request,
        operation=operation,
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
    assert set(statuses) == {"started", "completed"}
    assert statuses["started"].payload_json == {
        "status": "started",
        "retry_attempt": 2,
    }
    assert statuses["completed"].duration_ms is not None
    assert statuses["completed"].payload_json == {
        "status": "completed",
        "retry_attempt": 2,
    }
    for event in events:
        assert event.celery_task_id == "celery-task-id"
        assert event.parent_request_id == "req_parent"
        assert event.pipeline_phase == "ocr"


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
        )

    assert operation_called is False
    assert recorded_statuses == []


async def test_lifecycle_records_started_and_skipped_events(session_factory) -> None:
    document_id = uuid4()
    request = _request(task_id="skipped-task", retries=0)

    async def operation(_correlation: CorrelationSnapshot) -> PipelineTaskOutcome:
        return PipelineTaskOutcome.SKIPPED

    outcome = await run_pipeline_task_lifecycle(
        document_id=document_id,
        pipeline_phase="rag",
        celery_request=request,
        operation=operation,
    )

    assert outcome == PipelineTaskOutcome.SKIPPED
    events = await _events_for_document(session_factory, document_id)
    statuses = {event.status: event for event in events}
    assert set(statuses) == {"started", "skipped"}
    assert statuses["skipped"].event_type == "document_pipeline.rag.skipped"
    assert statuses["skipped"].payload_json == {
        "status": "skipped",
        "retry_attempt": 0,
    }


async def test_lifecycle_rejects_none_outcome_records_failed_and_propagates(
    session_factory,
) -> None:
    document_id = uuid4()
    request = _request(task_id="invalid-none-outcome-task", retries=0)

    async def operation(_correlation: CorrelationSnapshot) -> PipelineTaskOutcome:
        return None  # type: ignore[return-value]

    with pytest.raises(TypeError, match="Pipeline lifecycle operation"):
        await run_pipeline_task_lifecycle(
            document_id=document_id,
            pipeline_phase="ocr",
            celery_request=request,
            operation=operation,
        )

    events = await _events_for_document(session_factory, document_id)
    statuses = {event.status: event for event in events}
    assert set(statuses) == {"started", "failed"}
    assert statuses["failed"].level == "error"
    assert statuses["failed"].error_type == "TypeError"
    assert "Pipeline lifecycle operation" in statuses["failed"].error_message


async def test_lifecycle_completed_duration_contract_failure_propagates(
    monkeypatch,
) -> None:
    recorded_statuses: list[str] = []

    async def capture_lifecycle_event(**kwargs) -> None:
        recorded_statuses.append(kwargs["status"])

    async def operation(_correlation: CorrelationSnapshot) -> PipelineTaskOutcome:
        return PipelineTaskOutcome.COMPLETED

    def reject_duration(_started_at: float) -> int:
        raise ValueError("Impossible negative duration_ms from perf_counter().")

    monkeypatch.setattr(
        pipeline,
        "record_pipeline_lifecycle_event",
        capture_lifecycle_event,
    )
    monkeypatch.setattr(pipeline, "duration_ms_since", reject_duration)

    with pytest.raises(ValueError, match="Impossible negative duration_ms"):
        await run_pipeline_task_lifecycle(
            document_id=uuid4(),
            pipeline_phase="ocr",
            celery_request=_request(),
            operation=operation,
        )

    assert recorded_statuses == ["started"]


async def test_lifecycle_invalid_outcome_records_failed_and_propagates(
    session_factory,
) -> None:
    document_id = uuid4()
    request = _request(task_id="invalid-outcome-task", retries=1)

    async def operation(
        _correlation: CorrelationSnapshot,
    ) -> PipelineTaskOutcome | None:
        return "skipped"  # type: ignore[return-value]

    with pytest.raises(TypeError, match="Pipeline lifecycle operation"):
        await run_pipeline_task_lifecycle(
            document_id=document_id,
            pipeline_phase="rag",
            celery_request=request,
            operation=operation,
        )

    events = await _events_for_document(session_factory, document_id)
    statuses = {event.status: event for event in events}
    assert set(statuses) == {"started", "failed"}
    assert statuses["failed"].level == "error"
    assert statuses["failed"].error_type == "TypeError"
    assert "Pipeline lifecycle operation" in statuses["failed"].error_message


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
    request = _request(task_id=f"{pipeline_phase}-task", retries=0)

    outcome = await run_pipeline_task_lifecycle(
        document_id=document_id,
        pipeline_phase=pipeline_phase,
        celery_request=request,
        operation=lambda correlation: operation(document_id, correlation),
    )

    assert outcome == PipelineTaskOutcome.SKIPPED
    events = await _events_for_document(session_factory, document_id)
    statuses = {event.status: event for event in events}
    assert set(statuses) == {"started", "skipped"}
    assert statuses["skipped"].event_type == (
        f"document_pipeline.{pipeline_phase}.skipped"
    )
    assert statuses["skipped"].duration_ms is not None


async def test_lifecycle_records_failure_and_propagates(session_factory) -> None:
    document_id = uuid4()
    request = _request(task_id="failing-task", retries=1)

    async def operation(_correlation: CorrelationSnapshot) -> PipelineTaskOutcome:
        raise RuntimeError("pipeline failed")

    with pytest.raises(RuntimeError, match="pipeline failed"):
        await run_pipeline_task_lifecycle(
            document_id=document_id,
            pipeline_phase="rag",
            celery_request=request,
            operation=operation,
        )

    events = await _events_for_document(session_factory, document_id)
    statuses = {event.status: event for event in events}
    assert set(statuses) == {"started", "failed"}
    assert statuses["failed"].level == "error"
    assert statuses["failed"].error_type == "RuntimeError"
    assert statuses["failed"].error_message == "pipeline failed"
    assert statuses["failed"].payload_json == {
        "status": "failed",
        "retry_attempt": 1,
    }


async def test_lifecycle_db_logging_failure_does_not_break_task(monkeypatch) -> None:
    @asynccontextmanager
    async def broken_session_context():
        raise RuntimeError("database unavailable")
        yield

    monkeypatch.setattr(
        pipeline,
        "task_session_factory_context",
        broken_session_context,
    )

    async def operation(_correlation: CorrelationSnapshot) -> PipelineTaskOutcome:
        return PipelineTaskOutcome.COMPLETED

    document_id = uuid4()
    request = _request()
    outcome = await run_pipeline_task_lifecycle(
        document_id=document_id,
        pipeline_phase="ocr",
        celery_request=request,
        operation=operation,
    )

    assert outcome == PipelineTaskOutcome.COMPLETED


def test_enqueue_db_logging_failure_does_not_break_enqueue(monkeypatch) -> None:
    @asynccontextmanager
    async def broken_session_context():
        raise RuntimeError("database unavailable")
        yield

    monkeypatch.setattr(
        pipeline,
        "task_session_factory_context",
        broken_session_context,
    )

    pipeline.record_pipeline_enqueue_event(
        pipeline_phase="rag",
        document_id=uuid4(),
        celery_task_id="task-id",
        parent_request_id="req_parent",
    )


async def test_async_enqueue_db_logging_failure_does_not_break_enqueue(
    monkeypatch,
) -> None:
    @asynccontextmanager
    async def broken_session_context():
        raise RuntimeError("database unavailable")
        yield

    monkeypatch.setattr(
        pipeline,
        "task_session_factory_context",
        broken_session_context,
    )

    await pipeline.async_record_pipeline_enqueue_event(
        pipeline_phase="rag",
        document_id=uuid4(),
        celery_task_id="task-id",
        parent_request_id="req_parent",
    )
