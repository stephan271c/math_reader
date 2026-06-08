from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest
from sqlalchemy import select

import app.ingestion.tasks as ingestion_tasks
from app.observability.context import (
    bind_correlation_context,
    get_correlation_context,
)
from app.observability.models import ObservabilityEvent
import app.observability.pipeline as pipeline
from app.observability.pipeline import (
    EnqueuedPipelineTask,
    PARENT_REQUEST_ID_HEADER,
    PipelineTaskOutcome,
    run_pipeline_task_lifecycle,
)
import app.rag.tasks as rag_tasks


class _ApplyAsyncResult:
    id = "celery-result-id"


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
    captured: dict[str, object] = {}

    def fake_apply_async(*, args, queue, headers):
        calls.append("apply_async")
        captured["args"] = args
        captured["queue"] = queue
        captured["headers"] = headers
        return _ApplyAsyncResult()

    def fake_record_enqueue(dispatch, *, settings, retry_attempt=None):
        calls.append("record_enqueue")
        captured["dispatch"] = dispatch
        captured["record_settings"] = settings
        captured["retry_attempt"] = retry_attempt

    monkeypatch.setattr(
        ingestion_tasks.process_document_ocr_task,
        "apply_async",
        fake_apply_async,
    )
    monkeypatch.setattr(
        ingestion_tasks,
        "record_enqueued_pipeline_task",
        fake_record_enqueue,
    )

    with bind_correlation_context(request_id="req_current"):
        ingestion_tasks.enqueue_document_ocr(document_id, "config-ref")

    assert calls == ["apply_async", "record_enqueue"]
    assert captured["headers"] == {PARENT_REQUEST_ID_HEADER: "req_current"}
    dispatch = captured["dispatch"]
    assert isinstance(dispatch, EnqueuedPipelineTask)
    assert dispatch.document_id == document_id
    assert dispatch.celery_task_id == "celery-result-id"
    assert dispatch.parent_request_id == "req_current"
    assert dispatch.pipeline_phase == "ocr"


def test_enqueue_failure_does_not_record_enqueued_event(monkeypatch) -> None:
    calls: list[str] = []

    def fail_apply_async(*, args, queue, headers):
        calls.append("apply_async")
        raise ConnectionError("redis unavailable")

    def record_enqueue(dispatch, *, settings, retry_attempt=None):
        calls.append("record_enqueue")

    monkeypatch.setattr(
        ingestion_tasks.process_document_ocr_task,
        "apply_async",
        fail_apply_async,
    )
    monkeypatch.setattr(
        ingestion_tasks,
        "record_enqueued_pipeline_task",
        record_enqueue,
    )

    with pytest.raises(ConnectionError, match="redis unavailable"):
        ingestion_tasks.enqueue_document_ocr(uuid4(), None)

    assert calls == ["apply_async"]


@pytest.mark.parametrize(
    ("enqueue", "task_path", "expected_args", "record_path", "phase"),
    [
        (
            ingestion_tasks.enqueue_document_ocr,
            ingestion_tasks.process_document_ocr_task,
            ["not-a-uuid", None],
            ingestion_tasks,
            "ocr",
        ),
        (
            lambda document_id: ingestion_tasks.enqueue_document_statements(
                document_id,
                "config-ref",
            ),
            ingestion_tasks.process_document_statements_task,
            ["not-a-uuid", "config-ref"],
            ingestion_tasks,
            "statement_extraction",
        ),
        (
            rag_tasks.enqueue_document_rag,
            rag_tasks.process_document_rag_task,
            ["not-a-uuid"],
            rag_tasks,
            "rag",
        ),
    ],
)
def test_malformed_document_id_does_not_block_enqueue(
    monkeypatch,
    enqueue,
    task_path,
    expected_args,
    record_path,
    phase,
) -> None:
    calls: list[str] = []
    captured: dict[str, object] = {}

    def fake_apply_async(*, args, queue, headers):
        calls.append("apply_async")
        captured["args"] = args
        return _ApplyAsyncResult()

    def fake_record_enqueue(dispatch, *, settings, retry_attempt=None):
        calls.append("record_enqueue")
        captured["dispatch"] = dispatch

    monkeypatch.setattr(task_path, "apply_async", fake_apply_async)
    monkeypatch.setattr(
        record_path, "record_enqueued_pipeline_task", fake_record_enqueue
    )

    enqueue("not-a-uuid")

    assert calls == ["apply_async", "record_enqueue"]
    assert captured["args"] == expected_args
    dispatch = captured["dispatch"]
    assert isinstance(dispatch, EnqueuedPipelineTask)
    assert dispatch.document_id == "not-a-uuid"
    assert dispatch.pipeline_phase == phase


@pytest.mark.parametrize(
    ("task", "args", "phase"),
    [
        (
            ingestion_tasks.process_document_ocr_task,
            ("not-a-uuid", None),
            "ocr",
        ),
        (
            ingestion_tasks.process_document_statements_task,
            ("not-a-uuid", None),
            "statement_extraction",
        ),
        (
            rag_tasks.process_document_rag_task,
            ("not-a-uuid",),
            "rag",
        ),
    ],
)
def test_malformed_document_id_task_records_lifecycle_failure(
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

    events = asyncio.run(load_events())
    statuses = {event.status: event for event in events}
    assert set(statuses) == {"started", "failed"}
    assert statuses["failed"].event_type == f"document_pipeline.{phase}.failed"
    assert statuses["failed"].level == "error"
    assert statuses["failed"].error_type == "ValueError"
    assert statuses["failed"].duration_ms is not None
    for event in events:
        assert event.document_id is None
        assert event.celery_task_id == celery_task_id
        assert event.parent_request_id == "req_parent"
        assert event.pipeline_phase == phase
        assert event.payload_json["retry_attempt"] == 3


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
    ("enqueue", "task_path", "record_path", "helper_name"),
    [
        (
            lambda document_id: ingestion_tasks.enqueue_document_ocr(document_id, None),
            ingestion_tasks.process_document_ocr_task,
            ingestion_tasks,
            "enqueue_document_ocr",
        ),
        (
            lambda document_id: ingestion_tasks.enqueue_document_statements(
                document_id,
                None,
            ),
            ingestion_tasks.process_document_statements_task,
            ingestion_tasks,
            "enqueue_document_statements",
        ),
        (
            rag_tasks.enqueue_document_rag,
            rag_tasks.process_document_rag_task,
            rag_tasks,
            "enqueue_document_rag",
        ),
    ],
)
async def test_sync_enqueue_helpers_raise_before_dispatch_inside_running_loop(
    monkeypatch,
    enqueue,
    task_path,
    record_path,
    helper_name,
) -> None:
    calls: list[str] = []

    def fake_apply_async(*, args, queue, headers):
        calls.append("apply_async")

    def fake_record_enqueue(dispatch, *, settings, retry_attempt=None):
        calls.append("record_enqueue")

    monkeypatch.setattr(task_path, "apply_async", fake_apply_async)
    monkeypatch.setattr(
        record_path, "record_enqueued_pipeline_task", fake_record_enqueue
    )

    with pytest.raises(RuntimeError) as exc_info:
        enqueue(uuid4())

    message = str(exc_info.value)
    assert helper_name in message
    assert "async enqueue helper" in message
    assert calls == []


async def test_async_enqueue_helper_uses_async_recording_path(monkeypatch) -> None:
    document_id = uuid4()
    captured: dict[str, object] = {}

    def fake_apply_async(*, args, queue, headers):
        captured["args"] = args
        captured["queue"] = queue
        captured["headers"] = headers
        return _ApplyAsyncResult()

    def fail_sync_recording(dispatch, *, settings, retry_attempt=None):
        raise AssertionError("sync enqueue recording should not be used")

    async def fake_async_recording(dispatch, *, settings, retry_attempt=None):
        captured["dispatch"] = dispatch
        captured["record_settings"] = settings
        captured["retry_attempt"] = retry_attempt

    monkeypatch.setattr(
        rag_tasks.process_document_rag_task,
        "apply_async",
        fake_apply_async,
    )
    monkeypatch.setattr(
        rag_tasks,
        "record_enqueued_pipeline_task",
        fail_sync_recording,
    )
    monkeypatch.setattr(
        rag_tasks,
        "async_record_enqueued_pipeline_task",
        fake_async_recording,
    )

    with bind_correlation_context(request_id="req_current"):
        await rag_tasks.async_enqueue_document_rag(document_id)

    assert captured["args"] == [str(document_id)]
    assert captured["queue"] == "math_reader.ocr"
    assert captured["headers"] == {PARENT_REQUEST_ID_HEADER: "req_current"}
    dispatch = captured["dispatch"]
    assert isinstance(dispatch, EnqueuedPipelineTask)
    assert dispatch.document_id == document_id
    assert dispatch.celery_task_id == "celery-result-id"
    assert dispatch.parent_request_id == "req_current"
    assert dispatch.pipeline_phase == "rag"


async def test_async_ocr_enqueue_helper_uses_async_recording_path(
    monkeypatch,
) -> None:
    document_id = uuid4()
    extraction_config_id = str(uuid4())
    captured: dict[str, object] = {}

    def fake_apply_async(*, args, queue, headers):
        captured["args"] = args
        captured["queue"] = queue
        captured["headers"] = headers
        return _ApplyAsyncResult()

    def fail_sync_recording(dispatch, *, settings, retry_attempt=None):
        raise AssertionError("sync enqueue recording should not be used")

    async def fake_async_recording(dispatch, *, settings, retry_attempt=None):
        captured["dispatch"] = dispatch
        captured["record_settings"] = settings
        captured["retry_attempt"] = retry_attempt

    monkeypatch.setattr(
        ingestion_tasks.process_document_ocr_task,
        "apply_async",
        fake_apply_async,
    )
    monkeypatch.setattr(
        ingestion_tasks,
        "record_enqueued_pipeline_task",
        fail_sync_recording,
    )
    monkeypatch.setattr(
        ingestion_tasks,
        "async_record_enqueued_pipeline_task",
        fake_async_recording,
    )

    with bind_correlation_context(request_id="req_current"):
        await ingestion_tasks.async_enqueue_document_ocr(
            document_id,
            extraction_config_id,
        )

    assert captured["args"] == [str(document_id), extraction_config_id]
    assert "key" not in str(captured["args"])
    assert captured["queue"] == "math_reader.ocr"
    assert captured["headers"] == {PARENT_REQUEST_ID_HEADER: "req_current"}
    dispatch = captured["dispatch"]
    assert isinstance(dispatch, EnqueuedPipelineTask)
    assert dispatch.document_id == document_id
    assert dispatch.celery_task_id == "celery-result-id"
    assert dispatch.parent_request_id == "req_current"
    assert dispatch.pipeline_phase == "ocr"


async def test_async_statement_enqueue_helper_preserves_force_refresh(
    monkeypatch,
) -> None:
    document_id = uuid4()
    extraction_config_id = str(uuid4())
    captured: dict[str, object] = {}

    def fake_apply_async(*, args, queue, headers):
        captured["args"] = args
        captured["queue"] = queue
        captured["headers"] = headers
        return _ApplyAsyncResult()

    def fail_sync_recording(dispatch, *, settings, retry_attempt=None):
        raise AssertionError("sync enqueue recording should not be used")

    async def fake_async_recording(dispatch, *, settings, retry_attempt=None):
        captured["dispatch"] = dispatch
        captured["record_settings"] = settings
        captured["retry_attempt"] = retry_attempt

    monkeypatch.setattr(
        ingestion_tasks.process_document_statements_task,
        "apply_async",
        fake_apply_async,
    )
    monkeypatch.setattr(
        ingestion_tasks,
        "record_enqueued_pipeline_task",
        fail_sync_recording,
    )
    monkeypatch.setattr(
        ingestion_tasks,
        "async_record_enqueued_pipeline_task",
        fake_async_recording,
    )

    with bind_correlation_context(request_id="req_current"):
        await ingestion_tasks.async_enqueue_document_statements(
            document_id, extraction_config_id, force_refresh=True
        )

    assert captured["args"] == [str(document_id), extraction_config_id, True]
    assert "key" not in str(captured["args"])
    assert captured["queue"] == "math_reader.ocr"
    assert captured["headers"] == {PARENT_REQUEST_ID_HEADER: "req_current"}
    dispatch = captured["dispatch"]
    assert isinstance(dispatch, EnqueuedPipelineTask)
    assert dispatch.document_id == document_id
    assert dispatch.celery_task_id == "celery-result-id"
    assert dispatch.parent_request_id == "req_current"
    assert dispatch.pipeline_phase == "statement_extraction"


async def test_enqueue_event_ignores_malformed_document_correlation(
    session_factory,
) -> None:
    await pipeline.async_record_pipeline_enqueue_event(
        pipeline_phase="rag",
        document_id="not-a-uuid",
        celery_task_id="task-id",
        parent_request_id="req_parent",
    )

    async with session_factory() as session:
        event = await session.scalar(
            select(ObservabilityEvent).where(
                ObservabilityEvent.event_type == "document_pipeline.rag.enqueued",
                ObservabilityEvent.celery_task_id == "task-id",
            )
        )

    assert event is not None
    assert event.document_id is None
    assert event.parent_request_id == "req_parent"
    assert event.pipeline_phase == "rag"


async def test_lifecycle_records_started_and_completed_events(session_factory) -> None:
    document_id = uuid4()
    request = _request()

    async def operation() -> PipelineTaskOutcome:
        context = get_correlation_context()
        assert context["document_id"] == document_id
        assert context["celery_task_id"] == "celery-task-id"
        assert context["parent_request_id"] == "req_parent"
        assert context["pipeline_phase"] == "ocr"
        assert "retry_attempt" not in context
        return PipelineTaskOutcome.COMPLETED

    outcome = await run_pipeline_task_lifecycle(
        document_id=document_id,
        pipeline_phase="ocr",
        celery_request=request,
        operation=operation,
    )

    assert outcome == PipelineTaskOutcome.COMPLETED
    assert get_correlation_context() == {}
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
    ("pipeline_phase", "operation"),
    [
        (
            "ocr",
            lambda document_id: ingestion_tasks._run_document_ocr_task(
                str(document_id)
            ),
        ),
        (
            "statement_extraction",
            lambda document_id: ingestion_tasks._run_document_statements_task(
                str(document_id),
                None,
            ),
        ),
        ("rag", lambda document_id: rag_tasks._run_document_rag_task(str(document_id))),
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
        operation=lambda: operation(document_id),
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

    async def operation() -> PipelineTaskOutcome:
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

    async def operation() -> PipelineTaskOutcome:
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
