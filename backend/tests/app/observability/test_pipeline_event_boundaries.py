from __future__ import annotations

from contextlib import asynccontextmanager
from uuid import uuid4

import pytest

from app.core.config import get_settings
from app.observability.contracts import CorrelationSnapshot
import app.observability.pipeline as pipeline
from app.observability.pipeline import (
    EnqueuedPipelineTask,
    PipelineTaskOutcome,
    run_pipeline_task_lifecycle,
)
from tests.app.observability.persistence_fakes import BrokenSessionFactory
from tests.app.observability.pipeline_helpers import _request


@asynccontextmanager
async def broken_persistence_context():
    yield BrokenSessionFactory()


@asynccontextmanager
async def broken_session_context():
    raise RuntimeError("session setup failed")
    yield


async def test_async_enqueue_event_propagates_mapping_errors(
    session_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class SentinelMappingError(RuntimeError):
        pass

    def fail_event_mapping(self: CorrelationSnapshot) -> dict[str, object]:
        raise SentinelMappingError("pipeline enqueue mapping bug")

    monkeypatch.setattr(
        CorrelationSnapshot,
        "to_event_db_kwargs",
        fail_event_mapping,
    )

    with pytest.raises(SentinelMappingError, match="pipeline enqueue mapping bug"):
        await pipeline.async_record_pipeline_enqueue_event(
            EnqueuedPipelineTask(
                pipeline_phase="rag",
                document_id=uuid4(),
                celery_task_id="task-id",
                parent_request_id="req_parent",
            ),
            settings=get_settings(),
            session_factory=session_factory,
        )


async def test_lifecycle_event_recording_propagates_mapping_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class SentinelMappingError(RuntimeError):
        pass

    def fail_event_mapping(self: CorrelationSnapshot) -> dict[str, object]:
        raise SentinelMappingError("pipeline lifecycle mapping bug")

    monkeypatch.setattr(
        CorrelationSnapshot,
        "to_event_db_kwargs",
        fail_event_mapping,
    )

    with pytest.raises(SentinelMappingError, match="pipeline lifecycle mapping bug"):
        await pipeline.record_pipeline_lifecycle_event(
            pipeline_phase="rag",
            status="started",
            message="rag task started.",
            correlation=CorrelationSnapshot(
                document_id=uuid4(),
                celery_task_id="task-id",
                parent_request_id="req_parent",
                pipeline_phase="rag",
            ),
            settings=get_settings(),
        )


async def test_lifecycle_db_logging_failure_does_not_break_task(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        pipeline,
        "task_session_factory_context",
        broken_persistence_context,
    )

    async def operation(_correlation: CorrelationSnapshot) -> PipelineTaskOutcome:
        return PipelineTaskOutcome.COMPLETED

    outcome = await run_pipeline_task_lifecycle(
        document_id=uuid4(),
        pipeline_phase="ocr",
        celery_request=_request(
            task_id="lifecycle-db-logging-failure-task",
            retries=0,
            parent_request_id="req_parent",
        ),
        operation=operation,
        settings=get_settings(),
    )

    assert outcome == PipelineTaskOutcome.COMPLETED


async def test_lifecycle_session_setup_failure_propagates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        pipeline,
        "task_session_factory_context",
        broken_session_context,
    )

    operation_called = False

    async def operation(_correlation: CorrelationSnapshot) -> PipelineTaskOutcome:
        nonlocal operation_called
        operation_called = True
        return PipelineTaskOutcome.COMPLETED

    with pytest.raises(RuntimeError, match="session setup failed"):
        await run_pipeline_task_lifecycle(
            document_id=uuid4(),
            pipeline_phase="ocr",
            celery_request=_request(
                task_id="lifecycle-session-setup-failure-task",
                retries=0,
                parent_request_id="req_parent",
            ),
            operation=operation,
            settings=get_settings(),
        )

    assert operation_called is False


async def _record_enqueue(session_factory) -> None:
    enqueued_task = EnqueuedPipelineTask(
        pipeline_phase="rag",
        document_id=uuid4(),
        celery_task_id="task-id",
        parent_request_id="req_parent",
    )
    await pipeline.async_record_pipeline_enqueue_event(
        enqueued_task,
        settings=get_settings(),
        session_factory=session_factory,
    )


async def test_enqueue_db_logging_failure_does_not_break_enqueue() -> None:
    await _record_enqueue(BrokenSessionFactory())


async def test_enqueue_session_setup_failure_does_not_break_enqueue() -> None:
    await _record_enqueue(broken_session_context)  # type: ignore[arg-type]


async def test_enqueue_with_app_factory_skips_disposable_task_engine(
    monkeypatch: pytest.MonkeyPatch,
    session_factory,
) -> None:
    async def reject_task_context():
        raise AssertionError("application dispatch must reuse its session factory")
        yield

    monkeypatch.setattr(
        pipeline,
        "task_session_factory_context",
        asynccontextmanager(reject_task_context),
    )

    await pipeline.async_record_pipeline_enqueue_event(
        EnqueuedPipelineTask(
            pipeline_phase="rag",
            document_id=uuid4(),
            celery_task_id="task-id",
            parent_request_id="req_parent",
        ),
        settings=get_settings(),
        session_factory=session_factory,
    )
