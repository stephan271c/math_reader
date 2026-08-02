from __future__ import annotations

from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest
from kombu.exceptions import OperationalError as KombuOperationalError

from app.document_pipeline.exceptions import DocumentPipelineDispatchError
import app.document_pipeline.publication as publication
from app.document_pipeline.publication import EnqueuedPipelineTask
import app.document_pipeline.tasks as pipeline_tasks
import app.observability.pipeline as pipeline_observability
from tests.app.apply_async_capture import ApplyAsyncCapture


def _publisher(session_factory):
    return pipeline_tasks.build_celery_document_pipeline_publisher(
        session_factory,
        pipeline_tasks.settings,
    )


def _dispatch_result(
    celery_result: object,
    *,
    parent_request_id: object = None,
    captured_headers: list[dict[str, str]] | None = None,
    captured_task_ids: list[str] | None = None,
) -> EnqueuedPipelineTask:
    def apply_async(*, args, queue, headers, task_id):
        if captured_headers is not None:
            captured_headers.append(headers)
        if captured_task_ids is not None:
            captured_task_ids.append(task_id)
        return celery_result

    return publication.dispatch_pipeline_task(
        spec=publication.PipelineTaskDispatchSpec(
            pipeline_phase="ocr",
            task=SimpleNamespace(apply_async=apply_async),
            queue="document-pipeline",
        ),
        document_id=uuid4(),
        args=["document-id"],
        parent_request_id=parent_request_id,  # type: ignore[arg-type]
    )


@pytest.mark.parametrize(
    ("parent_request_id", "error_type"),
    [
        (123, TypeError),
        ("", ValueError),
        ("   ", ValueError),
    ],
)
def test_dispatch_rejects_malformed_parent_request_id_before_enqueue(
    parent_request_id: object,
    error_type: type[Exception],
) -> None:
    captured_headers: list[dict[str, str]] = []

    with pytest.raises(error_type, match="parent_request_id"):
        _dispatch_result(
            SimpleNamespace(id="task-id"),
            parent_request_id=parent_request_id,
            captured_headers=captured_headers,
        )

    assert captured_headers == []


@pytest.mark.parametrize(
    ("parent_request_id", "expected_headers"),
    [
        (None, {}),
        (
            "req_parent",
            {publication.PARENT_REQUEST_ID_HEADER: "req_parent"},
        ),
    ],
)
def test_dispatch_preserves_parent_request_id_in_headers_and_result(
    parent_request_id: str | None,
    expected_headers: dict[str, str],
) -> None:
    captured_headers: list[dict[str, str]] = []

    dispatch = _dispatch_result(
        SimpleNamespace(id="task-id"),
        parent_request_id=parent_request_id,
        captured_headers=captured_headers,
    )

    assert captured_headers == [expected_headers]
    assert dispatch.parent_request_id == parent_request_id


@pytest.mark.parametrize(
    "celery_result",
    [
        SimpleNamespace(),
        SimpleNamespace(id=None),
        SimpleNamespace(id=""),
        SimpleNamespace(id="   "),
        SimpleNamespace(id=123),
    ],
)
def test_dispatch_uses_preassigned_task_id_independently_of_result(
    celery_result,
) -> None:
    captured_task_ids: list[str] = []

    dispatch = _dispatch_result(
        celery_result,
        captured_task_ids=captured_task_ids,
    )

    assert captured_task_ids == [dispatch.celery_task_id]
    assert str(UUID(dispatch.celery_task_id)) == dispatch.celery_task_id


def test_dispatch_translates_apply_async_transport_errors() -> None:
    def apply_async(*, args, queue, headers, task_id):
        del args, queue, headers, task_id
        raise KombuOperationalError("redis unavailable")

    with pytest.raises(
        DocumentPipelineDispatchError,
        match="custom dispatch failure",
    ) as exc_info:
        publication.dispatch_pipeline_task(
            spec=publication.PipelineTaskDispatchSpec(
                pipeline_phase="ocr",
                task=SimpleNamespace(apply_async=apply_async),
                queue="document-pipeline",
                dispatch_error_message="custom dispatch failure",
            ),
            document_id=uuid4(),
            args=["document-id"],
            parent_request_id=None,
        )

    assert isinstance(exc_info.value.__cause__, KombuOperationalError)


def test_dispatch_does_not_translate_non_transport_apply_async_errors() -> None:
    def apply_async(*, args, queue, headers, task_id):
        del args, queue, headers, task_id
        raise TypeError("bad task payload")

    with pytest.raises(TypeError, match="bad task payload"):
        publication.dispatch_pipeline_task(
            spec=publication.PipelineTaskDispatchSpec(
                pipeline_phase="ocr",
                task=SimpleNamespace(apply_async=apply_async),
                queue="document-pipeline",
            ),
            document_id=uuid4(),
            args=["document-id"],
            parent_request_id=None,
        )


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
        pipeline_observability,
        "async_record_pipeline_enqueue_event",
        fake_record_enqueue,
    )

    extraction_config_reference = {"kind": "database", "config_id": str(uuid4())}
    result = await _publisher(session_factory).dispatch_ocr(
        document_id,
        extraction_config_reference,
        parent_request_id="req_current",
    )

    assert apply_async.calls + calls == ["apply_async", "record_enqueue"]
    assert apply_async.headers == {publication.PARENT_REQUEST_ID_HEADER: "req_current"}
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
    monkeypatch.setattr(
        pipeline_observability,
        "async_record_pipeline_enqueue_event",
        record_enqueue,
    )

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
        ("ocr", pipeline_tasks.process_document_ocr_task),
        (
            "statement_extraction",
            pipeline_tasks.process_document_statements_task,
        ),
        ("rag", pipeline_tasks.process_document_rag_task),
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
        pipeline_observability,
        "async_record_pipeline_enqueue_event",
        fake_record_enqueue,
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
        pipeline_observability,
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
        publication.PARENT_REQUEST_ID_HEADER: "req_current",
        publication.RAG_RUN_TOKEN_HEADER: str(run_token),
    }
    assert isinstance(result, EnqueuedPipelineTask)
    assert result.document_id == document_id
    assert result.celery_task_id == apply_async.task_id
    assert result.parent_request_id == "req_current"
    assert result.pipeline_phase == "rag"
    assert captured == {}
