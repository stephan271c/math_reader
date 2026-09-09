from __future__ import annotations

from types import SimpleNamespace
from uuid import UUID, uuid4

from celery.exceptions import OperationalError as CeleryOperationalError
import pytest

from app.document_pipeline.task_names import (
    DOCUMENT_OCR_TASK_NAME,
    DOCUMENT_STATEMENTS_TASK_NAME,
    DOCUMENT_RAG_TASK_NAME,
)
from tests.app.task_publication import patch_task_publication

from app.document_pipeline.exceptions import DocumentPipelineDispatchError
import app.document_pipeline.publication as publication
from app.document_pipeline.publication import EnqueuedPipelineTask
from app.documents.enums import DocumentStatus
from app.documents.models import Document
from app.core.config import get_settings
from app.document_pipeline.composition import build_celery_document_pipeline_publisher
import app.observability.pipeline as pipeline_observability
from tests.app.apply_async_capture import ApplyAsyncCapture
from tests.app.extraction_reference_fixtures import emergency_extraction_reference


def _publisher(session_factory):
    return build_celery_document_pipeline_publisher(
        session_factory,
        get_settings(),
    )


def _dispatch_result(
    celery_result: object,
    *,
    document_id: UUID | None = None,
    task_args: list[object] | None = None,
    task_headers: dict[str, str | UUID] | None = None,
    captured_args: list[list[object]] | None = None,
    parent_request_id: object = None,
    captured_headers: list[dict[str, str]] | None = None,
    captured_task_ids: list[str] | None = None,
    pipeline_generation_id: UUID | None = None,
) -> EnqueuedPipelineTask:
    def send_task(name, *, args, queue, headers, task_id):
        assert name == DOCUMENT_OCR_TASK_NAME
        if captured_args is not None:
            captured_args.append(args)
        if captured_headers is not None:
            captured_headers.append(headers)
        if captured_task_ids is not None:
            captured_task_ids.append(task_id)
        return celery_result

    return publication.dispatch_pipeline_task(
        celery_app=SimpleNamespace(send_task=send_task),
        spec=publication.PipelineTaskDispatchSpec(
            pipeline_phase="ocr",
            task_name=DOCUMENT_OCR_TASK_NAME,
            queue="document-pipeline",
        ),
        document_id=document_id or uuid4(),
        expected_generation_id=pipeline_generation_id or uuid4(),
        task_args=task_args or (),
        parent_request_id=parent_request_id,  # type: ignore[arg-type]
        task_headers=task_headers,
    )


def test_dispatch_uses_one_document_identity_for_payload_and_result() -> None:
    document_id = uuid4()
    captured_args: list[list[object]] = []

    dispatch = _dispatch_result(
        SimpleNamespace(id="task-id"),
        document_id=document_id,
        task_args=["phase-argument"],
        captured_args=captured_args,
    )

    assert captured_args == [[document_id, "phase-argument"]]
    assert dispatch.document_id == document_id


def test_dispatch_rejects_untyped_document_identity_before_enqueue() -> None:
    captured_args: list[list[object]] = []

    with pytest.raises(TypeError, match="document_id must be a UUID"):
        _dispatch_result(
            SimpleNamespace(id="task-id"),
            document_id="not-a-uuid",  # type: ignore[arg-type]
            captured_args=captured_args,
        )

    assert captured_args == []


def test_dispatch_rejects_task_header_that_overrides_parent_request_id() -> None:
    captured_args: list[list[object]] = []

    with pytest.raises(ValueError, match="owned by dispatch_pipeline_task"):
        _dispatch_result(
            SimpleNamespace(id="task-id"),
            parent_request_id="req_canonical",
            task_headers={publication.PARENT_REQUEST_ID_HEADER: "req_override"},
            captured_args=captured_args,
        )

    assert captured_args == []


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
    generation_id = uuid4()

    dispatch = _dispatch_result(
        SimpleNamespace(id="task-id"),
        parent_request_id=parent_request_id,
        captured_headers=captured_headers,
        pipeline_generation_id=generation_id,
    )

    assert captured_headers == [
        {
            **expected_headers,
            publication.PIPELINE_GENERATION_ID_HEADER: generation_id,
        }
    ]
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
    def send_task(name, *, args, queue, headers, task_id):
        assert name == DOCUMENT_OCR_TASK_NAME
        del args, queue, headers, task_id
        raise CeleryOperationalError("redis unavailable")

    with pytest.raises(
        DocumentPipelineDispatchError,
        match="custom dispatch failure",
    ) as exc_info:
        publication.dispatch_pipeline_task(
            celery_app=SimpleNamespace(send_task=send_task),
            spec=publication.PipelineTaskDispatchSpec(
                pipeline_phase="ocr",
                task_name=DOCUMENT_OCR_TASK_NAME,
                queue="document-pipeline",
                dispatch_error_message="custom dispatch failure",
            ),
            document_id=uuid4(),
            expected_generation_id=uuid4(),
            task_args=["phase-argument"],
            parent_request_id=None,
        )

    assert isinstance(exc_info.value.__cause__, CeleryOperationalError)


def test_dispatch_does_not_translate_non_transport_apply_async_errors() -> None:
    def send_task(name, *, args, queue, headers, task_id):
        assert name == DOCUMENT_OCR_TASK_NAME
        del args, queue, headers, task_id
        raise TypeError("bad task payload")

    with pytest.raises(TypeError, match="bad task payload"):
        publication.dispatch_pipeline_task(
            celery_app=SimpleNamespace(send_task=send_task),
            spec=publication.PipelineTaskDispatchSpec(
                pipeline_phase="ocr",
                task_name=DOCUMENT_OCR_TASK_NAME,
                queue="document-pipeline",
            ),
            document_id=uuid4(),
            expected_generation_id=uuid4(),
            task_args=["phase-argument"],
            parent_request_id=None,
        )


async def test_statement_dispatch_records_live_task_ownership(
    session_factory,
    app_factory,
    monkeypatch,
) -> None:
    document_id = await app_factory.create_document(status=DocumentStatus.ocr_ready)
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        generation_id = document.pipeline_generation_id

    apply_async = ApplyAsyncCapture()
    patch_task_publication(monkeypatch, DOCUMENT_STATEMENTS_TASK_NAME, apply_async)

    dispatch = await _publisher(session_factory).dispatch_statements(
        document_id,
        emergency_extraction_reference().to_task_arg(),
        expected_generation_id=generation_id,
        parent_request_id=None,
    )

    async with session_factory() as session:
        stored = await session.get(Document, document_id)
    assert stored is not None
    assert stored.status == DocumentStatus.statements_pending
    assert stored.statement_extraction_task_id == dispatch.celery_task_id
    assert stored.statement_extraction_active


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

    patch_task_publication(monkeypatch, DOCUMENT_OCR_TASK_NAME, apply_async)
    monkeypatch.setattr(
        pipeline_observability,
        "async_record_pipeline_enqueue_event",
        fake_record_enqueue,
    )

    extraction_config_reference = {
        "provider_slug": "openai",
        "remote_model_id": "gpt-test",
        "chunk_limit": 10_000,
        "reasoning_effort": None,
        "api_protocol": "chat_completions",
        "reasoning_control_kind": None,
    }
    result = await _publisher(session_factory).dispatch_ocr(
        document_id,
        extraction_config_reference,
        expected_generation_id=(generation_id := uuid4()),
        parent_request_id="req_current",
    )

    assert apply_async.calls + calls == ["apply_async", "record_enqueue"]
    assert apply_async.headers == {
        publication.PARENT_REQUEST_ID_HEADER: "req_current",
        publication.PIPELINE_GENERATION_ID_HEADER: generation_id,
    }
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
    apply_async = ApplyAsyncCapture(error=CeleryOperationalError("redis unavailable"))

    async def record_enqueue(**_kwargs):
        calls.append("record_enqueue")

    patch_task_publication(monkeypatch, DOCUMENT_OCR_TASK_NAME, apply_async)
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
            expected_generation_id=uuid4(),
            parent_request_id=None,
        )

    assert isinstance(exc_info.value.__cause__, CeleryOperationalError)
    assert apply_async.calls + calls == ["apply_async"]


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

    patch_task_publication(monkeypatch, DOCUMENT_RAG_TASK_NAME, apply_async)
    monkeypatch.setattr(
        pipeline_observability,
        "async_record_pipeline_enqueue_event",
        fake_async_recording,
    )

    result = await _publisher(session_factory).dispatch_rag(
        document_id,
        run_token=run_token,
        expected_generation_id=(generation_id := uuid4()),
        parent_request_id="req_current",
    )

    assert apply_async.args == [document_id]
    assert apply_async.queue == "math_reader.ocr"
    assert apply_async.headers == {
        publication.PARENT_REQUEST_ID_HEADER: "req_current",
        publication.PIPELINE_GENERATION_ID_HEADER: generation_id,
        publication.RAG_RUN_TOKEN_HEADER: run_token,
    }
    assert isinstance(result, EnqueuedPipelineTask)
    assert result.document_id == document_id
    assert result.celery_task_id == apply_async.task_id
    assert result.parent_request_id == "req_current"
    assert result.pipeline_phase == "rag"
    assert captured == {}
