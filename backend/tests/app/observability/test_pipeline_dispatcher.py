from __future__ import annotations

from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest
from kombu.exceptions import OperationalError as KombuOperationalError

from app.document_pipeline.exceptions import DocumentPipelineDispatchError
import app.observability.pipeline as pipeline
from app.observability.pipeline import EnqueuedPipelineTask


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

    return pipeline.PipelineTaskDispatcher().dispatch(
        spec=pipeline.PipelineTaskDispatchSpec(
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
        ("req_parent", {pipeline.PARENT_REQUEST_ID_HEADER: "req_parent"}),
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
        pipeline.PipelineTaskDispatcher().dispatch(
            spec=pipeline.PipelineTaskDispatchSpec(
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
        pipeline.PipelineTaskDispatcher().dispatch(
            spec=pipeline.PipelineTaskDispatchSpec(
                pipeline_phase="ocr",
                task=SimpleNamespace(apply_async=apply_async),
                queue="document-pipeline",
            ),
            document_id=uuid4(),
            args=["document-id"],
            parent_request_id=None,
        )
