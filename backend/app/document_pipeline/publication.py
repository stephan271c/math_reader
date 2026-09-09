"""Celery publication contracts for document-pipeline work."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any
from uuid import UUID, uuid4

from celery import Celery
from celery.exceptions import OperationalError as CeleryOperationalError

from app.document_pipeline.exceptions import DocumentPipelineDispatchError


PARENT_REQUEST_ID_HEADER = "parent_request_id"
PIPELINE_GENERATION_ID_HEADER = "pipeline_generation_id"
RAG_RUN_TOKEN_HEADER = "rag_run_token"
type PipelineTaskHeaderValue = str | UUID


@dataclass(frozen=True, slots=True)
class EnqueuedPipelineTask:
    """Identity returned after a document-pipeline task is published."""

    pipeline_phase: str
    document_id: UUID
    celery_task_id: str
    parent_request_id: str | None


@dataclass(frozen=True, slots=True)
class PipelineTaskDispatchSpec:
    """Static publication settings for one pipeline phase and queue."""

    pipeline_phase: str
    task_name: str
    queue: str
    dispatch_error_message: str = "Pipeline task could not be dispatched."


def dispatch_pipeline_task(
    *,
    spec: PipelineTaskDispatchSpec,
    celery_app: Celery,
    document_id: UUID,
    expected_generation_id: UUID,
    task_args: Sequence[Any] = (),
    parent_request_id: str | None,
    task_headers: Mapping[str, PipelineTaskHeaderValue] | None = None,
) -> EnqueuedPipelineTask:
    """Publish one document task with its UUID as the first argument."""

    if not isinstance(document_id, UUID):
        raise TypeError("document_id must be a UUID.")
    if not isinstance(expected_generation_id, UUID):
        raise TypeError("expected_generation_id must be a UUID.")
    validated_parent_request_id = validate_optional_parent_request_id(parent_request_id)
    headers: dict[str, PipelineTaskHeaderValue] = (
        {}
        if validated_parent_request_id is None
        else {PARENT_REQUEST_ID_HEADER: validated_parent_request_id}
    )
    headers[PIPELINE_GENERATION_ID_HEADER] = expected_generation_id
    if task_headers is not None:
        if (
            PARENT_REQUEST_ID_HEADER in task_headers
            or PIPELINE_GENERATION_ID_HEADER in task_headers
        ):
            raise ValueError(
                "Pipeline identity headers are owned by dispatch_pipeline_task."
            )
        for name, value in task_headers.items():
            if not isinstance(name, str) or not isinstance(value, str | UUID):
                raise TypeError(
                    "Celery task header names must be strings and values must be "
                    "strings or UUIDs."
                )
        headers.update(task_headers)
    task_id = str(uuid4())
    try:
        celery_app.send_task(
            spec.task_name,
            args=[document_id, *task_args],
            queue=spec.queue,
            headers=headers,
            task_id=task_id,
        )
    except CeleryOperationalError as exc:
        raise DocumentPipelineDispatchError(spec.dispatch_error_message) from exc
    return EnqueuedPipelineTask(
        pipeline_phase=spec.pipeline_phase,
        document_id=document_id,
        celery_task_id=task_id,
        parent_request_id=validated_parent_request_id,
    )


def validate_optional_parent_request_id(parent_request_id: object) -> str | None:
    if parent_request_id is None:
        return None
    if not isinstance(parent_request_id, str):
        raise TypeError("parent_request_id must be a string or None.")
    if parent_request_id.strip() == "":
        raise ValueError("parent_request_id must be a non-empty string or None.")
    return parent_request_id
