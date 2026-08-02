"""Celery publication contracts for document-pipeline work."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any
from uuid import UUID, uuid4

from kombu.exceptions import OperationalError as KombuOperationalError

from app.document_pipeline.exceptions import DocumentPipelineDispatchError


PARENT_REQUEST_ID_HEADER = "parent_request_id"
RAG_RUN_TOKEN_HEADER = "rag_run_token"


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
    task: Any
    queue: str
    dispatch_error_message: str = "Pipeline task could not be dispatched."


def dispatch_pipeline_task(
    *,
    spec: PipelineTaskDispatchSpec,
    document_id: UUID | str,
    args: list[Any],
    parent_request_id: str | None,
    extra_headers: Mapping[str, str] | None = None,
) -> EnqueuedPipelineTask:
    """Publish one task and return its preassigned document-pipeline identity."""

    parsed_document_id = parse_document_uuid(document_id)
    validated_parent_request_id = validate_optional_parent_request_id(parent_request_id)
    headers: dict[str, str] = (
        {}
        if validated_parent_request_id is None
        else {PARENT_REQUEST_ID_HEADER: validated_parent_request_id}
    )
    if extra_headers is not None:
        headers.update(extra_headers)
    task_id = str(uuid4())
    try:
        spec.task.apply_async(
            args=args,
            queue=spec.queue,
            headers=headers,
            task_id=task_id,
        )
    except KombuOperationalError as exc:
        raise DocumentPipelineDispatchError(spec.dispatch_error_message) from exc
    return EnqueuedPipelineTask(
        pipeline_phase=spec.pipeline_phase,
        document_id=parsed_document_id,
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


def parse_document_uuid(document_id: UUID | str) -> UUID:
    if isinstance(document_id, UUID):
        return document_id
    try:
        return UUID(str(document_id))
    except (TypeError, ValueError, AttributeError):
        raise ValueError(f"Invalid document_id UUID: {document_id!r}.") from None
