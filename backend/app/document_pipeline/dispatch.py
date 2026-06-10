from __future__ import annotations

from typing import Any
from uuid import UUID

from app.core.config import DOCUMENT_PIPELINE_QUEUE_NAME, get_settings
from app.ingestion.extraction_config_handoff import (
    ExtractionConfigReference,
    ExtractionConfigReferencePayload,
)
from app.observability.pipeline import (
    EnqueuedPipelineTask,
    PipelineTaskDispatcher,
    PipelineTaskDispatchSpec,
)

from .tasks import (
    process_document_ocr_task,
    process_document_rag_task,
    process_document_statements_task,
)


settings = get_settings()
pipeline_task_dispatcher = PipelineTaskDispatcher()

OCR_PIPELINE_DISPATCH = PipelineTaskDispatchSpec(
    pipeline_phase="ocr",
    task=process_document_ocr_task,
    queue=DOCUMENT_PIPELINE_QUEUE_NAME,
)

STATEMENT_PIPELINE_DISPATCH = PipelineTaskDispatchSpec(
    pipeline_phase="statement_extraction",
    task=process_document_statements_task,
    queue=DOCUMENT_PIPELINE_QUEUE_NAME,
)

RAG_PIPELINE_DISPATCH = PipelineTaskDispatchSpec(
    pipeline_phase="rag",
    task=process_document_rag_task,
    queue=DOCUMENT_PIPELINE_QUEUE_NAME,
)


def enqueue_document_ocr(
    document_id: UUID | str,
    extraction_config_reference: (
        ExtractionConfigReferencePayload | ExtractionConfigReference | None
    ) = None,
    *,
    parent_request_id: str | None = None,
) -> EnqueuedPipelineTask:
    task_arg = _extraction_config_reference_arg(extraction_config_reference)
    return pipeline_task_dispatcher.dispatch_and_record_sync(
        spec=OCR_PIPELINE_DISPATCH,
        document_id=document_id,
        args=[str(document_id), task_arg],
        parent_request_id=parent_request_id,
        function_name="enqueue_document_ocr",
        settings=settings,
    )


async def async_enqueue_document_ocr(
    document_id: UUID | str,
    extraction_config_reference: (
        ExtractionConfigReferencePayload | ExtractionConfigReference | None
    ) = None,
    *,
    parent_request_id: str | None = None,
) -> EnqueuedPipelineTask:
    task_arg = _extraction_config_reference_arg(extraction_config_reference)
    return await pipeline_task_dispatcher.dispatch_and_record(
        spec=OCR_PIPELINE_DISPATCH,
        document_id=document_id,
        args=[str(document_id), task_arg],
        parent_request_id=parent_request_id,
        settings=settings,
    )


def enqueue_document_statements(
    document_id: UUID | str,
    extraction_config_reference: (
        ExtractionConfigReferencePayload | ExtractionConfigReference
    ),
    force_refresh: bool = False,
    *,
    parent_request_id: str | None = None,
) -> EnqueuedPipelineTask:
    task_arg = _extraction_config_reference_arg(extraction_config_reference)
    if task_arg is None:
        raise ValueError(
            "Statement extraction requires an extraction config reference."
        )
    return pipeline_task_dispatcher.dispatch_and_record_sync(
        spec=STATEMENT_PIPELINE_DISPATCH,
        document_id=document_id,
        args=_document_statements_args(document_id, task_arg, force_refresh),
        parent_request_id=parent_request_id,
        function_name="enqueue_document_statements",
        settings=settings,
    )


async def async_enqueue_document_statements(
    document_id: UUID | str,
    extraction_config_reference: (
        ExtractionConfigReferencePayload | ExtractionConfigReference
    ),
    force_refresh: bool = False,
    *,
    parent_request_id: str | None = None,
) -> EnqueuedPipelineTask:
    task_arg = _extraction_config_reference_arg(extraction_config_reference)
    if task_arg is None:
        raise ValueError(
            "Statement extraction requires an extraction config reference."
        )
    return await pipeline_task_dispatcher.dispatch_and_record(
        spec=STATEMENT_PIPELINE_DISPATCH,
        document_id=document_id,
        args=_document_statements_args(document_id, task_arg, force_refresh),
        parent_request_id=parent_request_id,
        settings=settings,
    )


def enqueue_document_rag(
    document_id: UUID | str,
    *,
    parent_request_id: str | None = None,
) -> EnqueuedPipelineTask:
    return pipeline_task_dispatcher.dispatch_and_record_sync(
        spec=RAG_PIPELINE_DISPATCH,
        document_id=document_id,
        args=[str(document_id)],
        parent_request_id=parent_request_id,
        function_name="enqueue_document_rag",
        settings=settings,
    )


async def async_enqueue_document_rag(
    document_id: UUID | str,
    *,
    parent_request_id: str | None = None,
) -> EnqueuedPipelineTask:
    return await pipeline_task_dispatcher.dispatch_and_record(
        spec=RAG_PIPELINE_DISPATCH,
        document_id=document_id,
        args=[str(document_id)],
        parent_request_id=parent_request_id,
        settings=settings,
    )


def _document_statements_args(
    document_id: UUID | str,
    extraction_config_reference: ExtractionConfigReferencePayload,
    force_refresh: bool,
) -> list[Any]:
    args: list[Any] = [str(document_id), extraction_config_reference]
    if force_refresh:
        args.append(force_refresh)
    return args


def _extraction_config_reference_arg(
    reference: ExtractionConfigReferencePayload | ExtractionConfigReference | None,
) -> ExtractionConfigReferencePayload | None:
    if reference is None:
        return None
    if isinstance(reference, ExtractionConfigReference):
        return reference.to_task_arg()
    return ExtractionConfigReference.from_task_arg(reference).to_task_arg()
