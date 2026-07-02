"""Celery enqueue boundary for document pipeline phases.

Helpers normalize document IDs and scrub extraction-config references into
serializable task arguments before a payload leaves the application process.
"""

from __future__ import annotations

from typing import Any
from uuid import UUID

from app.core.config import DOCUMENT_PIPELINE_QUEUE_NAME, get_settings
from app.document_pipeline.flow import PipelinePhase
from app.ingestion.extraction_config_handoff import (
    DatabaseExtractionConfigReference,
    EnvironmentExtractionConfigReference,
    ExtractionConfigReferencePayload,
    parse_extraction_config_reference,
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


# Dispatch specs are the single map from pipeline phase to Celery task, queue,
# and user-visible dispatch error. Phase-specific args stay in the helpers below.
OCR_PIPELINE_DISPATCH = PipelineTaskDispatchSpec(
    pipeline_phase=PipelinePhase.OCR.value,
    task=process_document_ocr_task,
    queue=DOCUMENT_PIPELINE_QUEUE_NAME,
    dispatch_error_message="Document OCR task could not be dispatched.",
)

STATEMENT_PIPELINE_DISPATCH = PipelineTaskDispatchSpec(
    pipeline_phase=PipelinePhase.STATEMENT_EXTRACTION.value,
    task=process_document_statements_task,
    queue=DOCUMENT_PIPELINE_QUEUE_NAME,
    dispatch_error_message=(
        "Document statement extraction task could not be dispatched."
    ),
)

RAG_PIPELINE_DISPATCH = PipelineTaskDispatchSpec(
    pipeline_phase=PipelinePhase.RAG.value,
    task=process_document_rag_task,
    queue=DOCUMENT_PIPELINE_QUEUE_NAME,
    dispatch_error_message="Document RAG task could not be dispatched.",
)


def enqueue_document_ocr(
    document_id: UUID | str,
    extraction_config_reference: (
        ExtractionConfigReferencePayload
        | DatabaseExtractionConfigReference
        | EnvironmentExtractionConfigReference
        | None
    ) = None,
    *,
    parent_request_id: str | None = None,
) -> EnqueuedPipelineTask:
    """Enqueue OCR and carry an optional config reference for later phases."""

    task_arg = _extraction_config_reference_arg(extraction_config_reference)
    return pipeline_task_dispatcher.dispatch_and_record_sync(
        spec=OCR_PIPELINE_DISPATCH,
        document_id=document_id,
        args=[str(document_id), task_arg],
        parent_request_id=parent_request_id,
        settings=settings,
    )


async def async_enqueue_document_ocr(
    document_id: UUID | str,
    extraction_config_reference: (
        ExtractionConfigReferencePayload
        | DatabaseExtractionConfigReference
        | EnvironmentExtractionConfigReference
        | None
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
        ExtractionConfigReferencePayload
        | DatabaseExtractionConfigReference
        | EnvironmentExtractionConfigReference
    ),
    force_refresh: bool = False,
    *,
    parent_request_id: str | None = None,
) -> EnqueuedPipelineTask:
    """Enqueue statement extraction with the required worker config reference."""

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
        settings=settings,
    )


async def async_enqueue_document_statements(
    document_id: UUID | str,
    extraction_config_reference: (
        ExtractionConfigReferencePayload
        | DatabaseExtractionConfigReference
        | EnvironmentExtractionConfigReference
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
    """Enqueue RAG indexing, whose task input is only the document identity."""

    return pipeline_task_dispatcher.dispatch_and_record_sync(
        spec=RAG_PIPELINE_DISPATCH,
        document_id=document_id,
        args=[str(document_id)],
        parent_request_id=parent_request_id,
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


async def async_enqueue_pipeline_phase(
    phase: PipelinePhase | str,
    *,
    document_id: UUID | str,
    extraction_config_reference: (
        ExtractionConfigReferencePayload
        | DatabaseExtractionConfigReference
        | EnvironmentExtractionConfigReference
        | None
    ) = None,
    parent_request_id: str | None = None,
) -> EnqueuedPipelineTask:
    """Dispatch a transition-selected phase with phase-specific validation."""

    resolved_phase = PipelinePhase(phase)
    if resolved_phase == PipelinePhase.OCR:
        return await async_enqueue_document_ocr(
            document_id,
            extraction_config_reference,
            parent_request_id=parent_request_id,
        )
    if resolved_phase == PipelinePhase.STATEMENT_EXTRACTION:
        if extraction_config_reference is None:
            raise ValueError(
                "Statement extraction requires an extraction config reference."
            )
        return await async_enqueue_document_statements(
            document_id,
            extraction_config_reference,
            parent_request_id=parent_request_id,
        )
    if resolved_phase == PipelinePhase.RAG:
        return await async_enqueue_document_rag(
            document_id,
            parent_request_id=parent_request_id,
        )
    raise ValueError(f"Unsupported document pipeline phase: {phase!r}")


def _document_statements_args(
    document_id: UUID | str,
    extraction_config_reference: ExtractionConfigReferencePayload,
    force_refresh: bool,
) -> list[Any]:
    args: list[Any] = [str(document_id), extraction_config_reference]
    # Ordinary queue payloads keep the two-argument shape; only forced reruns
    # need the third argument.
    if force_refresh:
        args.append(force_refresh)
    return args


def _extraction_config_reference_arg(
    reference: (
        ExtractionConfigReferencePayload
        | DatabaseExtractionConfigReference
        | EnvironmentExtractionConfigReference
        | None
    ),
) -> ExtractionConfigReferencePayload | None:
    """Return the safe task payload for a config reference.

    Parsing typed and raw references here strips fields that workers must not
    receive, such as resolved provider credentials.
    """

    if reference is None:
        return None
    if isinstance(
        reference,
        (DatabaseExtractionConfigReference, EnvironmentExtractionConfigReference),
    ):
        return reference.to_task_arg()
    return parse_extraction_config_reference(reference).to_task_arg()
