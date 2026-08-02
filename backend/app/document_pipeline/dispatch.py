"""Celery enqueue boundary for document pipeline phases.

Helpers serialize typed document IDs and scrub extraction-config references
before a payload leaves the application process.
"""

from __future__ import annotations

import logging
from typing import Any
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import DOCUMENT_PIPELINE_QUEUE_NAME, Settings
from app.document_pipeline.flow import PipelinePhase
from app.document_pipeline.publication import (
    EnqueuedPipelineTask,
    PipelineTaskDispatchSpec,
    RAG_RUN_TOKEN_HEADER,
    dispatch_pipeline_task,
)
from app.document_pipeline.state import DocumentPipelineDocumentMissing
from app.documents.models import Document
from app.ingestion.extraction_config_handoff import (
    DatabaseExtractionConfigReference,
    EnvironmentExtractionConfigReference,
    ExtractionConfigReferencePayload,
    parse_extraction_config_reference,
)
import app.observability.pipeline as pipeline_observability


logger = logging.getLogger(__name__)


class CeleryDocumentPipelinePublisher:
    """Publish pipeline work and record enqueue telemetry with app-owned state."""

    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        settings: Settings,
        *,
        ocr_task: Any,
        statement_task: Any,
        rag_task: Any,
    ) -> None:
        self.session_factory = session_factory
        self.settings = settings
        self.ocr_dispatch = PipelineTaskDispatchSpec(
            pipeline_phase=PipelinePhase.OCR.value,
            task=ocr_task,
            queue=DOCUMENT_PIPELINE_QUEUE_NAME,
            dispatch_error_message="Document OCR task could not be dispatched.",
        )
        self.statement_dispatch = PipelineTaskDispatchSpec(
            pipeline_phase=PipelinePhase.STATEMENT_EXTRACTION.value,
            task=statement_task,
            queue=DOCUMENT_PIPELINE_QUEUE_NAME,
            dispatch_error_message=(
                "Document statement extraction task could not be dispatched."
            ),
        )
        self.rag_dispatch = PipelineTaskDispatchSpec(
            pipeline_phase=PipelinePhase.RAG.value,
            task=rag_task,
            queue=DOCUMENT_PIPELINE_QUEUE_NAME,
            dispatch_error_message="Document RAG task could not be dispatched.",
        )

    async def dispatch_ocr(
        self,
        document_id: UUID,
        extraction_config_reference: (
            DatabaseExtractionConfigReference
            | EnvironmentExtractionConfigReference
            | None
        ),
        *,
        expected_pipeline_generation_id: UUID | None = None,
        parent_request_id: str | None,
    ) -> EnqueuedPipelineTask:
        generation_id = await self._resolve_generation(
            document_id, expected_pipeline_generation_id
        )
        dispatch = dispatch_pipeline_task(
            spec=self.ocr_dispatch,
            document_id=document_id,
            expected_pipeline_generation_id=generation_id,
            task_args=[_extraction_config_reference_arg(extraction_config_reference)],
            parent_request_id=parent_request_id,
        )
        await self.observe_enqueue_best_effort(dispatch)
        return dispatch

    async def dispatch_statements(
        self,
        document_id: UUID,
        extraction_config_reference: (
            ExtractionConfigReferencePayload
            | DatabaseExtractionConfigReference
            | EnvironmentExtractionConfigReference
        ),
        *,
        force_refresh: bool,
        expected_pipeline_generation_id: UUID | None = None,
        parent_request_id: str | None,
    ) -> EnqueuedPipelineTask:
        task_arg = _extraction_config_reference_arg(extraction_config_reference)
        if task_arg is None:
            raise ValueError(
                "Statement extraction requires an extraction config reference."
            )
        generation_id = await self._resolve_generation(
            document_id, expected_pipeline_generation_id
        )
        dispatch = dispatch_pipeline_task(
            spec=self.statement_dispatch,
            document_id=document_id,
            expected_pipeline_generation_id=generation_id,
            task_args=_statement_task_args(task_arg, force_refresh),
            parent_request_id=parent_request_id,
        )
        await self.observe_enqueue_best_effort(dispatch)
        return dispatch

    async def dispatch_rag(
        self,
        document_id: UUID,
        *,
        run_token: UUID,
        expected_pipeline_generation_id: UUID | None = None,
        parent_request_id: str | None,
    ) -> EnqueuedPipelineTask:
        generation_id = await self._resolve_generation(
            document_id, expected_pipeline_generation_id
        )
        return dispatch_pipeline_task(
            spec=self.rag_dispatch,
            document_id=document_id,
            expected_pipeline_generation_id=generation_id,
            parent_request_id=parent_request_id,
            task_headers={RAG_RUN_TOKEN_HEADER: run_token},
        )

    async def _resolve_generation(
        self,
        document_id: UUID,
        expected_pipeline_generation_id: UUID | None,
    ) -> UUID:
        if expected_pipeline_generation_id is not None:
            return expected_pipeline_generation_id
        async with self.session_factory() as session:
            generation_id = await session.scalar(
                select(Document.pipeline_generation_id).where(
                    Document.id == document_id
                )
            )
        if generation_id is None:
            raise DocumentPipelineDocumentMissing(
                f"Document {document_id} was not found."
            )
        return generation_id

    async def observe_enqueue_best_effort(
        self,
        dispatch: EnqueuedPipelineTask,
    ) -> None:
        """Observe an already-published task without changing publication truth."""

        try:
            await pipeline_observability.async_record_pipeline_enqueue_event(
                enqueued_task=dispatch,
                settings=self.settings,
                session_factory=self.session_factory,
            )
        except Exception:
            logger.warning(
                "Failed to observe published %s task %s enqueue.",
                dispatch.pipeline_phase,
                dispatch.celery_task_id,
                exc_info=True,
            )


def _statement_task_args(
    extraction_config_reference: ExtractionConfigReferencePayload,
    force_refresh: bool,
) -> list[Any]:
    args: list[Any] = [extraction_config_reference]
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
