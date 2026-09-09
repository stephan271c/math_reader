"""Celery enqueue boundary for document pipeline phases.

Helpers serialize typed document IDs and scrub extraction-config references
before a payload leaves the application process.
"""

from __future__ import annotations

from datetime import datetime, timedelta
import logging
from uuid import UUID

from celery import Celery
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import DOCUMENT_PIPELINE_QUEUE_NAME, Settings
from app.document_pipeline.flow import PipelinePhase
from app.document_pipeline.publication import (
    EnqueuedPipelineTask,
    PipelineTaskDispatchSpec,
    RAG_RUN_TOKEN_HEADER,
    dispatch_pipeline_task,
)
from app.document_pipeline.task_names import (
    DOCUMENT_OCR_TASK_NAME,
    DOCUMENT_STATEMENTS_TASK_NAME,
    DOCUMENT_METADATA_TASK_NAME,
    DOCUMENT_RAG_TASK_NAME,
)
from app.document_pipeline.state import DocumentPipelineStateService
from app.ingestion.extraction_config_handoff import (
    ExtractionConfigReference,
    ExtractionConfigReferencePayload,
    admit_statement_extraction_reference,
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
        celery_app: Celery,
    ) -> None:
        self.celery_app = celery_app
        self.session_factory = session_factory
        self.settings = settings
        self.ocr_dispatch = PipelineTaskDispatchSpec(
            pipeline_phase=PipelinePhase.OCR.value,
            task_name=DOCUMENT_OCR_TASK_NAME,
            queue=DOCUMENT_PIPELINE_QUEUE_NAME,
            dispatch_error_message="Document OCR task could not be dispatched.",
        )
        self.statement_dispatch = PipelineTaskDispatchSpec(
            pipeline_phase=PipelinePhase.STATEMENT_EXTRACTION.value,
            task_name=DOCUMENT_STATEMENTS_TASK_NAME,
            queue=DOCUMENT_PIPELINE_QUEUE_NAME,
            dispatch_error_message=(
                "Document statement extraction task could not be dispatched."
            ),
        )
        self.metadata_dispatch = PipelineTaskDispatchSpec(
            pipeline_phase=PipelinePhase.DOCUMENT_METADATA.value,
            task_name=DOCUMENT_METADATA_TASK_NAME,
            queue=DOCUMENT_PIPELINE_QUEUE_NAME,
            dispatch_error_message="Document metadata task could not be dispatched.",
        )
        self.rag_dispatch = PipelineTaskDispatchSpec(
            pipeline_phase=PipelinePhase.RAG.value,
            task_name=DOCUMENT_RAG_TASK_NAME,
            queue=DOCUMENT_PIPELINE_QUEUE_NAME,
            dispatch_error_message="Document RAG task could not be dispatched.",
        )

    async def dispatch_ocr(
        self,
        document_id: UUID,
        extraction_config_reference: ExtractionConfigReference | None,
        *,
        expected_generation_id: UUID,
        parent_request_id: str | None,
    ) -> EnqueuedPipelineTask:
        dispatch = dispatch_pipeline_task(
            celery_app=self.celery_app,
            spec=self.ocr_dispatch,
            document_id=document_id,
            expected_generation_id=expected_generation_id,
            task_args=[_extraction_config_reference_arg(extraction_config_reference)],
            parent_request_id=parent_request_id,
        )
        await self.observe_enqueue_best_effort(dispatch)
        return dispatch

    async def record_statement_dispatch_best_effort(
        self,
        dispatch: EnqueuedPipelineTask,
        *,
        expected_generation_id: UUID,
    ) -> None:
        """Make successfully published statement work visible as active."""

        # Keep queued work owned through one full task time limit. Once the task
        # starts it replaces this with the short renewable worker lease.
        lease_seconds = self.settings.statement_task_time_limit_seconds + int(
            timedelta(minutes=5).total_seconds()
        )
        try:
            async with self.session_factory() as session:
                await DocumentPipelineStateService(
                    session
                ).claim_statement_extraction_task(
                    document_id=dispatch.document_id,
                    expected_generation_id=expected_generation_id,
                    celery_task_id=dispatch.celery_task_id,
                    lease_seconds=lease_seconds,
                    checkpoint_retention=timedelta(
                        hours=self.settings.processing_checkpoint_retention_hours
                    ),
                    renew_same_task=False,
                )
                await session.commit()
        except Exception:
            # Publication already succeeded. The worker claims the same lease
            # when it starts, so bookkeeping failure must not be reported as an
            # enqueue failure or overwrite publication truth.
            logger.warning(
                "Failed to record published statement task %s ownership.",
                dispatch.celery_task_id,
            )

    async def dispatch_statements(
        self,
        document_id: UUID,
        extraction_config_reference: (
            ExtractionConfigReferencePayload | ExtractionConfigReference
        ),
        *,
        expected_generation_id: UUID,
        parent_request_id: str | None,
    ) -> EnqueuedPipelineTask:
        task_arg = _extraction_config_reference_arg(extraction_config_reference)
        if task_arg is None:
            raise ValueError(
                "Statement extraction requires an extraction config reference."
            )
        async with self.session_factory() as session:
            document = await DocumentPipelineStateService(
                session
            ).mark_statement_extraction_pending_if_resumable(
                document_id,
                expected_generation_id=expected_generation_id,
                extraction_config_reference=task_arg,
            )
            if document is None:
                raise ValueError(
                    "Statement extraction requires a resumable document state."
                )
            if document.statement_extraction_config_reference_json != task_arg:
                raise ValueError(
                    "Statement republish must reuse the admitted extraction reference."
                )
            await session.commit()
        dispatch = dispatch_pipeline_task(
            celery_app=self.celery_app,
            spec=self.statement_dispatch,
            document_id=document_id,
            expected_generation_id=expected_generation_id,
            task_args=[task_arg],
            parent_request_id=parent_request_id,
        )
        await self.record_statement_dispatch_best_effort(
            dispatch,
            expected_generation_id=expected_generation_id,
        )
        await self.observe_enqueue_best_effort(dispatch)
        return dispatch

    async def dispatch_metadata(
        self,
        document_id: UUID,
        extraction_config_reference: ExtractionConfigReferencePayload
        | ExtractionConfigReference,
        *,
        expected_generation_id: UUID,
        parent_request_id: str | None,
        regenerate: bool = False,
        restart_before: datetime | None = None,
    ) -> EnqueuedPipelineTask | None:
        from app.ingestion.document_metadata import DocumentMetadataService

        reference = admit_statement_extraction_reference(extraction_config_reference)
        service = DocumentMetadataService(self.session_factory, settings=self.settings)
        attempt_id = await service.admit(
            document_id,
            reference,
            expected_generation_id=expected_generation_id,
            regenerate=regenerate,
            restart_before=restart_before,
        )
        if attempt_id is None:
            return None
        try:
            dispatch = dispatch_pipeline_task(
                celery_app=self.celery_app,
                spec=self.metadata_dispatch,
                document_id=document_id,
                expected_generation_id=expected_generation_id,
                task_args=[reference.to_task_arg(), attempt_id],
                parent_request_id=parent_request_id,
            )
        except Exception:
            await service.fail(
                document_id, attempt_id=attempt_id, error="enqueue_failed"
            )
            raise
        await self.observe_enqueue_best_effort(dispatch)
        return dispatch

    async def dispatch_rag(
        self,
        document_id: UUID,
        *,
        run_token: UUID,
        expected_generation_id: UUID,
        parent_request_id: str | None,
    ) -> EnqueuedPipelineTask:
        return dispatch_pipeline_task(
            celery_app=self.celery_app,
            spec=self.rag_dispatch,
            document_id=document_id,
            expected_generation_id=expected_generation_id,
            parent_request_id=parent_request_id,
            task_headers={RAG_RUN_TOKEN_HEADER: run_token},
        )

    async def observe_enqueue_best_effort(
        self,
        dispatch: EnqueuedPipelineTask,
    ) -> None:
        """Observe an already-published task without changing publication truth."""

        await pipeline_observability.async_record_pipeline_enqueue_event(
            enqueued_task=dispatch,
            settings=self.settings,
        )


def _extraction_config_reference_arg(
    reference: ExtractionConfigReferencePayload | ExtractionConfigReference | None,
) -> ExtractionConfigReferencePayload | None:
    """Return the safe task payload for a config reference.

    Parsing typed and raw references here strips fields that workers must not
    receive, such as resolved provider credentials.
    """

    if reference is None:
        return None
    return admit_statement_extraction_reference(reference).to_task_arg()
