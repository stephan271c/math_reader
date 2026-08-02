"""Celery task entry points and direct-call helpers for document pipeline work.

Celery wrappers own lifecycle correlation. The process_* helpers own
document-status transitions and failure marking around service boundaries.
"""

from __future__ import annotations

import asyncio
from uuid import UUID, uuid4

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.celery_app import celery_app, embedding_runtime, mineru_process_state
from app.core.config import Settings, get_settings
from app.db.session import task_session_factory_context
from app.document_pipeline.flow import DocumentPipelineFlow, PipelinePhase
from app.document_pipeline.dispatch import CeleryDocumentPipelinePublisher
from app.document_pipeline.publication import RAG_RUN_TOKEN_HEADER
from app.document_pipeline.publication import PIPELINE_GENERATION_ID_HEADER
from app.document_pipeline.state import (
    DocumentPipelineDocumentMissing,
    DocumentPipelineGenerationStaleError,
    DocumentPipelineStateService,
    StatementPublicationSourceStaleError,
)
from app.document_pipeline.task_names import (
    DOCUMENT_OCR_TASK_NAME,
    DOCUMENT_RAG_TASK_NAME,
    DOCUMENT_STATEMENTS_TASK_NAME,
)
from app.documents.enums import DocumentStatus, RAGIndexingState
from app.documents.models import Document
from app.ingestion.extraction_config_handoff import (
    ExtractionConfigReferencePayload,
    ExtractionConfigResolver,
)
from app.ingestion.ocr import DocumentOcrService
from app.ingestion.ocr_providers.composition import build_boot_ocr_provider
from app.ingestion.schemas import ResolvedExtractionPipelineConfig
from app.ingestion.statements import StatementExtractionService
from app.observability.contracts import CorrelationSnapshot
from app.observability.pipeline import (
    PipelineTaskOutcome,
    run_pipeline_task_lifecycle,
)
from app.rag.config import app_rag_chunking_config
from app.rag.dispatch import DurableAdmittedRAGPhaseDispatcher
from app.rag.embeddings import EmbeddingRuntime
from app.rag.indexing import RAGIndexingService
from app.rag.ownership import (
    RAGExecutionFence,
    RAGLeasePolicy,
    RAGOwnershipLostError,
    RAGPlanMismatchError,
    RAGWorkRepository,
    require_live_rag_authority,
)
from app.rag.repository import (
    RAGIndexingCheckpointMismatchError,
    RAGIndexingSourceStaleError,
)
from doc_processing.extraction.contracts import (
    ExtractionConfig,
    StatementPipelineConfig as StatementPipelineContractConfig,
)


settings = get_settings()
rag_lease_policy = RAGLeasePolicy.from_settings(settings)


def _build_document_pipeline_flow(
    session_factory: async_sessionmaker[AsyncSession],
    flow_settings: Settings,
) -> DocumentPipelineFlow:
    """Compose task-owned transition publication after task symbols exist."""

    publisher = build_celery_document_pipeline_publisher(session_factory, flow_settings)
    lease_policy = RAGLeasePolicy.from_settings(flow_settings)
    return DocumentPipelineFlow(
        session_factory,
        publisher,
        DurableAdmittedRAGPhaseDispatcher(
            session_factory,
            lease_policy=lease_policy,
            publisher=publisher,
        ),
    )


def build_celery_document_pipeline_publisher(
    session_factory: async_sessionmaker[AsyncSession],
    publisher_settings: Settings,
) -> CeleryDocumentPipelinePublisher:
    """Bind the registered Celery task objects to the concrete queue publisher."""

    return CeleryDocumentPipelinePublisher(
        session_factory,
        publisher_settings,
        ocr_task=process_document_ocr_task,
        statement_task=process_document_statements_task,
        rag_task=process_document_rag_task,
    )


async def _mark_current_statement_phase_failed(
    session_factory: async_sessionmaker[AsyncSession],
    document_id: UUID,
    expected_pipeline_generation_id: UUID,
) -> bool:
    """Mark statement failure after an exception; False means the document is gone."""

    async with session_factory() as session:
        try:
            await DocumentPipelineStateService(session).update_status(
                document_id,
                DocumentStatus.statement_failed,
                expected_pipeline_generation_id=expected_pipeline_generation_id,
            )
        except (
            DocumentPipelineDocumentMissing,
            DocumentPipelineGenerationStaleError,
        ):
            return False
        await session.commit()
        return True


# Private task runners are lifecycle-bound; run_pipeline_task_lifecycle supplies
# the required CorrelationSnapshot. Public service helpers below keep direct-call
# correlation fallbacks where tests and callers intentionally use them.
async def _run_document_ocr_task(
    document_id: UUID,
    extraction_config_reference: ExtractionConfigReferencePayload | None = None,
    *,
    expected_pipeline_generation_id: UUID | None,
    correlation: CorrelationSnapshot,
) -> PipelineTaskOutcome:
    """Run OCR under task lifecycle and continue only after completed work."""

    async with task_session_factory_context() as session_factory:
        expected_pipeline_generation_id = await _resolve_worker_generation(
            session_factory,
            document_id=document_id,
            expected_pipeline_generation_id=expected_pipeline_generation_id,
        )
        if expected_pipeline_generation_id is None:
            return PipelineTaskOutcome.SKIPPED
        task_correlation = _task_correlation(
            correlation,
            document_id=document_id,
            pipeline_phase=PipelinePhase.OCR,
        )
        service = DocumentOcrService(
            session_factory,
            settings=settings,
            provider=build_boot_ocr_provider(
                settings,
                mineru_process_state=mineru_process_state,
            ),
        )
        outcome = await service.process_document(
            document_id,
            expected_pipeline_generation_id=expected_pipeline_generation_id,
            correlation=task_correlation,
        )
        if outcome == PipelineTaskOutcome.SKIPPED:
            return PipelineTaskOutcome.SKIPPED
        return await _build_document_pipeline_flow(
            session_factory,
            settings,
        ).continue_after(
            PipelinePhase.OCR,
            document_id=document_id,
            expected_pipeline_generation_id=expected_pipeline_generation_id,
            extraction_config_reference=extraction_config_reference,
            correlation=task_correlation,
        )


@celery_app.task(
    bind=True,
    name=DOCUMENT_OCR_TASK_NAME,
    soft_time_limit=settings.ocr_task_soft_time_limit_seconds,
    time_limit=settings.ocr_task_time_limit_seconds,
    lazy=False,
)
def process_document_ocr_task(
    self,
    document_id: UUID,
    extraction_config_reference: ExtractionConfigReferencePayload | None = None,
) -> None:
    expected_pipeline_generation_id = _task_pipeline_generation(self.request)
    asyncio.run(
        run_pipeline_task_lifecycle(
            document_id=document_id,
            pipeline_phase=PipelinePhase.OCR,
            celery_request=self.request,
            operation=lambda correlation: _run_document_ocr_task(
                document_id,
                extraction_config_reference,
                expected_pipeline_generation_id=expected_pipeline_generation_id,
                correlation=correlation,
            ),
            settings=settings,
        )
    )


def _build_statement_pipeline_config(
    config: ResolvedExtractionPipelineConfig,
    *,
    settings: Settings,
) -> StatementPipelineContractConfig:
    """Translate resolved app config into the doc_processing pipeline contract."""

    statement_config = StatementPipelineContractConfig(
        extraction_chunk_limit=config.chunk_limit
    )
    statement_config.extraction = ExtractionConfig(
        provider="llm",
        api_key=config.api_key,
        base_url=config.base_url,
        custom_llm_provider=config.provider,
        model=config.model,
        reasoning_effort=config.reasoning_effort,
        concurrency=settings.app_extraction_concurrency,
        delay_seconds=settings.app_extraction_delay_seconds,
        delay_after_request=settings.app_extraction_delay_after_request,
    )
    return statement_config


async def process_document_statements(
    document_id: UUID,
    extraction_config_reference: ExtractionConfigReferencePayload | None = None,
    force_refresh: bool = False,
    parent_request_id: str | None = None,
    correlation: CorrelationSnapshot | None = None,
    *,
    expected_pipeline_generation_id: UUID | None = None,
    settings: Settings,
    session_factory: async_sessionmaker[AsyncSession],
) -> PipelineTaskOutcome:
    """Run statement extraction from app code or Celery task runners.

    The helper marks statements_pending before config resolution, persists
    progress through StatementExtractionService, and marks statement_failed
    before re-raising unexpected exceptions. Missing documents return SKIPPED.
    """

    # Public service helper: direct callers may provide correlation or a parent ID.
    task_correlation = _task_correlation(
        correlation,
        document_id=document_id,
        pipeline_phase=PipelinePhase.STATEMENT_EXTRACTION,
        parent_request_id=parent_request_id,
    )
    if expected_pipeline_generation_id is None:
        async with session_factory() as generation_session:
            document = await generation_session.get(Document, document_id)
            if document is None:
                return PipelineTaskOutcome.SKIPPED
            expected_pipeline_generation_id = document.pipeline_generation_id
    try:
        async with session_factory() as session:
            # Pending is committed before config resolution so the UI reflects
            # task handoff even if worker-local setup fails.
            await DocumentPipelineStateService(session).update_status(
                document_id,
                DocumentStatus.statements_pending,
                expected_pipeline_generation_id=expected_pipeline_generation_id,
            )
            await session.commit()
        parsed_config = await ExtractionConfigResolver(
            session_factory,
            settings=settings,
        ).resolve_task_reference(
            extraction_config_reference,
            document_id=document_id,
        )
        statement_service = StatementExtractionService(
            session_factory,
            settings=settings,
        )
        await statement_service.run_statement_extraction(
            document_id=document_id,
            expected_pipeline_generation_id=expected_pipeline_generation_id,
            config=_build_statement_pipeline_config(parsed_config, settings=settings),
            force_refresh=force_refresh,
            correlation=task_correlation,
        )
    except DocumentPipelineDocumentMissing:
        return PipelineTaskOutcome.SKIPPED
    except DocumentPipelineGenerationStaleError:
        return PipelineTaskOutcome.SKIPPED
    except StatementPublicationSourceStaleError:
        return PipelineTaskOutcome.SKIPPED
    except Exception:
        # Preserve lifecycle failure observability by re-raising after the
        # document status records the user-visible statement failure.
        if not await _mark_current_statement_phase_failed(
            session_factory,
            document_id,
            expected_pipeline_generation_id,
        ):
            return PipelineTaskOutcome.SKIPPED
        raise
    return await _build_document_pipeline_flow(
        session_factory,
        settings,
    ).continue_after(
        PipelinePhase.STATEMENT_EXTRACTION,
        document_id=document_id,
        expected_pipeline_generation_id=expected_pipeline_generation_id,
        correlation=task_correlation,
    )


async def _run_document_statements_task(
    document_id: UUID,
    extraction_config_reference: ExtractionConfigReferencePayload | None = None,
    force_refresh: bool = False,
    *,
    expected_pipeline_generation_id: UUID | None,
    correlation: CorrelationSnapshot,
) -> PipelineTaskOutcome:
    async with task_session_factory_context() as session_factory:
        expected_pipeline_generation_id = await _resolve_worker_generation(
            session_factory,
            document_id=document_id,
            expected_pipeline_generation_id=expected_pipeline_generation_id,
        )
        if expected_pipeline_generation_id is None:
            return PipelineTaskOutcome.SKIPPED
        return await process_document_statements(
            document_id,
            extraction_config_reference,
            force_refresh=force_refresh,
            expected_pipeline_generation_id=expected_pipeline_generation_id,
            correlation=correlation,
            settings=settings,
            session_factory=session_factory,
        )


@celery_app.task(
    bind=True,
    name=DOCUMENT_STATEMENTS_TASK_NAME,
    soft_time_limit=settings.statement_task_soft_time_limit_seconds,
    time_limit=settings.statement_task_time_limit_seconds,
    lazy=False,
)
def process_document_statements_task(
    self,
    document_id: UUID,
    extraction_config_reference: ExtractionConfigReferencePayload | None = None,
    force_refresh: bool = False,
) -> None:
    expected_pipeline_generation_id = _task_pipeline_generation(self.request)
    asyncio.run(
        run_pipeline_task_lifecycle(
            document_id=document_id,
            pipeline_phase=PipelinePhase.STATEMENT_EXTRACTION,
            celery_request=self.request,
            operation=lambda correlation: _run_document_statements_task(
                document_id,
                extraction_config_reference,
                force_refresh,
                expected_pipeline_generation_id=expected_pipeline_generation_id,
                correlation=correlation,
            ),
            settings=settings,
        )
    )


async def process_document_rag(
    document_id: UUID,
    *,
    settings: Settings,
    lease_policy: RAGLeasePolicy,
    session_factory: async_sessionmaker[AsyncSession],
    embedding_runtime: EmbeddingRuntime,
    expected_pipeline_generation_id: UUID | None = None,
    correlation: CorrelationSnapshot | None = None,
    run_token: UUID | None = None,
) -> PipelineTaskOutcome:
    """Run RAG indexing and mark authoritative failures before surfacing them.

    The helper makes indexing_pending visible before delegation. Missing
    documents and stale-source work return SKIPPED because neither owns a
    user-visible failure transition.
    """

    # Public service helper: direct callers may omit lifecycle correlation.
    task_correlation = (correlation or CorrelationSnapshot()).merge(
        document_id=document_id,
        pipeline_phase=PipelinePhase.RAG,
    )
    owner_task_id = task_correlation.celery_task_id or f"direct:{uuid4()}"
    if expected_pipeline_generation_id is None:
        async with session_factory() as generation_session:
            document = await generation_session.get(Document, document_id)
            if document is None:
                return PipelineTaskOutcome.SKIPPED
            expected_pipeline_generation_id = document.pipeline_generation_id
    resolved_run_token = run_token
    if resolved_run_token is None:
        # Header-less legacy/direct work may create an authority only when none
        # exists. A delayed old delivery must never attach to a newer run.
        async with session_factory() as session:
            document = await session.get(Document, document_id)
            if document is None:
                return PipelineTaskOutcome.SKIPPED
            if document.pipeline_generation_id != expected_pipeline_generation_id:
                return PipelineTaskOutcome.SKIPPED
            if document.rag_indexing_state in {
                RAGIndexingState.queued,
                RAGIndexingState.active,
            }:
                require_live_rag_authority(document)
            if document.rag_indexing_state is not None:
                return PipelineTaskOutcome.SKIPPED
            admission = await RAGWorkRepository(session, lease_policy).admit(
                document_id,
                request_id=task_correlation.parent_request_id,
                allow_prepared_handoff=True,
                require_ready_artifact=(task_correlation.celery_task_id is not None),
                expected_pipeline_generation_id=(expected_pipeline_generation_id),
            )
            if admission is None:
                return PipelineTaskOutcome.SKIPPED
            resolved_run_token = admission.run_token
            await session.commit()

    async with session_factory() as session:
        claimed = await RAGWorkRepository(session, lease_policy).claim(
            document_id,
            run_token=resolved_run_token,
            expected_pipeline_generation_id=expected_pipeline_generation_id,
            owner_task_id=owner_task_id,
            celery_task_id=task_correlation.celery_task_id,
        )
        await session.commit()
    if not claimed:
        return PipelineTaskOutcome.SKIPPED
    fence = RAGExecutionFence(
        document_id=document_id,
        pipeline_generation_id=expected_pipeline_generation_id,
        run_token=resolved_run_token,
        owner_task_id=owner_task_id,
    )
    try:
        rag_service = RAGIndexingService(
            session_factory,
            settings=settings,
            lease_policy=lease_policy,
            embedding_runtime=embedding_runtime,
        )
        await rag_service.run_rag_chunking(
            config=app_rag_chunking_config(settings),
            fence=fence,
            correlation=task_correlation,
        )
    except DocumentPipelineDocumentMissing:
        return PipelineTaskOutcome.SKIPPED
    except RAGIndexingSourceStaleError:
        return PipelineTaskOutcome.SKIPPED
    except RAGOwnershipLostError:
        return PipelineTaskOutcome.SKIPPED
    except Exception as exc:
        # Re-raise after status marking so lifecycle logs keep the root cause.
        async with session_factory() as session:
            try:
                owns_failure = await RAGWorkRepository(
                    session,
                    lease_policy,
                ).fail_if_owned(
                    fence=fence,
                    discard_checkpoint=isinstance(
                        exc,
                        (RAGPlanMismatchError, RAGIndexingCheckpointMismatchError),
                    ),
                )
            except DocumentPipelineDocumentMissing:
                return PipelineTaskOutcome.SKIPPED
            else:
                await session.commit()
                if not owns_failure:
                    return PipelineTaskOutcome.SKIPPED
        raise
    return PipelineTaskOutcome.COMPLETED


async def _run_document_rag_task(
    document_id: UUID,
    *,
    correlation: CorrelationSnapshot,
    expected_pipeline_generation_id: UUID | None,
    run_token: UUID | None = None,
) -> PipelineTaskOutcome:
    async with task_session_factory_context() as session_factory:
        expected_pipeline_generation_id = await _resolve_worker_generation(
            session_factory,
            document_id=document_id,
            expected_pipeline_generation_id=expected_pipeline_generation_id,
        )
        if expected_pipeline_generation_id is None:
            return PipelineTaskOutcome.SKIPPED
        return await process_document_rag(
            document_id,
            correlation=correlation,
            run_token=run_token,
            expected_pipeline_generation_id=expected_pipeline_generation_id,
            settings=settings,
            lease_policy=rag_lease_policy,
            session_factory=session_factory,
            embedding_runtime=embedding_runtime,
        )


@celery_app.task(
    bind=True,
    name=DOCUMENT_RAG_TASK_NAME,
    soft_time_limit=settings.rag_task_soft_time_limit_seconds,
    time_limit=settings.rag_task_time_limit_seconds,
    lazy=False,
)
def process_document_rag_task(self, document_id: UUID) -> None:
    headers = getattr(self.request, "headers", None) or {}
    run_token: UUID | None = headers.get(RAG_RUN_TOKEN_HEADER)
    expected_pipeline_generation_id = _task_pipeline_generation(self.request)
    operation = (
        (
            lambda correlation: _run_document_rag_task(
                document_id,
                correlation=correlation,
                expected_pipeline_generation_id=expected_pipeline_generation_id,
            )
        )
        if run_token is None
        else (
            lambda correlation: _run_document_rag_task(
                document_id,
                correlation=correlation,
                expected_pipeline_generation_id=expected_pipeline_generation_id,
                run_token=run_token,
            )
        )
    )
    asyncio.run(
        run_pipeline_task_lifecycle(
            document_id=document_id,
            pipeline_phase=PipelinePhase.RAG,
            celery_request=self.request,
            operation=operation,
            settings=settings,
        )
    )


def _task_pipeline_generation(celery_request: object) -> UUID | None:
    headers = getattr(celery_request, "headers", None) or {}
    value = headers.get(PIPELINE_GENERATION_ID_HEADER)
    if value is None:
        return None
    if isinstance(value, UUID):
        return value
    try:
        return UUID(str(value))
    except (TypeError, ValueError):
        return None


async def _resolve_worker_generation(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    document_id: UUID,
    expected_pipeline_generation_id: UUID | None,
) -> UUID | None:
    """Associate pre-cutover headerless work only with its backfilled generation."""

    if expected_pipeline_generation_id is not None:
        return expected_pipeline_generation_id
    async with session_factory() as session:
        row = (
            await session.execute(
                select(
                    Document.pipeline_generation_id,
                    Document.accepts_legacy_pipeline_tasks,
                ).where(Document.id == document_id)
            )
        ).one_or_none()
    if row is None or not row.accepts_legacy_pipeline_tasks:
        return None
    return row.pipeline_generation_id


def _task_correlation(
    correlation: CorrelationSnapshot | None,
    *,
    document_id: UUID,
    pipeline_phase: PipelinePhase | str,
    parent_request_id: str | None = None,
) -> CorrelationSnapshot:
    """Merge lifecycle correlation with direct-call fallbacks.

    Existing parent IDs win so downstream phases remain tied to the originating
    request even when direct callers provide a fallback parent_request_id.
    """

    base = correlation or CorrelationSnapshot(parent_request_id=parent_request_id)
    return base.merge(
        document_id=document_id,
        pipeline_phase=str(pipeline_phase),
        parent_request_id=base.parent_request_id or parent_request_id,
    )
