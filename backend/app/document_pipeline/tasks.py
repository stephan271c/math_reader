"""Celery task entry points and direct-call helpers for document pipeline work.

Celery wrappers own lifecycle correlation. The process_* helpers own
document-status transitions and failure marking around service boundaries.
"""

from __future__ import annotations

import asyncio
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.celery_app import celery_app
from app.core.config import get_settings
from app.db.session import get_session_factory, task_session_factory_context
from app.document_pipeline.flow import DocumentPipelineFlow, PipelinePhase
from app.document_pipeline.state import (
    DocumentPipelineDocumentMissing,
    DocumentPipelineStateService,
    StatementPublicationSourceStaleError,
)
from app.document_pipeline.task_names import (
    DOCUMENT_OCR_TASK_NAME,
    DOCUMENT_RAG_TASK_NAME,
    DOCUMENT_STATEMENTS_TASK_NAME,
)
from app.documents.enums import DocumentStatus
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
from app.rag.indexing import RAGIndexingService
from app.rag.repository import RAGIndexingSourceStaleError
from doc_processing.extraction.contracts import (
    ExtractionConfig,
    StatementPipelineConfig as StatementPipelineContractConfig,
)


settings = get_settings()


async def _mark_current_statement_phase_failed(
    session_factory: async_sessionmaker[AsyncSession],
    document_id: UUID,
) -> bool:
    """Mark statement failure after an exception; False means the document is gone."""

    async with session_factory() as session:
        try:
            await DocumentPipelineStateService(session).update_status(
                document_id,
                DocumentStatus.statement_failed,
            )
        except DocumentPipelineDocumentMissing:
            return False
        await session.commit()
        return True


# Private task runners are lifecycle-bound; run_pipeline_task_lifecycle supplies
# the required CorrelationSnapshot. Public service helpers below keep direct-call
# correlation fallbacks where tests and callers intentionally use them.
async def _run_document_ocr_task(
    document_id: str,
    extraction_config_reference: ExtractionConfigReferencePayload | None = None,
    *,
    correlation: CorrelationSnapshot,
) -> PipelineTaskOutcome:
    """Run OCR under task lifecycle and continue only after completed work."""

    async with task_session_factory_context() as session_factory:
        document_uuid = UUID(document_id)
        task_correlation = _task_correlation(
            correlation,
            document_id=document_uuid,
            pipeline_phase=PipelinePhase.OCR,
        )
        service = DocumentOcrService(
            session_factory,
            settings=settings,
            provider=build_boot_ocr_provider(settings),
        )
        outcome = await service.process_document(
            document_uuid,
            correlation=task_correlation,
        )
        if outcome == PipelineTaskOutcome.SKIPPED:
            return PipelineTaskOutcome.SKIPPED
        return await DocumentPipelineFlow(session_factory).continue_after(
            PipelinePhase.OCR,
            document_id=document_id,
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
    document_id: str,
    extraction_config_reference: ExtractionConfigReferencePayload | None = None,
) -> None:
    asyncio.run(
        run_pipeline_task_lifecycle(
            document_id=document_id,
            pipeline_phase=PipelinePhase.OCR,
            celery_request=self.request,
            operation=lambda correlation: _run_document_ocr_task(
                document_id,
                extraction_config_reference,
                correlation=correlation,
            ),
            settings=settings,
        )
    )


def _build_statement_pipeline_config(
    config: ResolvedExtractionPipelineConfig,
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
    document_id: UUID | str,
    extraction_config_reference: ExtractionConfigReferencePayload | None = None,
    force_refresh: bool = False,
    parent_request_id: str | None = None,
    correlation: CorrelationSnapshot | None = None,
    session_factory: async_sessionmaker[AsyncSession] | None = None,
) -> PipelineTaskOutcome:
    """Run statement extraction from app code or Celery task runners.

    The helper marks statements_pending before config resolution, persists
    progress through StatementExtractionService, and marks statement_failed
    before re-raising unexpected exceptions. Missing documents return SKIPPED.
    """

    # Public service helper: direct callers may provide correlation or a parent ID.
    resolved_session_factory = session_factory or get_session_factory()
    document_uuid = UUID(str(document_id))
    task_correlation = _task_correlation(
        correlation,
        document_id=document_uuid,
        pipeline_phase=PipelinePhase.STATEMENT_EXTRACTION,
        parent_request_id=parent_request_id,
    )
    try:
        async with resolved_session_factory() as session:
            # Pending is committed before config resolution so the UI reflects
            # task handoff even if worker-local setup fails.
            await DocumentPipelineStateService(session).update_status(
                document_uuid,
                DocumentStatus.statements_pending,
            )
            await session.commit()
        parsed_config = await ExtractionConfigResolver(
            resolved_session_factory,
            settings=settings,
        ).resolve_task_reference(
            extraction_config_reference,
            document_id=document_uuid,
        )
        statement_service = StatementExtractionService(resolved_session_factory)
        await statement_service.run_statement_extraction(
            document_id=document_uuid,
            config=_build_statement_pipeline_config(parsed_config),
            force_refresh=force_refresh,
            correlation=task_correlation,
        )
    except DocumentPipelineDocumentMissing:
        return PipelineTaskOutcome.SKIPPED
    except StatementPublicationSourceStaleError:
        return PipelineTaskOutcome.SKIPPED
    except Exception:
        # Preserve lifecycle failure observability by re-raising after the
        # document status records the user-visible statement failure.
        if not await _mark_current_statement_phase_failed(
            resolved_session_factory,
            document_uuid,
        ):
            return PipelineTaskOutcome.SKIPPED
        raise
    return await DocumentPipelineFlow(resolved_session_factory).continue_after(
        PipelinePhase.STATEMENT_EXTRACTION,
        document_id=document_uuid,
        correlation=task_correlation,
    )


async def _run_document_statements_task(
    document_id: str,
    extraction_config_reference: ExtractionConfigReferencePayload | None = None,
    force_refresh: bool = False,
    *,
    correlation: CorrelationSnapshot,
) -> PipelineTaskOutcome:
    async with task_session_factory_context() as session_factory:
        return await process_document_statements(
            document_id,
            extraction_config_reference,
            force_refresh=force_refresh,
            correlation=correlation,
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
    document_id: str,
    extraction_config_reference: ExtractionConfigReferencePayload | None = None,
    force_refresh: bool = False,
) -> None:
    asyncio.run(
        run_pipeline_task_lifecycle(
            document_id=document_id,
            pipeline_phase=PipelinePhase.STATEMENT_EXTRACTION,
            celery_request=self.request,
            operation=lambda correlation: _run_document_statements_task(
                document_id,
                extraction_config_reference,
                force_refresh,
                correlation=correlation,
            ),
            settings=settings,
        )
    )


async def process_document_rag(
    document_id: UUID | str,
    session_factory: async_sessionmaker[AsyncSession] | None = None,
    correlation: CorrelationSnapshot | None = None,
) -> PipelineTaskOutcome:
    """Run RAG indexing and mark authoritative failures before surfacing them.

    The helper makes indexing_pending visible before delegation. Missing
    documents and stale-source work return SKIPPED because neither owns a
    user-visible failure transition.
    """

    # Public service helper: direct callers may omit lifecycle correlation.
    resolved_session_factory = session_factory or get_session_factory()
    document_uuid = UUID(str(document_id))
    task_correlation = (correlation or CorrelationSnapshot()).merge(
        document_id=document_uuid,
        pipeline_phase=PipelinePhase.RAG,
    )
    try:
        async with resolved_session_factory() as session:
            # Pending status is the handoff boundary; chunk replacement happens
            # inside RAGIndexingService after it validates statement artifacts.
            await DocumentPipelineStateService(session).update_status(
                document_uuid,
                DocumentStatus.indexing_pending,
            )
            await session.commit()
        await RAGIndexingService(resolved_session_factory).run_rag_chunking(
            document_id=document_uuid,
            config=app_rag_chunking_config(settings),
            correlation=task_correlation,
        )
    except DocumentPipelineDocumentMissing:
        return PipelineTaskOutcome.SKIPPED
    except RAGIndexingSourceStaleError:
        return PipelineTaskOutcome.SKIPPED
    except Exception:
        # Re-raise after status marking so lifecycle logs keep the root cause.
        async with resolved_session_factory() as session:
            try:
                await DocumentPipelineStateService(session).update_status(
                    document_uuid,
                    DocumentStatus.indexing_failed,
                )
            except DocumentPipelineDocumentMissing:
                return PipelineTaskOutcome.SKIPPED
            else:
                await session.commit()
        raise
    return PipelineTaskOutcome.COMPLETED


async def _run_document_rag_task(
    document_id: str,
    *,
    correlation: CorrelationSnapshot,
) -> PipelineTaskOutcome:
    async with task_session_factory_context() as session_factory:
        return await process_document_rag(
            document_id,
            session_factory=session_factory,
            correlation=correlation,
        )


@celery_app.task(
    bind=True,
    name=DOCUMENT_RAG_TASK_NAME,
    soft_time_limit=settings.rag_task_soft_time_limit_seconds,
    time_limit=settings.rag_task_time_limit_seconds,
    lazy=False,
)
def process_document_rag_task(self, document_id: str) -> None:
    asyncio.run(
        run_pipeline_task_lifecycle(
            document_id=document_id,
            pipeline_phase=PipelinePhase.RAG,
            celery_request=self.request,
            operation=lambda correlation: _run_document_rag_task(
                document_id,
                correlation=correlation,
            ),
            settings=settings,
        )
    )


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
