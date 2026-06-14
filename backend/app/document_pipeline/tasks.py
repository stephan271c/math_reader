from __future__ import annotations

import asyncio
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.celery_app import celery_app
from app.core.config import get_settings
from app.db.session import get_session_factory, task_session_factory_context
from app.document_pipeline.state import (
    DocumentPipelineDocumentMissing,
    DocumentPipelineStateService,
)
from app.document_pipeline.task_names import (
    DOCUMENT_OCR_TASK_NAME,
    DOCUMENT_RAG_TASK_NAME,
    DOCUMENT_STATEMENTS_TASK_NAME,
)
from app.ingestion.extraction_config_handoff import (
    ExtractionConfigReferencePayload,
    ExtractionConfigResolver,
)
from app.ingestion.ocr import DocumentOcrService
from app.ingestion.runtime import OcrRuntimeManager
from app.ingestion.schemas import ResolvedExtractionPipelineConfig
from app.ingestion.statements import StatementExtractionService
from app.observability.contracts import CorrelationSnapshot
from app.observability.pipeline import (
    PipelineTaskOutcome,
    run_pipeline_task_lifecycle,
)
from app.rag.config import app_rag_chunking_config
from app.rag.indexing import RAGIndexingService
from doc_processing.extraction.contracts import (
    ExtractionConfig,
    StatementPipelineConfig as StatementPipelineContractConfig,
)


settings = get_settings()


async def _mark_statement_failed(
    session_factory: async_sessionmaker[AsyncSession],
    document_id: UUID,
) -> bool:
    async with session_factory() as session:
        try:
            await DocumentPipelineStateService(session).mark_statement_failed(
                document_id
            )
        except DocumentPipelineDocumentMissing:
            return False
        await session.commit()
        return True


async def _mark_indexing_failed(
    session_factory: async_sessionmaker[AsyncSession],
    document_id: UUID,
) -> bool:
    async with session_factory() as session:
        try:
            await DocumentPipelineStateService(session).mark_indexing_failed(
                document_id
            )
        except DocumentPipelineDocumentMissing:
            return False
        await session.commit()
        return True


async def _run_document_ocr_task(
    document_id: str,
    extraction_config_reference: ExtractionConfigReferencePayload | None = None,
    parent_request_id: str | None = None,
    correlation: CorrelationSnapshot | None = None,
) -> PipelineTaskOutcome:
    lifecycle_correlation = _require_lifecycle_correlation(correlation)
    async with task_session_factory_context() as session_factory:
        document_uuid = UUID(document_id)
        task_correlation = _task_correlation(
            lifecycle_correlation,
            document_id=document_uuid,
            pipeline_phase="ocr",
            parent_request_id=parent_request_id,
        )
        service = DocumentOcrService(
            session_factory,
            settings=settings,
            runtime_manager=OcrRuntimeManager(settings),
        )
        outcome = await service.process_document(
            document_uuid,
            correlation=task_correlation,
        )
        if outcome == PipelineTaskOutcome.SKIPPED:
            return PipelineTaskOutcome.SKIPPED
        if extraction_config_reference is None:
            return PipelineTaskOutcome.COMPLETED
        try:
            from app.document_pipeline.dispatch import (
                async_enqueue_document_statements,
            )

            await async_enqueue_document_statements(
                document_id,
                extraction_config_reference,
                parent_request_id=task_correlation.parent_request_id,
            )
        except Exception:
            if not await _mark_statement_failed(session_factory, document_uuid):
                return PipelineTaskOutcome.SKIPPED
            raise
        return PipelineTaskOutcome.COMPLETED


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
            pipeline_phase="ocr",
            celery_request=self.request,
            operation=lambda correlation: _run_document_ocr_task(
                document_id,
                extraction_config_reference,
                parent_request_id=correlation.parent_request_id,
                correlation=correlation,
            ),
            settings=settings,
        )
    )


def _build_statement_pipeline_config(
    config: ResolvedExtractionPipelineConfig,
) -> StatementPipelineContractConfig:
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
    resolved_session_factory = session_factory or get_session_factory()
    document_uuid = UUID(str(document_id))
    task_correlation = _task_correlation(
        correlation,
        document_id=document_uuid,
        pipeline_phase="statement_extraction",
        parent_request_id=parent_request_id,
    )
    try:
        async with resolved_session_factory() as session:
            await DocumentPipelineStateService(session).mark_statement_pending(
                document_uuid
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
    except Exception:
        if not await _mark_statement_failed(resolved_session_factory, document_uuid):
            return PipelineTaskOutcome.SKIPPED
        raise
    try:
        from app.document_pipeline.dispatch import async_enqueue_document_rag

        await async_enqueue_document_rag(
            document_uuid,
            parent_request_id=task_correlation.parent_request_id,
        )
    except Exception:
        if not await _mark_indexing_failed(resolved_session_factory, document_uuid):
            return PipelineTaskOutcome.SKIPPED
        raise
    return PipelineTaskOutcome.COMPLETED


async def _run_document_statements_task(
    document_id: str,
    extraction_config_reference: ExtractionConfigReferencePayload | None = None,
    force_refresh: bool = False,
    parent_request_id: str | None = None,
    correlation: CorrelationSnapshot | None = None,
) -> PipelineTaskOutcome:
    lifecycle_correlation = _require_lifecycle_correlation(correlation)
    async with task_session_factory_context() as session_factory:
        return await process_document_statements(
            document_id,
            extraction_config_reference,
            force_refresh=force_refresh,
            parent_request_id=parent_request_id,
            correlation=lifecycle_correlation,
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
            pipeline_phase="statement_extraction",
            celery_request=self.request,
            operation=lambda correlation: _run_document_statements_task(
                document_id,
                extraction_config_reference,
                force_refresh,
                parent_request_id=correlation.parent_request_id,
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
    resolved_session_factory = session_factory or get_session_factory()
    document_uuid = UUID(str(document_id))
    task_correlation = (correlation or CorrelationSnapshot()).merge(
        document_id=document_uuid,
        pipeline_phase="rag",
    )
    try:
        async with resolved_session_factory() as session:
            await DocumentPipelineStateService(session).mark_indexing_pending(
                document_uuid
            )
            await session.commit()
        await RAGIndexingService(resolved_session_factory).run_rag_chunking(
            document_id=document_uuid,
            config=app_rag_chunking_config(settings),
            correlation=task_correlation,
        )
    except DocumentPipelineDocumentMissing:
        return PipelineTaskOutcome.SKIPPED
    except Exception:
        async with resolved_session_factory() as session:
            try:
                await DocumentPipelineStateService(session).mark_indexing_failed(
                    document_uuid
                )
            except DocumentPipelineDocumentMissing:
                return PipelineTaskOutcome.SKIPPED
            else:
                await session.commit()
        raise
    return PipelineTaskOutcome.COMPLETED


async def _run_document_rag_task(
    document_id: str,
    correlation: CorrelationSnapshot | None = None,
) -> PipelineTaskOutcome:
    lifecycle_correlation = _require_lifecycle_correlation(correlation)
    async with task_session_factory_context() as session_factory:
        return await process_document_rag(
            document_id,
            session_factory=session_factory,
            correlation=lifecycle_correlation,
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
            pipeline_phase="rag",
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
    pipeline_phase: str,
    parent_request_id: str | None,
) -> CorrelationSnapshot:
    base = correlation or CorrelationSnapshot(parent_request_id=parent_request_id)
    return base.merge(
        document_id=document_id,
        pipeline_phase=pipeline_phase,
        parent_request_id=base.parent_request_id or parent_request_id,
    )


def _require_lifecycle_correlation(
    correlation: CorrelationSnapshot | None,
) -> CorrelationSnapshot:
    if isinstance(correlation, CorrelationSnapshot):
        return correlation
    raise RuntimeError(
        "Document pipeline task runners require lifecycle correlation from "
        "run_pipeline_task_lifecycle()."
    )
