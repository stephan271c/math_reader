from __future__ import annotations

import asyncio
import logging
from datetime import UTC, datetime
from typing import Any
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.celery_app import celery_app
from app.core.config import DOCUMENT_PIPELINE_QUEUE_NAME, Settings, get_settings
from app.db.session import get_session_factory, task_session_factory_context
from app.document_pipeline.state import (
    DocumentPipelineDocumentMissing,
    DocumentPipelineStateService,
)
from app.ingestion.ocr import DocumentOcrService
from app.ingestion.extraction_config_repository import (
    ExtractionPipelineConfigRepository,
)
from app.ingestion.maintenance import best_effort_prune_expired_extraction_configs
from app.ingestion.runtime import OcrRuntimeManager
from app.ingestion.schemas import (
    EXTRACTION_CONFIG_ENVIRONMENT_SENTINEL,
    ResolvedExtractionPipelineConfig,
)
from app.ingestion.statement_observability import statement_stage_recorder
from app.ingestion.statements import StatementExtractionService
from app.observability.contracts import CorrelationSnapshot
from app.observability.pipeline import (
    EnqueuedPipelineTask,
    PipelineTaskDispatcher,
    PipelineTaskDispatchSpec,
    PipelineTaskOutcome,
    run_pipeline_task_lifecycle,
)
from app.observability.stage_recorder import run_observed_stage
from app.rag.tasks import async_enqueue_document_rag
from doc_processing.extraction.contracts import (
    ExtractionConfig,
    StatementPipelineConfig as StatementPipelineContractConfig,
)


settings = get_settings()
logger = logging.getLogger(__name__)
pipeline_task_dispatcher = PipelineTaskDispatcher()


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
    extraction_config_id: str | None = None,
    parent_request_id: str | None = None,
    correlation: CorrelationSnapshot | None = None,
) -> PipelineTaskOutcome:
    async with task_session_factory_context() as session_factory:
        document_uuid = UUID(document_id)
        task_correlation = _task_correlation(
            correlation,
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
        if extraction_config_id is None:
            return PipelineTaskOutcome.COMPLETED
        try:
            await async_enqueue_document_statements(
                document_id,
                extraction_config_id,
                parent_request_id=task_correlation.parent_request_id,
            )
        except Exception:
            if not await _mark_statement_failed(session_factory, document_uuid):
                return PipelineTaskOutcome.SKIPPED
            raise
        return PipelineTaskOutcome.COMPLETED


@celery_app.task(
    bind=True,
    name="app.ingestion.tasks.process_document_ocr_task",
    soft_time_limit=settings.ocr_task_soft_time_limit_seconds,
    time_limit=settings.ocr_task_time_limit_seconds,
    lazy=False,
)
def process_document_ocr_task(
    self, document_id: str, extraction_config_id: str | None = None
) -> None:
    asyncio.run(
        run_pipeline_task_lifecycle(
            document_id=document_id,
            pipeline_phase="ocr",
            celery_request=self.request,
            operation=lambda correlation: _run_document_ocr_task(
                document_id,
                extraction_config_id,
                parent_request_id=correlation.parent_request_id,
                correlation=correlation,
            ),
            settings=settings,
        )
    )


OCR_PIPELINE_DISPATCH = PipelineTaskDispatchSpec(
    pipeline_phase="ocr",
    task=process_document_ocr_task,
    queue=DOCUMENT_PIPELINE_QUEUE_NAME,
)


def enqueue_document_ocr(
    document_id: UUID | str,
    extraction_config_id: str | None = None,
    *,
    parent_request_id: str | None = None,
) -> EnqueuedPipelineTask:
    return pipeline_task_dispatcher.dispatch_and_record_sync(
        spec=OCR_PIPELINE_DISPATCH,
        document_id=document_id,
        args=[str(document_id), extraction_config_id],
        parent_request_id=parent_request_id,
        function_name="enqueue_document_ocr",
        settings=settings,
    )


async def async_enqueue_document_ocr(
    document_id: UUID | str,
    extraction_config_id: str | None = None,
    *,
    parent_request_id: str | None = None,
) -> EnqueuedPipelineTask:
    return await pipeline_task_dispatcher.dispatch_and_record(
        spec=OCR_PIPELINE_DISPATCH,
        document_id=document_id,
        args=[str(document_id), extraction_config_id],
        parent_request_id=parent_request_id,
        settings=settings,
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
    extraction_config_id: str | None = None,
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
        parsed_config = await _resolve_extraction_config_reference(
            resolved_session_factory,
            extraction_config_id,
            document_id=document_uuid,
            settings=settings,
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
    stage_recorder = statement_stage_recorder(
        resolved_session_factory,
        settings,
        document_id=document_uuid,
        logger=logger,
        logger_name=__name__,
        correlation=task_correlation,
    )
    try:
        await run_observed_stage(
            recorder=stage_recorder,
            stage="rag_enqueue",
            started_status="attempted",
            started_message="Statement extraction RAG enqueue attempted.",
            completed_status="succeeded",
            completed_message="Statement extraction RAG enqueue succeeded.",
            operation=lambda: async_enqueue_document_rag(
                document_uuid,
                parent_request_id=task_correlation.parent_request_id,
            ),
            completed_payload=_rag_enqueue_completed_payload,
            failed_message="Statement extraction RAG enqueue failed.",
        )
    except Exception:
        if not await _mark_indexing_failed(resolved_session_factory, document_uuid):
            return PipelineTaskOutcome.SKIPPED
        raise
    return PipelineTaskOutcome.COMPLETED


async def _run_document_statements_task(
    document_id: str,
    extraction_config_id: str | None = None,
    force_refresh: bool = False,
    parent_request_id: str | None = None,
    correlation: CorrelationSnapshot | None = None,
) -> PipelineTaskOutcome:
    async with task_session_factory_context() as session_factory:
        return await process_document_statements(
            document_id,
            extraction_config_id,
            force_refresh=force_refresh,
            parent_request_id=parent_request_id,
            correlation=correlation,
            session_factory=session_factory,
        )


@celery_app.task(
    bind=True,
    name="app.ingestion.tasks.process_document_statements_task",
    soft_time_limit=settings.statement_task_soft_time_limit_seconds,
    time_limit=settings.statement_task_time_limit_seconds,
    lazy=False,
)
def process_document_statements_task(
    self,
    document_id: str,
    extraction_config_id: str | None = None,
    force_refresh: bool = False,
) -> None:
    asyncio.run(
        run_pipeline_task_lifecycle(
            document_id=document_id,
            pipeline_phase="statement_extraction",
            celery_request=self.request,
            operation=lambda correlation: _run_document_statements_task(
                document_id,
                extraction_config_id,
                force_refresh,
                parent_request_id=correlation.parent_request_id,
                correlation=correlation,
            ),
            settings=settings,
        )
    )


STATEMENT_PIPELINE_DISPATCH = PipelineTaskDispatchSpec(
    pipeline_phase="statement_extraction",
    task=process_document_statements_task,
    queue=DOCUMENT_PIPELINE_QUEUE_NAME,
)


def enqueue_document_statements(
    document_id: UUID | str,
    extraction_config_id: str,
    force_refresh: bool = False,
    *,
    parent_request_id: str | None = None,
) -> EnqueuedPipelineTask:
    return pipeline_task_dispatcher.dispatch_and_record_sync(
        spec=STATEMENT_PIPELINE_DISPATCH,
        document_id=document_id,
        args=_document_statements_args(
            document_id, extraction_config_id, force_refresh
        ),
        parent_request_id=parent_request_id,
        function_name="enqueue_document_statements",
        settings=settings,
    )


async def async_enqueue_document_statements(
    document_id: UUID | str,
    extraction_config_id: str,
    force_refresh: bool = False,
    *,
    parent_request_id: str | None = None,
) -> EnqueuedPipelineTask:
    return await pipeline_task_dispatcher.dispatch_and_record(
        spec=STATEMENT_PIPELINE_DISPATCH,
        document_id=document_id,
        args=_document_statements_args(
            document_id, extraction_config_id, force_refresh
        ),
        parent_request_id=parent_request_id,
        settings=settings,
    )


def _document_statements_args(
    document_id: UUID | str,
    extraction_config_id: str,
    force_refresh: bool,
) -> list[Any]:
    args: list[Any] = [str(document_id), extraction_config_id]
    if force_refresh:
        args.append(force_refresh)
    return args


def _rag_enqueue_completed_payload(
    dispatch: EnqueuedPipelineTask,
) -> dict[str, str | None]:
    return {
        "child_celery_task_id": dispatch.celery_task_id,
        "child_pipeline_phase": dispatch.pipeline_phase,
        "parent_request_id": dispatch.parent_request_id,
    }


async def _resolve_extraction_config_reference(
    session_factory: async_sessionmaker[AsyncSession],
    extraction_config_id: str | None,
    *,
    document_id: UUID,
    settings: Settings,
) -> ResolvedExtractionPipelineConfig:
    if extraction_config_id is None:
        raise ValueError("Statement extraction requires an extraction config id.")

    if extraction_config_id == EXTRACTION_CONFIG_ENVIRONMENT_SENTINEL:
        return _environment_extraction_config(settings)

    config_uuid = UUID(str(extraction_config_id))
    now = datetime.now(UTC)
    async with session_factory() as session:
        repository = ExtractionPipelineConfigRepository(session)
        record = await repository.get_valid_for_document(
            config_uuid,
            document_id=document_id,
            now=now,
        )
        if record is None:
            raise ValueError("Extraction config was not found or has expired.")

        api_key = (
            settings.app_extraction_llm_api_key
            if record.source == "environment"
            else record.api_key
        )
        config = ResolvedExtractionPipelineConfig(
            api_key=api_key,
            model=record.model,
            provider=record.provider,
            base_url=record.base_url,
            chunk_limit=record.chunk_limit,
            reasoning_effort=record.reasoning_effort,
            source=record.source,
            handoff="database",
        )
        await repository.mark_consumed(
            config_id=config_uuid,
            consumed_at=now,
        )
        await session.commit()

    await best_effort_prune_expired_extraction_configs(
        session_factory,
        now=datetime.now(UTC),
    )
    return config


def _environment_extraction_config(
    settings: Settings,
) -> ResolvedExtractionPipelineConfig:
    return ResolvedExtractionPipelineConfig(
        api_key=settings.app_extraction_llm_api_key,
        model=settings.app_extraction_llm_model,
        provider=settings.app_extraction_llm_provider or "openai",
        base_url=settings.app_extraction_llm_base_url,
        chunk_limit=settings.app_extraction_chunk_max_chars,
        reasoning_effort=settings.app_extraction_llm_reasoning_effort,
        source="environment",
        handoff="environment_sentinel",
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
