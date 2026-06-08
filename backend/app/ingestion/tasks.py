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
from app.ingestion.runtime import OcrRuntimeManager
from app.ingestion.schemas import ResolvedExtractionPipelineConfig
from app.ingestion.statement_observability import statement_stage_recorder
from app.ingestion.statements import StatementExtractionService
from app.observability.pipeline import (
    EnqueuedPipelineTask,
    PipelineTaskOutcome,
    async_record_enqueued_pipeline_task,
    celery_task_id,
    current_parent_request_id,
    ensure_no_running_event_loop_for_sync_enqueue,
    pipeline_task_headers,
    record_enqueued_pipeline_task,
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
    document_id: str, extraction_config_id: str | None = None
) -> PipelineTaskOutcome:
    async with task_session_factory_context() as session_factory:
        document_uuid = UUID(document_id)
        service = DocumentOcrService(
            session_factory,
            settings=settings,
            runtime_manager=OcrRuntimeManager(settings),
        )
        outcome = await service.process_document(document_uuid)
        if outcome == PipelineTaskOutcome.SKIPPED:
            return PipelineTaskOutcome.SKIPPED
        if extraction_config_id is None:
            return PipelineTaskOutcome.COMPLETED
        try:
            await async_enqueue_document_statements(document_id, extraction_config_id)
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
            operation=lambda: _run_document_ocr_task(document_id, extraction_config_id),
            settings=settings,
        )
    )


def enqueue_document_ocr(
    document_id: UUID | str, extraction_config_id: str | None = None
) -> None:
    ensure_no_running_event_loop_for_sync_enqueue("enqueue_document_ocr")
    dispatch = _dispatch_document_ocr(document_id, extraction_config_id)
    record_enqueued_pipeline_task(dispatch, settings=settings)


async def async_enqueue_document_ocr(
    document_id: UUID | str, extraction_config_id: str | None = None
) -> None:
    dispatch = _dispatch_document_ocr(document_id, extraction_config_id)
    await async_record_enqueued_pipeline_task(dispatch, settings=settings)


def _dispatch_document_ocr(
    document_id: UUID | str,
    extraction_config_id: str | None,
) -> EnqueuedPipelineTask:
    parent_request_id = current_parent_request_id()
    result = process_document_ocr_task.apply_async(
        args=[str(document_id), extraction_config_id],
        queue=DOCUMENT_PIPELINE_QUEUE_NAME,
        headers=pipeline_task_headers(parent_request_id),
    )
    return EnqueuedPipelineTask(
        pipeline_phase="ocr",
        document_id=document_id,
        celery_task_id=celery_task_id(result),
        parent_request_id=parent_request_id,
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
    session_factory: async_sessionmaker[AsyncSession] | None = None,
) -> PipelineTaskOutcome:
    resolved_session_factory = session_factory or get_session_factory()
    document_uuid = UUID(str(document_id))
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
        extraction_kwargs: dict[str, Any] = {
            "document_id": document_uuid,
            "config": _build_statement_pipeline_config(parsed_config),
        }
        if force_refresh:
            extraction_kwargs["force_refresh"] = True
        await StatementExtractionService(
            resolved_session_factory
        ).run_statement_extraction(**extraction_kwargs)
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
    )
    try:
        await run_observed_stage(
            recorder=stage_recorder,
            stage="rag_enqueue",
            started_status="attempted",
            started_message="Statement extraction RAG enqueue attempted.",
            completed_status="succeeded",
            completed_message="Statement extraction RAG enqueue succeeded.",
            operation=lambda: async_enqueue_document_rag(document_uuid),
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
) -> PipelineTaskOutcome:
    async with task_session_factory_context() as session_factory:
        return await process_document_statements(
            document_id,
            extraction_config_id,
            force_refresh=force_refresh,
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
            operation=lambda: _run_document_statements_task(
                document_id, extraction_config_id, force_refresh
            ),
            settings=settings,
        )
    )


def enqueue_document_statements(
    document_id: UUID | str,
    extraction_config_id: str,
    force_refresh: bool = False,
) -> None:
    ensure_no_running_event_loop_for_sync_enqueue("enqueue_document_statements")
    dispatch = _dispatch_document_statements(
        document_id, extraction_config_id, force_refresh
    )
    record_enqueued_pipeline_task(dispatch, settings=settings)


async def async_enqueue_document_statements(
    document_id: UUID | str,
    extraction_config_id: str,
    force_refresh: bool = False,
) -> None:
    dispatch = _dispatch_document_statements(
        document_id, extraction_config_id, force_refresh
    )
    await async_record_enqueued_pipeline_task(dispatch, settings=settings)


def _dispatch_document_statements(
    document_id: UUID | str,
    extraction_config_id: str,
    force_refresh: bool,
) -> EnqueuedPipelineTask:
    parent_request_id = current_parent_request_id()
    args: list[object] = [str(document_id), extraction_config_id]
    if force_refresh:
        args.append(force_refresh)
    result = process_document_statements_task.apply_async(
        args=args,
        queue=DOCUMENT_PIPELINE_QUEUE_NAME,
        headers=pipeline_task_headers(parent_request_id),
    )
    return EnqueuedPipelineTask(
        pipeline_phase="statement_extraction",
        document_id=document_id,
        celery_task_id=celery_task_id(result),
        parent_request_id=parent_request_id,
    )


async def _resolve_extraction_config_reference(
    session_factory: async_sessionmaker[AsyncSession],
    extraction_config_id: str | None,
    *,
    document_id: UUID,
    settings: Settings,
) -> ResolvedExtractionPipelineConfig:
    if extraction_config_id is None:
        raise ValueError("Statement extraction requires an extraction config id.")

    config_uuid = UUID(str(extraction_config_id))
    async with session_factory() as session:
        record = await ExtractionPipelineConfigRepository(
            session
        ).get_valid_for_document(
            config_uuid,
            document_id=document_id,
            now=datetime.now(UTC),
        )
    if record is None:
        raise ValueError("Extraction config was not found or has expired.")

    api_key = (
        settings.app_extraction_llm_api_key
        if record.source == "environment"
        else record.api_key
    )
    return ResolvedExtractionPipelineConfig(
        api_key=api_key,
        model=record.model,
        provider=record.provider,
        base_url=record.base_url,
        chunk_limit=record.chunk_limit,
        reasoning_effort=record.reasoning_effort,
        source=record.source,
    )
