from __future__ import annotations

import asyncio
from typing import Any
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.celery_app import celery_app
from app.core.config import DOCUMENT_PIPELINE_QUEUE_NAME, get_settings
from app.db.session import get_session_factory, task_session_factory_context
from app.document_pipeline.state import (
    DocumentPipelineDocumentMissing,
    DocumentPipelineStateService,
)
from app.ingestion.ocr import DocumentOcrService
from app.ingestion.runtime import OcrRuntimeManager
from app.ingestion.schemas import ResolvedExtractionPipelineConfig
from app.ingestion.statements import StatementExtractionService
from app.rag.tasks import enqueue_document_rag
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
    document_id: str, extraction_config: dict[str, Any] | None = None
) -> None:
    async with task_session_factory_context() as session_factory:
        document_uuid = UUID(document_id)
        service = DocumentOcrService(
            session_factory,
            settings=settings,
            runtime_manager=OcrRuntimeManager(settings),
        )
        await service.process_document(document_uuid)
        if extraction_config is None:
            return
        try:
            enqueue_document_statements(document_id, extraction_config)
        except Exception:
            if not await _mark_statement_failed(session_factory, document_uuid):
                return
            raise


@celery_app.task(
    name="app.ingestion.tasks.process_document_ocr_task",
    soft_time_limit=settings.ocr_task_soft_time_limit_seconds,
    time_limit=settings.ocr_task_time_limit_seconds,
    lazy=False,
)
def process_document_ocr_task(
    document_id: str, extraction_config: dict[str, Any] | None = None
) -> None:
    asyncio.run(_run_document_ocr_task(document_id, extraction_config))


def enqueue_document_ocr(
    document_id: UUID | str, extraction_config: dict[str, Any] | None = None
) -> None:
    process_document_ocr_task.apply_async(
        args=[str(document_id), extraction_config],
        queue=DOCUMENT_PIPELINE_QUEUE_NAME,
    )


def _normalize_extraction_config(
    config: dict[str, Any] | None,
) -> ResolvedExtractionPipelineConfig:
    payload = config or {}
    return ResolvedExtractionPipelineConfig.model_validate(payload)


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
    extraction_config: dict[str, Any] | None = None,
    force_refresh: bool = False,
    session_factory: async_sessionmaker[AsyncSession] | None = None,
) -> None:
    resolved_session_factory = session_factory or get_session_factory()
    document_uuid = UUID(str(document_id))
    try:
        async with resolved_session_factory() as session:
            await DocumentPipelineStateService(session).mark_statement_pending(
                document_uuid
            )
            await session.commit()
        parsed_config = _normalize_extraction_config(extraction_config)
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
        return
    except Exception:
        if not await _mark_statement_failed(resolved_session_factory, document_uuid):
            return
        raise
    try:
        enqueue_document_rag(document_uuid)
    except Exception:
        if not await _mark_indexing_failed(resolved_session_factory, document_uuid):
            return
        raise


async def _run_document_statements_task(
    document_id: str,
    extraction_config: dict[str, Any] | None = None,
    force_refresh: bool = False,
) -> None:
    async with task_session_factory_context() as session_factory:
        await process_document_statements(
            document_id,
            extraction_config,
            force_refresh=force_refresh,
            session_factory=session_factory,
        )


@celery_app.task(
    name="app.ingestion.tasks.process_document_statements_task",
    soft_time_limit=settings.statement_task_soft_time_limit_seconds,
    time_limit=settings.statement_task_time_limit_seconds,
    lazy=False,
)
def process_document_statements_task(
    document_id: str,
    extraction_config: dict[str, Any] | None = None,
    force_refresh: bool = False,
) -> None:
    asyncio.run(
        _run_document_statements_task(document_id, extraction_config, force_refresh)
    )


def enqueue_document_statements(
    document_id: UUID | str,
    extraction_config: dict[str, Any] | None,
    force_refresh: bool = False,
) -> None:
    args: list[Any] = [str(document_id), extraction_config]
    if force_refresh:
        args.append(force_refresh)
    process_document_statements_task.apply_async(
        args=args,
        queue=DOCUMENT_PIPELINE_QUEUE_NAME,
    )
