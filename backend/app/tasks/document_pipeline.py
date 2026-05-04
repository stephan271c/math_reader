from __future__ import annotations

import asyncio
from typing import Any
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.celery_app import celery_app
from app.core.config import get_settings
from app.db.session import get_session_factory
from app.models.enums import DocumentStatus
from app.repositories.documents import DocumentsRepository
from app.schemas.documents import ExtractionPipelineConfig
from app.services.document_pipeline import DocumentPipelineService
from doc_processing.document_pipeline.contracts import ExtractionConfig, RAGChunkingConfig, StatementPipelineConfig


settings = get_settings()


def _normalize_extraction_config(config: dict[str, Any] | None) -> ExtractionPipelineConfig:
    payload = config or {}
    return ExtractionPipelineConfig.model_validate(payload)


def _build_statement_pipeline_config(config: ExtractionPipelineConfig) -> StatementPipelineConfig:
    statement_config = StatementPipelineConfig(extraction_chunk_limit=config.chunk_limit)
    statement_config.extraction = ExtractionConfig(
        api_key=config.api_key,
        base_url=config.base_url,
        model=config.model,
        concurrency=1,
        delay_seconds=0,
        delay_after_request=0,
    )
    return statement_config


async def _update_document_status(
    session_factory: async_sessionmaker[AsyncSession],
    document_id: UUID,
    status: DocumentStatus,
) -> None:
    async with session_factory() as session:
        repository = DocumentsRepository(session)
        await repository.update_status(document_id, status)
        await session.commit()


async def process_document_statements(
    document_id: UUID | str,
    extraction_config: dict[str, Any] | None = None,
) -> None:
    session_factory = get_session_factory()
    document_uuid = UUID(str(document_id))
    try:
        await _update_document_status(session_factory, document_uuid, DocumentStatus.statements_pending)
        parsed_config = _normalize_extraction_config(extraction_config)
        await DocumentPipelineService(session_factory).run_statement_pipeline(
            document_id=document_uuid,
            config=_build_statement_pipeline_config(parsed_config),
        )
    except Exception:
        await _update_document_status(session_factory, document_uuid, DocumentStatus.statement_failed)
        raise
    try:
        enqueue_document_rag(document_uuid)
    except Exception:
        await _update_document_status(session_factory, document_uuid, DocumentStatus.indexing_failed)
        raise


@celery_app.task(
    name="app.tasks.document_pipeline.process_document_statements_task",
    soft_time_limit=settings.statement_task_soft_time_limit_seconds,
    time_limit=settings.statement_task_time_limit_seconds,
    lazy=False,
)
def process_document_statements_task(document_id: str, extraction_config: dict[str, Any] | None = None) -> None:
    asyncio.run(process_document_statements(document_id, extraction_config))


async def process_document_rag(document_id: UUID | str) -> None:
    session_factory = get_session_factory()
    document_uuid = UUID(str(document_id))
    try:
        await _update_document_status(session_factory, document_uuid, DocumentStatus.indexing_pending)
        await DocumentPipelineService(session_factory).run_rag_chunking(
            document_id=document_uuid,
            config=RAGChunkingConfig(),
        )
    except Exception:
        await _update_document_status(session_factory, document_uuid, DocumentStatus.indexing_failed)
        raise


@celery_app.task(
    name="app.tasks.document_pipeline.process_document_rag_task",
    soft_time_limit=settings.rag_task_soft_time_limit_seconds,
    time_limit=settings.rag_task_time_limit_seconds,
    lazy=False,
)
def process_document_rag_task(document_id: str) -> None:
    asyncio.run(process_document_rag(document_id))


def enqueue_document_statements(document_id: UUID | str, extraction_config: dict[str, Any] | None) -> None:
    process_document_statements_task.apply_async(
        args=[str(document_id), extraction_config],
        queue=settings.ocr_queue_name,
    )


def enqueue_document_rag(document_id: UUID | str) -> None:
    process_document_rag_task.apply_async(
        args=[str(document_id)],
        queue=settings.ocr_queue_name,
    )
