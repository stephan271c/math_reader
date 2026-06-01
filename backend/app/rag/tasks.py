from __future__ import annotations

import asyncio
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.celery_app import celery_app
from app.core.config import DOCUMENT_PIPELINE_QUEUE_NAME, get_settings
from app.db.session import get_session_factory, task_session_factory_context
from app.document_pipeline.state import (
    DocumentPipelineDocumentMissing,
    DocumentPipelineStateService,
)
from app.rag.config import app_rag_chunking_config
from app.rag.indexing import RAGIndexingService


settings = get_settings()


async def process_document_rag(
    document_id: UUID | str,
    session_factory: async_sessionmaker[AsyncSession] | None = None,
) -> None:
    resolved_session_factory = session_factory or get_session_factory()
    document_uuid = UUID(str(document_id))
    try:
        async with resolved_session_factory() as session:
            await DocumentPipelineStateService(session).mark_indexing_pending(
                document_uuid
            )
            await session.commit()
        await RAGIndexingService(resolved_session_factory).run_rag_chunking(
            document_id=document_uuid,
            config=app_rag_chunking_config(settings),
        )
    except DocumentPipelineDocumentMissing:
        return
    except Exception:
        async with resolved_session_factory() as session:
            try:
                await DocumentPipelineStateService(session).mark_indexing_failed(
                    document_uuid
                )
            except DocumentPipelineDocumentMissing:
                return
            else:
                await session.commit()
        raise


async def _run_document_rag_task(document_id: str) -> None:
    async with task_session_factory_context() as session_factory:
        await process_document_rag(document_id, session_factory=session_factory)


@celery_app.task(
    name="app.rag.tasks.process_document_rag_task",
    soft_time_limit=settings.rag_task_soft_time_limit_seconds,
    time_limit=settings.rag_task_time_limit_seconds,
    lazy=False,
)
def process_document_rag_task(document_id: str) -> None:
    asyncio.run(_run_document_rag_task(document_id))


def enqueue_document_rag(document_id: UUID | str) -> None:
    process_document_rag_task.apply_async(
        args=[str(document_id)],
        queue=DOCUMENT_PIPELINE_QUEUE_NAME,
    )
