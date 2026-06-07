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
from app.rag.config import app_rag_chunking_config
from app.rag.indexing import RAGIndexingService


settings = get_settings()


async def process_document_rag(
    document_id: UUID | str,
    session_factory: async_sessionmaker[AsyncSession] | None = None,
) -> PipelineTaskOutcome:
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


async def _run_document_rag_task(document_id: str) -> PipelineTaskOutcome:
    async with task_session_factory_context() as session_factory:
        return await process_document_rag(document_id, session_factory=session_factory)


@celery_app.task(
    bind=True,
    name="app.rag.tasks.process_document_rag_task",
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
            operation=lambda: _run_document_rag_task(document_id),
            settings=settings,
        )
    )


def enqueue_document_rag(document_id: UUID | str) -> None:
    ensure_no_running_event_loop_for_sync_enqueue("enqueue_document_rag")
    dispatch = _dispatch_document_rag(document_id)
    record_enqueued_pipeline_task(dispatch, settings=settings)


async def async_enqueue_document_rag(document_id: UUID | str) -> None:
    dispatch = _dispatch_document_rag(document_id)
    await async_record_enqueued_pipeline_task(dispatch, settings=settings)


def _dispatch_document_rag(document_id: UUID | str) -> EnqueuedPipelineTask:
    parent_request_id = current_parent_request_id()
    result = process_document_rag_task.apply_async(
        args=[str(document_id)],
        queue=DOCUMENT_PIPELINE_QUEUE_NAME,
        headers=pipeline_task_headers(parent_request_id),
    )
    return EnqueuedPipelineTask(
        pipeline_phase="rag",
        document_id=document_id,
        celery_task_id=celery_task_id(result),
        parent_request_id=parent_request_id,
    )
