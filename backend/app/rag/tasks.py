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
from app.observability.contracts import CorrelationSnapshot
from app.observability.pipeline import (
    EnqueuedPipelineTask,
    PipelineTaskDispatcher,
    PipelineTaskDispatchSpec,
    PipelineTaskOutcome,
    run_pipeline_task_lifecycle,
)
from app.rag.config import app_rag_chunking_config
from app.rag.indexing import RAGIndexingService


settings = get_settings()
pipeline_task_dispatcher = PipelineTaskDispatcher()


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
    async with task_session_factory_context() as session_factory:
        return await process_document_rag(
            document_id,
            session_factory=session_factory,
            correlation=correlation,
        )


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
            operation=lambda correlation: _run_document_rag_task(
                document_id,
                correlation=correlation,
            ),
            settings=settings,
        )
    )


RAG_PIPELINE_DISPATCH = PipelineTaskDispatchSpec(
    pipeline_phase="rag",
    task=process_document_rag_task,
    queue=DOCUMENT_PIPELINE_QUEUE_NAME,
)


def enqueue_document_rag(
    document_id: UUID | str,
    *,
    parent_request_id: str | None = None,
) -> EnqueuedPipelineTask:
    return pipeline_task_dispatcher.dispatch_and_record_sync(
        spec=RAG_PIPELINE_DISPATCH,
        document_id=document_id,
        args=[str(document_id)],
        parent_request_id=parent_request_id,
        function_name="enqueue_document_rag",
        settings=settings,
    )


async def async_enqueue_document_rag(
    document_id: UUID | str,
    *,
    parent_request_id: str | None = None,
) -> EnqueuedPipelineTask:
    return await pipeline_task_dispatcher.dispatch_and_record(
        spec=RAG_PIPELINE_DISPATCH,
        document_id=document_id,
        args=[str(document_id)],
        parent_request_id=parent_request_id,
        settings=settings,
    )
