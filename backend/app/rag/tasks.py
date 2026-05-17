from __future__ import annotations

import asyncio
from uuid import UUID

from app.celery_app import celery_app
from app.core.config import get_settings
from app.db.session import get_session_factory
from app.documents.enums import DocumentStatus
from app.documents.repository import update_document_status
from app.rag.indexing import RAGIndexingService
from doc_processing.retrieval.contracts import RAGChunkingConfig


settings = get_settings()


async def process_document_rag(document_id: UUID | str) -> None:
    session_factory = get_session_factory()
    document_uuid = UUID(str(document_id))
    try:
        await update_document_status(
            session_factory, document_uuid, DocumentStatus.indexing_pending
        )
        await RAGIndexingService(session_factory).run_rag_chunking(
            document_id=document_uuid,
            config=RAGChunkingConfig(),
        )
    except Exception:
        await update_document_status(
            session_factory, document_uuid, DocumentStatus.indexing_failed
        )
        raise


@celery_app.task(
    name="app.rag.tasks.process_document_rag_task",
    soft_time_limit=settings.rag_task_soft_time_limit_seconds,
    time_limit=settings.rag_task_time_limit_seconds,
    lazy=False,
)
def process_document_rag_task(document_id: str) -> None:
    asyncio.run(process_document_rag(document_id))


def enqueue_document_rag(document_id: UUID | str) -> None:
    process_document_rag_task.apply_async(
        args=[str(document_id)],
        queue=settings.worker_queue_name,
    )
