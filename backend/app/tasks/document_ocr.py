from __future__ import annotations

import asyncio
from uuid import UUID

from app.celery_app import celery_app
from app.core.config import get_settings
from app.db.session import get_session_factory
from app.services.document_ocr import DocumentOcrService
from app.services.ocr_runtime import OcrRuntimeManager


settings = get_settings()


@celery_app.task(
    name="app.tasks.document_ocr.process_document_ocr_task",
    soft_time_limit=settings.ocr_task_soft_time_limit_seconds,
    time_limit=settings.ocr_task_time_limit_seconds,
    lazy=False,
)
def process_document_ocr_task(document_id: str) -> None:
    service = DocumentOcrService(
        get_session_factory(),
        settings=settings,
        runtime_manager=OcrRuntimeManager(settings),
    )
    asyncio.run(service.process_document(UUID(document_id)))


def enqueue_document_ocr(document_id: UUID | str) -> None:
    process_document_ocr_task.apply_async(
        args=[str(document_id)],
        queue=settings.ocr_queue_name,
    )
