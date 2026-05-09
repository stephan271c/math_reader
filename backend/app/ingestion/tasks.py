from __future__ import annotations

import asyncio
from typing import Any
from uuid import UUID

from app.celery_app import celery_app
from app.core.config import get_settings
from app.db.session import get_session_factory
from app.ingestion.ocr import DocumentOcrService
from app.ingestion.runtime import OcrRuntimeManager
from app.models.enums import DocumentStatus
from app.repositories.documents import update_document_status
from app.statements.tasks import enqueue_document_statements


settings = get_settings()


@celery_app.task(
    name="app.tasks.document_ocr.process_document_ocr_task",
    soft_time_limit=settings.ocr_task_soft_time_limit_seconds,
    time_limit=settings.ocr_task_time_limit_seconds,
    lazy=False,
)
def process_document_ocr_task(document_id: str, extraction_config: dict[str, Any] | None = None) -> None:
    document_uuid = UUID(document_id)
    service = DocumentOcrService(
        get_session_factory(),
        settings=settings,
        runtime_manager=OcrRuntimeManager(settings),
    )
    asyncio.run(service.process_document(document_uuid))
    if extraction_config is None:
        return
    try:
        enqueue_document_statements(document_id, extraction_config)
    except Exception:
        asyncio.run(
            update_document_status(
                get_session_factory(),
                document_uuid,
                DocumentStatus.statement_failed,
            )
        )
        raise


def enqueue_document_ocr(document_id: UUID | str, extraction_config: dict[str, Any] | None = None) -> None:
    process_document_ocr_task.apply_async(
        args=[str(document_id), extraction_config],
        queue=settings.ocr_queue_name,
    )
