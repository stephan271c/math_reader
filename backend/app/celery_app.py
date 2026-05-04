from __future__ import annotations

from celery import Celery

from app.core.config import get_settings


settings = get_settings()

celery_app = Celery(
    "math_reader",
    broker=settings.resolved_celery_broker_url,
)

celery_app.conf.update(
    task_default_queue=settings.ocr_queue_name,
    task_routes={
        "app.tasks.document_ocr.process_document_ocr_task": {"queue": settings.ocr_queue_name},
        "app.tasks.document_pipeline.process_document_statements_task": {"queue": settings.ocr_queue_name},
        "app.tasks.document_pipeline.process_document_rag_task": {"queue": settings.ocr_queue_name},
    },
    task_serializer="json",
    accept_content=["json"],
    broker_connection_retry_on_startup=True,
)

celery_app.autodiscover_tasks(["app.tasks"])
