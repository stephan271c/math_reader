from __future__ import annotations

from celery import Celery

import app.db.models  # noqa: F401
from app.core.config import get_settings


settings = get_settings()

celery_app = Celery(
    "math_reader",
    broker=settings.resolved_celery_broker_url,
)

celery_app.conf.update(
    task_default_queue=settings.worker_queue_name,
    task_routes={
        "app.ingestion.tasks.process_document_ocr_task": {
            "queue": settings.worker_queue_name
        },
        "app.ingestion.tasks.process_document_statements_task": {
            "queue": settings.worker_queue_name
        },
        "app.rag.tasks.process_document_rag_task": {
            "queue": settings.worker_queue_name
        },
    },
    task_serializer="json",
    accept_content=["json"],
    broker_connection_retry_on_startup=True,
)

celery_app.autodiscover_tasks(["app.ingestion", "app.rag"])
