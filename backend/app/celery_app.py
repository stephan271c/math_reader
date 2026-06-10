from __future__ import annotations

from celery import Celery, signals

import app.db.models  # noqa: F401
from app.core.config import DOCUMENT_PIPELINE_QUEUE_NAME, get_settings
from app.document_pipeline.task_names import (
    DOCUMENT_OCR_TASK_NAME,
    DOCUMENT_RAG_TASK_NAME,
    DOCUMENT_STATEMENTS_TASK_NAME,
)
from app.observability.logging import configure_logging


settings = get_settings()

celery_app = Celery(
    "math_reader",
    broker=settings.resolved_celery_broker_url,
)

celery_app.conf.update(
    task_default_queue=DOCUMENT_PIPELINE_QUEUE_NAME,
    task_routes={
        DOCUMENT_OCR_TASK_NAME: {"queue": DOCUMENT_PIPELINE_QUEUE_NAME},
        DOCUMENT_STATEMENTS_TASK_NAME: {"queue": DOCUMENT_PIPELINE_QUEUE_NAME},
        DOCUMENT_RAG_TASK_NAME: {"queue": DOCUMENT_PIPELINE_QUEUE_NAME},
    },
    task_serializer="json",
    accept_content=["json"],
    broker_connection_retry_on_startup=True,
)


@signals.setup_logging.connect
def _configure_celery_logging(**_: object) -> None:
    configure_logging(settings)


import app.document_pipeline.tasks  # noqa: E402, F401
