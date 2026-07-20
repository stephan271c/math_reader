"""Celery worker entry point for document pipeline tasks.

Worker configuration lives here; task modules are imported at the bottom so
registration happens after queue routing and logging hooks are configured.
"""

from __future__ import annotations

import asyncio

from celery import Celery, bootsteps, signals

# Import mapped models for SQLAlchemy metadata side effects before task modules
# touch persistence services in worker processes.
import app.db.models  # noqa: F401
from app.core.config import DOCUMENT_PIPELINE_QUEUE_NAME, get_settings
from app.document_pipeline.task_names import (
    DOCUMENT_OCR_TASK_NAME,
    DOCUMENT_RAG_TASK_NAME,
    DOCUMENT_STATEMENTS_TASK_NAME,
)
from app.ingestion.ocr_providers.mineru_runtime import (
    capture_process_mineru_readiness,
)
from app.observability.logging import configure_logging
from app.settings.ocr import get_process_boot_ocr_preference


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
    """Apply app logging when Celery initializes worker logging."""

    configure_logging(settings)


class _CaptureWorkerBootOcrPreference(bootsteps.Step):
    """Fail worker construction unless its launcher snapshot can be captured."""

    def __init__(self, parent: object, **_: object) -> None:
        preference = get_process_boot_ocr_preference()
        asyncio.run(capture_process_mineru_readiness(preference))


assert celery_app.steps is not None
celery_app.steps["worker"].add(_CaptureWorkerBootOcrPreference)


# Task modules register Celery tasks at import time; keep this after app
# configuration so registration uses the final routing and serializer settings.
import app.document_pipeline.tasks  # noqa: E402, F401
