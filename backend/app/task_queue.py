"""Shared producer/worker Celery configuration, without worker initialization."""

from __future__ import annotations

from functools import lru_cache

from celery import Celery

from app.core.config import (
    Settings,
    DOCUMENT_PIPELINE_QUEUE_NAME,
    EXTERNAL_SOURCE_QUEUE_NAME,
)
from app.document_pipeline.task_names import (
    DOCUMENT_OCR_TASK_NAME,
    DOCUMENT_STATEMENTS_TASK_NAME,
    DOCUMENT_METADATA_TASK_NAME,
    DOCUMENT_METADATA_STARTUP_TASK_NAME,
    DOCUMENT_RAG_TASK_NAME,
)
from app.external_sources.task_names import (
    EXTERNAL_SOURCE_DISPATCH_TASK_NAME,
    EXTERNAL_SOURCE_SYNC_TASK_NAME,
)


def get_task_queue_app(settings: Settings) -> Celery:
    """Reuse a broker client for this process's queue configuration."""
    visibility_timeout = (
        max(
            settings.statement_task_time_limit_seconds,
            settings.rag_task_time_limit_seconds,
            settings.external_source_task_time_limit_seconds,
        )
        + 300
    )
    return _task_queue_app(settings.resolved_celery_broker_url, visibility_timeout)


@lru_cache(maxsize=8)
def _task_queue_app(broker_url: str, visibility_timeout: int) -> Celery:
    celery_app = Celery(
        "math_reader",
        broker=broker_url,
        set_as_current=False,
    )

    celery_app.conf.update(
        task_default_queue=DOCUMENT_PIPELINE_QUEUE_NAME,
        task_routes={
            DOCUMENT_OCR_TASK_NAME: {"queue": DOCUMENT_PIPELINE_QUEUE_NAME},
            DOCUMENT_STATEMENTS_TASK_NAME: {"queue": DOCUMENT_PIPELINE_QUEUE_NAME},
            DOCUMENT_METADATA_TASK_NAME: {"queue": DOCUMENT_PIPELINE_QUEUE_NAME},
            DOCUMENT_METADATA_STARTUP_TASK_NAME: {
                "queue": DOCUMENT_PIPELINE_QUEUE_NAME
            },
            DOCUMENT_RAG_TASK_NAME: {"queue": DOCUMENT_PIPELINE_QUEUE_NAME},
            EXTERNAL_SOURCE_DISPATCH_TASK_NAME: {"queue": EXTERNAL_SOURCE_QUEUE_NAME},
            EXTERNAL_SOURCE_SYNC_TASK_NAME: {"queue": EXTERNAL_SOURCE_QUEUE_NAME},
        },
        task_serializer="json",
        accept_content=["json"],
        broker_connection_retry_on_startup=True,
        # Redis must not redeliver a healthy late-ack task before Celery's hard
        # task limit can stop it. Worker-loss rejection still requeues promptly.
        broker_transport_options={
            "visibility_timeout": visibility_timeout,
        },
    )
    return celery_app
