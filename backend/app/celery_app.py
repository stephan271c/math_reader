"""Celery worker entry point for document pipeline tasks.

Worker configuration lives here; task modules are imported at the bottom so
registration happens after queue routing and logging hooks are configured.
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
import logging

from celery import Celery, bootsteps, signals

# Import mapped models for SQLAlchemy metadata side effects before task modules
# touch persistence services in worker processes.
import app.db.models  # noqa: F401
from app.core.config import (
    CeleryWorkerRole,
    DOCUMENT_PIPELINE_QUEUE_NAME,
    EXTERNAL_SOURCE_QUEUE_NAME,
    get_settings,
)
from app.document_pipeline.task_names import (
    DOCUMENT_OCR_TASK_NAME,
    DOCUMENT_RAG_TASK_NAME,
    DOCUMENT_STATEMENTS_TASK_NAME,
    DOCUMENT_METADATA_TASK_NAME,
    DOCUMENT_METADATA_STARTUP_TASK_NAME,
)
from app.db.types import validate_production_embedding_dimensions
from app.external_sources.task_names import (
    EXTERNAL_SOURCE_DISPATCH_TASK_NAME,
    EXTERNAL_SOURCE_SYNC_TASK_NAME,
)
from app.host_tools.client import AvailableHostToolSnapshot
from app.host_tools.contracts import describe_mineru_capability
from app.host_tools.runtime import (
    HostToolProcessState,
    UnavailableHostToolRuntime,
    capture_host_tool_runtime,
)
from app.ingestion.ocr_providers.mineru_runtime import (
    AvailableMineruRuntime,
    MineruExecutableResolver,
    MineruProcessState,
    UnavailableMineruRuntime,
)
from app.observability.logging import configure_logging
from app.rag.embeddings import EmbeddingModelCache
from app.settings.application_preferences import get_process_boot_ocr_preference


settings = get_settings()
validate_production_embedding_dimensions(settings.pgvector_dimensions)
logger = logging.getLogger(__name__)
mineru_process_state = MineruProcessState()
mineru_runtime_resolver = MineruExecutableResolver()
host_tool_process_state = HostToolProcessState()
embedding_runtime = EmbeddingModelCache(settings)
_late_ack_visibility_timeout_seconds = (
    max(
        settings.statement_task_time_limit_seconds,
        settings.rag_task_time_limit_seconds,
        settings.external_source_task_time_limit_seconds,
    )
    + 300
)

celery_app = Celery(
    "math_reader",
    broker=settings.resolved_celery_broker_url,
)

celery_app.conf.update(
    task_default_queue=DOCUMENT_PIPELINE_QUEUE_NAME,
    task_routes={
        DOCUMENT_OCR_TASK_NAME: {"queue": DOCUMENT_PIPELINE_QUEUE_NAME},
        DOCUMENT_STATEMENTS_TASK_NAME: {"queue": DOCUMENT_PIPELINE_QUEUE_NAME},
        DOCUMENT_METADATA_TASK_NAME: {"queue": DOCUMENT_PIPELINE_QUEUE_NAME},
        DOCUMENT_METADATA_STARTUP_TASK_NAME: {"queue": DOCUMENT_PIPELINE_QUEUE_NAME},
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
        "visibility_timeout": _late_ack_visibility_timeout_seconds,
    },
)


@signals.worker_ready.connect
def _publish_external_source_startup_dispatch(**_: object) -> None:
    """Queue one due-source check when the dedicated corpus worker is ready."""

    if settings.celery_worker_role is not CeleryWorkerRole.EXTERNAL_SOURCE:
        return
    celery_app.send_task(
        EXTERNAL_SOURCE_DISPATCH_TASK_NAME,
        queue=EXTERNAL_SOURCE_QUEUE_NAME,
    )


@signals.worker_ready.connect
def _publish_document_metadata_startup_retry(**_: object) -> None:
    """Retry cheap metadata in the document worker, without delaying readiness."""

    if settings.celery_worker_role is not CeleryWorkerRole.DOCUMENT:
        return
    celery_app.send_task(
        DOCUMENT_METADATA_STARTUP_TASK_NAME,
        args=[datetime.now(UTC).isoformat()],
        queue=DOCUMENT_PIPELINE_QUEUE_NAME,
    )


@signals.setup_logging.connect
def _configure_celery_logging(**_: object) -> None:
    """Apply app logging when Celery initializes worker logging."""

    configure_logging(settings)


class _CaptureWorkerBootOcrPreference(bootsteps.Step):
    """Fail worker construction unless its launcher snapshot can be captured."""

    def __init__(self, parent: object, **_: object) -> None:
        preference = get_process_boot_ocr_preference()
        if mineru_process_state.captured and host_tool_process_state.captured:
            return
        host_runtime = host_tool_process_state.capture(
            asyncio.run(capture_host_tool_runtime(settings))
        )
        readiness = (
            None
            if preference.provider != "mineru"
            or settings.host_tool_execution_mode == "agent"
            else asyncio.run(mineru_runtime_resolver.resolve(preference))
        )
        mineru_process_state.capture(readiness)
        if isinstance(host_runtime, UnavailableHostToolRuntime):
            logger.warning(
                "Optional host-tool execution is unavailable: %s.",
                host_runtime.reason,
            )
        if (
            preference.provider == "mineru"
            and isinstance(host_runtime, AvailableHostToolSnapshot)
            and settings.host_tool_execution_mode == "agent"
        ):
            host_mineru = host_runtime.capabilities.mineru
            log = logger.info if host_mineru.available else logger.warning
            log(
                "MinerU OCR host readiness for this worker: %s",
                describe_mineru_capability(host_mineru),
            )
        if isinstance(readiness, AvailableMineruRuntime):
            logger.info(
                "MinerU OCR is available for this worker: version=%s; "
                "executable=%r; configured_path=%r; discovery_source=%s",
                readiness.version,
                readiness.executable,
                readiness.configured_path,
                readiness.discovery_source,
            )
        if isinstance(readiness, UnavailableMineruRuntime):
            logger.warning(
                "MinerU OCR is unavailable for this worker: %s",
                readiness.reason,
            )


assert celery_app.steps is not None
celery_app.steps["worker"].add(_CaptureWorkerBootOcrPreference)


# Task modules register Celery tasks at import time; keep this after app
# configuration so registration uses the final routing and serializer settings.
import app.document_pipeline.tasks  # noqa: E402, F401
import app.external_sources.tasks  # noqa: E402, F401
