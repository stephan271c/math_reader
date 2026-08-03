"""Task-level pipeline diagnostic helpers.

run_pipeline_task_lifecycle() and enqueue recording helpers emit normal log
lines and optional diagnostic rows for Celery task lifecycle events. Use
PipelineStageRecorder for finer user-visible pipeline stages.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from enum import StrEnum
import logging
from time import perf_counter
from typing import Any
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import PipelineDiagnosticDetail, Settings
from app.db.session import task_session_factory_context
import app.document_pipeline.publication as pipeline_publication
from app.observability.contracts import CorrelationSnapshot, DiagnosticEvent
from app.observability.diagnostics import DiagnosticRecorder
from app.observability.timing import duration_ms


logger = logging.getLogger(__name__)

_MISSING = object()


class PipelineTaskOutcome(StrEnum):
    COMPLETED = "completed"
    SKIPPED = "skipped"
    SKIPPED_STALE_GENERATION = "skipped_stale_generation"
    REJECTED_MISSING_GENERATION = "rejected_missing_generation"
    REJECTED_MALFORMED_GENERATION = "rejected_malformed_generation"
    REJECTED_MISSING_RUN_TOKEN = "rejected_missing_run_token"
    REJECTED_MALFORMED_RUN_TOKEN = "rejected_malformed_run_token"


def _pipeline_task_outcome_status(
    outcome: PipelineTaskOutcome,
) -> PipelineTaskOutcome:
    if isinstance(outcome, PipelineTaskOutcome):
        return outcome
    raise TypeError("Pipeline lifecycle operation must return PipelineTaskOutcome.")


def celery_task_id(celery_request: object | None) -> str | None:
    task_id = getattr(celery_request, "id", None)
    if task_id is None or task_id == "":
        return None
    if not isinstance(task_id, str):
        raise TypeError("Celery task id must be a string or None.")
    return task_id


def _require_celery_id(
    value: object,
    *,
    field_label: str,
    empty_message: str,
) -> str:
    if value is None:
        raise ValueError(empty_message)
    if not isinstance(value, str):
        raise TypeError(f"{field_label} must be a string.")
    if value.strip() == "":
        raise ValueError(empty_message)
    return value


def require_celery_request_id(celery_request: object | None) -> str:
    return _require_celery_id(
        getattr(celery_request, "id", None),
        field_label="Celery request id",
        empty_message=(
            "Celery request id is required for pipeline lifecycle diagnostics."
        ),
    )


def celery_retry_attempt(celery_request: object | None) -> int | None:
    retries = getattr(celery_request, "retries", _MISSING)
    if retries is _MISSING:
        return None
    if isinstance(retries, bool):
        raise TypeError("Celery retry attempt must be an int when present.")
    if isinstance(retries, int):
        return retries
    raise TypeError("Celery retry attempt must be an int when present.")


def celery_parent_request_id(celery_request: object | None) -> str | None:
    headers = getattr(celery_request, "headers", None)
    if headers is None:
        return None
    if not isinstance(headers, Mapping):
        # Task identity parsing owns malformed envelope rejection. Correlation is
        # diagnostic-only and must not prevent that typed outcome from running.
        return None
    parent_request_id = headers.get(pipeline_publication.PARENT_REQUEST_ID_HEADER)
    if isinstance(parent_request_id, str) and parent_request_id.strip():
        return parent_request_id
    return None


async def run_pipeline_task_lifecycle(
    *,
    document_id: UUID,
    pipeline_phase: str,
    celery_request: object | None,
    operation: Callable[[CorrelationSnapshot], Awaitable[PipelineTaskOutcome]],
    settings: Settings,
) -> PipelineTaskOutcome:
    """Record task started/final lifecycle events around a Celery operation."""

    correlation = CorrelationSnapshot(
        document_id=document_id,
        celery_task_id=require_celery_request_id(celery_request),
        parent_request_id=celery_parent_request_id(celery_request),
        pipeline_phase=pipeline_phase,
    )
    if settings.pipeline_diagnostic_detail is PipelineDiagnosticDetail.OFF:
        try:
            outcome = await operation(correlation)
            return _pipeline_task_outcome_status(outcome)
        except Exception:
            logger.exception(
                "%s task failed.",
                pipeline_phase,
                extra=_log_correlation(correlation),
            )
            raise

    start = perf_counter()
    retry_attempt = celery_retry_attempt(celery_request)
    if settings.pipeline_diagnostic_detail is PipelineDiagnosticDetail.VERBOSE:
        await record_pipeline_lifecycle_event(
            pipeline_phase=pipeline_phase,
            status="started",
            message=f"{pipeline_phase} task started.",
            correlation=correlation,
            retry_attempt=retry_attempt,
            settings=settings,
        )
    try:
        outcome = await operation(correlation)
        status = _pipeline_task_outcome_status(outcome)
    except Exception as exc:
        await record_pipeline_lifecycle_event(
            pipeline_phase=pipeline_phase,
            status="failed",
            message=f"{pipeline_phase} task failed.",
            level="error",
            correlation=correlation,
            duration_ms=duration_ms(start, perf_counter()),
            error_type=type(exc).__name__,
            retry_attempt=retry_attempt,
            settings=settings,
            exception=exc,
        )
        raise

    await record_pipeline_lifecycle_event(
        pipeline_phase=pipeline_phase,
        status=status.value,
        message=f"{pipeline_phase} task {status.value}.",
        correlation=correlation,
        duration_ms=duration_ms(start, perf_counter()),
        retry_attempt=retry_attempt,
        settings=settings,
    )
    return status


async def record_pipeline_lifecycle_event(
    *,
    pipeline_phase: str,
    status: str,
    message: str,
    level: str = "info",
    duration_ms: int | None = None,
    error_type: str | None = None,
    correlation: CorrelationSnapshot,
    retry_attempt: int | None = None,
    settings: Settings,
    exception: BaseException | None = None,
) -> None:
    if settings.pipeline_diagnostic_detail is PipelineDiagnosticDetail.OFF:
        return
    if (
        settings.pipeline_diagnostic_detail is PipelineDiagnosticDetail.STANDARD
        and status == "started"
    ):
        return

    event = DiagnosticEvent(
        event_name=f"document_pipeline.{pipeline_phase}.{status}",
        message=message,
        correlation=correlation.merge(pipeline_phase=pipeline_phase),
        level=level,
        status=status,
        duration_ms=duration_ms,
        error_type=error_type,
        fields=(None if retry_attempt is None else {"retry_attempt": retry_attempt}),
    )
    if settings.diagnostic_event_persistence_enabled:
        await DiagnosticRecorder(
            None,
            settings,
            session_factory_context=task_session_factory_context,
        ).record(event, exception=exception)
        return
    await DiagnosticRecorder(None, settings).record(event, exception=exception)


async def async_record_pipeline_enqueue_event(
    enqueued_task: pipeline_publication.EnqueuedPipelineTask,
    *,
    retry_attempt: int | None = None,
    settings: Settings,
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    if settings.pipeline_diagnostic_detail is PipelineDiagnosticDetail.OFF:
        return

    correlation = CorrelationSnapshot(
        document_id=enqueued_task.document_id,
        celery_task_id=enqueued_task.celery_task_id,
        parent_request_id=enqueued_task.parent_request_id,
        pipeline_phase=enqueued_task.pipeline_phase,
    )
    message = f"{enqueued_task.pipeline_phase} task enqueued."
    event = DiagnosticEvent(
        event_name=f"document_pipeline.{enqueued_task.pipeline_phase}.enqueued",
        message=message,
        correlation=correlation,
        status="enqueued",
        fields=(None if retry_attempt is None else {"retry_attempt": retry_attempt}),
    )
    await DiagnosticRecorder(session_factory, settings).record(event)


def _log_correlation(correlation: CorrelationSnapshot) -> dict[str, Any]:
    return correlation.to_logger_extra(
        allowed_fields=(
            "document_id",
            "celery_task_id",
            "parent_request_id",
            "pipeline_phase",
        )
    )
