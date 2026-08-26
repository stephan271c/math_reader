"""Task-level pipeline diagnostic helpers.

Lifecycle and enqueue helpers emit safe structured logs and low-cardinality
metrics. Use PipelineStageRecorder for finer user-visible pipeline stages.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from enum import StrEnum
import logging
from time import perf_counter
from uuid import UUID

from app.core.config import PipelineDiagnosticDetail, Settings
import app.document_pipeline.publication as pipeline_publication
from app.observability.contracts import CorrelationSnapshot, DiagnosticEvent
from app.observability.diagnostics import DiagnosticRecorder
from app.observability.timing import duration_ms


logger = logging.getLogger(__name__)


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
        except Exception as exc:
            try:
                logger.error(
                    "Pipeline task failed. failure_stage=%s failure_code=%s "
                    "error_type=%s",
                    pipeline_phase,
                    "unexpected_exception",
                    _bounded_error_code(exc),
                    extra={
                        **correlation.to_logger_extra(),
                        "failure_stage": pipeline_phase,
                        "failure_code": "unexpected_exception",
                        "error_type": _bounded_error_code(exc),
                    },
                    exc_info=(type(exc), exc, exc.__traceback__),
                )
            except BaseException:  # noqa: BLE001
                pass
            raise

    start = perf_counter()
    if settings.pipeline_diagnostic_detail is PipelineDiagnosticDetail.VERBOSE:
        await record_pipeline_lifecycle_event(
            pipeline_phase=pipeline_phase,
            status="started",
            correlation=correlation,
            settings=settings,
        )
    try:
        outcome = await operation(correlation)
        status = _pipeline_task_outcome_status(outcome)
    except Exception as exc:
        await record_pipeline_lifecycle_event(
            pipeline_phase=pipeline_phase,
            status="failed",
            level="error",
            correlation=correlation,
            duration_ms=duration_ms(start, perf_counter()),
            error_type=type(exc).__name__,
            failure_stage=pipeline_phase,
            failure_code="unexpected_exception",
            exception=exc,
            settings=settings,
        )
        raise

    await record_pipeline_lifecycle_event(
        pipeline_phase=pipeline_phase,
        status=status.value,
        correlation=correlation,
        duration_ms=duration_ms(start, perf_counter()),
        settings=settings,
    )
    return status


async def record_pipeline_lifecycle_event(
    *,
    pipeline_phase: str,
    status: str,
    level: str = "info",
    duration_ms: int | None = None,
    error_type: str | None = None,
    failure_stage: str | None = None,
    failure_code: str | None = None,
    exception: BaseException | None = None,
    correlation: CorrelationSnapshot,
    settings: Settings,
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
        correlation=correlation.merge(pipeline_phase=pipeline_phase),
        level=level,
        status=status,
        duration_ms=duration_ms,
        error_type=error_type,
        failure_stage=failure_stage,
        failure_code=failure_code,
    )
    await DiagnosticRecorder().record(event, exception=exception)


async def async_record_pipeline_enqueue_event(
    enqueued_task: pipeline_publication.EnqueuedPipelineTask,
    *,
    settings: Settings,
) -> None:
    if settings.pipeline_diagnostic_detail is PipelineDiagnosticDetail.OFF:
        return

    correlation = CorrelationSnapshot(
        document_id=enqueued_task.document_id,
        celery_task_id=enqueued_task.celery_task_id,
        parent_request_id=enqueued_task.parent_request_id,
        pipeline_phase=enqueued_task.pipeline_phase,
    )
    event = DiagnosticEvent(
        event_name=f"document_pipeline.{enqueued_task.pipeline_phase}.enqueued",
        correlation=correlation,
        status="enqueued",
    )
    await DiagnosticRecorder().record(event)


def _bounded_error_code(exc: Exception) -> str:
    error_code = type(exc).__name__
    if (
        error_code.isascii()
        and len(error_code) <= 128
        and error_code.replace("_", "a").isalnum()
    ):
        return error_code
    return "Exception"
