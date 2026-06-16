"""Task-level pipeline observability helpers.

run_pipeline_task_lifecycle() and enqueue recording helpers emit normal log
lines and best-effort ObservabilityEvent rows for Celery task lifecycle
events. Use PipelineStageRecorder for finer user-visible pipeline stages.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from enum import StrEnum
import logging
from time import perf_counter
from typing import Any
from uuid import UUID

from app.core.config import Settings, get_settings
from app.db.session import task_session_factory_context
from app.observability.contracts import CorrelationSnapshot
from app.observability.event_factories import PipelineEventFactory
from app.observability.service import ObservabilityService
from app.observability.timing import duration_ms_since


logger = logging.getLogger(__name__)

PARENT_REQUEST_ID_HEADER = "parent_request_id"
_MISSING = object()


@dataclass(frozen=True, slots=True)
class EnqueuedPipelineTask:
    pipeline_phase: str
    document_id: UUID
    celery_task_id: str | None
    parent_request_id: str | None


@dataclass(frozen=True, slots=True)
class PipelineTaskDispatchSpec:
    pipeline_phase: str
    task: Any
    queue: str


class PipelineTaskOutcome(StrEnum):
    COMPLETED = "completed"
    SKIPPED = "skipped"


def _pipeline_task_outcome_status(
    outcome: PipelineTaskOutcome | None,
) -> PipelineTaskOutcome:
    if outcome is None:
        return PipelineTaskOutcome.COMPLETED
    if isinstance(outcome, PipelineTaskOutcome):
        return outcome
    raise TypeError(
        "Pipeline lifecycle operation must return PipelineTaskOutcome or None."
    )


def pipeline_task_headers(parent_request_id: str | None) -> dict[str, str]:
    if parent_request_id is None or parent_request_id == "":
        return {}
    if not isinstance(parent_request_id, str):
        raise TypeError("parent_request_id must be a string or None.")
    return {PARENT_REQUEST_ID_HEADER: parent_request_id}


def ensure_no_running_event_loop_for_sync_enqueue(function_name: str) -> None:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return
    raise RuntimeError(
        f"{function_name}() cannot be used inside a running event loop; "
        "use the async enqueue helper instead."
    )


def celery_task_id(celery_request: object | None) -> str | None:
    task_id = getattr(celery_request, "id", None)
    if task_id is None or task_id == "":
        return None
    if not isinstance(task_id, str):
        raise TypeError("Celery task id must be a string or None.")
    return task_id


def require_celery_task_id(celery_result: object) -> str:
    task_id = getattr(celery_result, "id", _MISSING)
    if task_id is _MISSING or task_id is None:
        raise ValueError("Celery dispatch result id must be a non-empty string.")
    if not isinstance(task_id, str):
        raise TypeError("Celery dispatch result id must be a string.")
    if task_id.strip() == "":
        raise ValueError("Celery dispatch result id must be a non-empty string.")
    return task_id


class PipelineTaskDispatcher:
    def dispatch(
        self,
        *,
        spec: PipelineTaskDispatchSpec,
        document_id: UUID | str,
        args: list[Any],
        parent_request_id: str | None,
    ) -> EnqueuedPipelineTask:
        parsed_document_id = parse_document_uuid(document_id)
        result = spec.task.apply_async(
            args=args,
            queue=spec.queue,
            headers=pipeline_task_headers(parent_request_id),
        )
        return EnqueuedPipelineTask(
            pipeline_phase=spec.pipeline_phase,
            document_id=parsed_document_id,
            celery_task_id=require_celery_task_id(result),
            parent_request_id=parent_request_id,
        )

    async def dispatch_and_record(
        self,
        *,
        spec: PipelineTaskDispatchSpec,
        document_id: UUID | str,
        args: list[Any],
        parent_request_id: str | None,
        settings: Settings | None = None,
    ) -> EnqueuedPipelineTask:
        dispatch = self.dispatch(
            spec=spec,
            document_id=document_id,
            args=args,
            parent_request_id=parent_request_id,
        )
        await async_record_enqueued_pipeline_task(dispatch, settings=settings)
        return dispatch

    def dispatch_and_record_sync(
        self,
        *,
        spec: PipelineTaskDispatchSpec,
        document_id: UUID | str,
        args: list[Any],
        parent_request_id: str | None,
        function_name: str,
        settings: Settings | None = None,
    ) -> EnqueuedPipelineTask:
        ensure_no_running_event_loop_for_sync_enqueue(function_name)
        dispatch = self.dispatch(
            spec=spec,
            document_id=document_id,
            args=args,
            parent_request_id=parent_request_id,
        )
        record_enqueued_pipeline_task(dispatch, settings=settings)
        return dispatch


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
        raise TypeError("Celery request headers must be a mapping or None.")
    parent_request_id = headers.get(PARENT_REQUEST_ID_HEADER)
    if parent_request_id is None or parent_request_id == "":
        return None
    if not isinstance(parent_request_id, str):
        raise TypeError("Celery parent_request_id header must be a string or None.")
    return parent_request_id


async def run_pipeline_task_lifecycle(
    *,
    document_id: UUID | str,
    pipeline_phase: str,
    celery_request: object | None,
    operation: Callable[[CorrelationSnapshot], Awaitable[PipelineTaskOutcome | None]],
    settings: Settings | None = None,
) -> PipelineTaskOutcome:
    resolved_settings = settings or get_settings()
    correlation = _pipeline_task_correlation(
        document_id=document_id,
        pipeline_phase=pipeline_phase,
        celery_request=celery_request,
    )
    start = perf_counter()
    retry_attempt = celery_retry_attempt(celery_request)
    await record_pipeline_lifecycle_event(
        pipeline_phase=pipeline_phase,
        status="started",
        message=f"{pipeline_phase} task started.",
        correlation=correlation,
        retry_attempt=retry_attempt,
        settings=resolved_settings,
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
            duration_ms=_duration_ms(start),
            error_type=type(exc).__name__,
            error_message=str(exc),
            retry_attempt=retry_attempt,
            settings=resolved_settings,
        )
        raise

    await record_pipeline_lifecycle_event(
        pipeline_phase=pipeline_phase,
        status=status.value,
        message=f"{pipeline_phase} task {status.value}.",
        correlation=correlation,
        duration_ms=_duration_ms(start),
        retry_attempt=retry_attempt,
        settings=resolved_settings,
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
    error_message: str | None = None,
    correlation: CorrelationSnapshot,
    retry_attempt: int | None = None,
    settings: Settings | None = None,
) -> None:
    factory = PipelineEventFactory(logger_name=__name__)
    record = factory.lifecycle_record(
        pipeline_phase=pipeline_phase,
        status=status,
        message=message,
        correlation=correlation,
        level=level,
        duration_ms=duration_ms,
        error_type=error_type,
        error_message=error_message,
        retry_attempt=retry_attempt,
    )
    log_extra = {
        "duration_ms": duration_ms,
        "error_message": error_message,
        "error_type": error_type,
        "pipeline_status": status,
        "retry_attempt": retry_attempt,
    }
    log_extra.update(_log_correlation(record.correlation))
    logger.log(
        logging.ERROR if level == "error" else logging.INFO,
        _log_message(
            message=message,
            error_type=error_type,
            error_message=error_message,
        ),
        extra=log_extra,
    )
    try:
        async with task_session_factory_context() as session_factory:
            await ObservabilityService(
                session_factory,
                settings or get_settings(),
            ).record_event_record(record)
    except Exception:
        logger.warning("Failed to record pipeline observability event.", exc_info=True)


async def async_record_pipeline_enqueue_event(
    *,
    pipeline_phase: str,
    document_id: UUID | str,
    celery_task_id: str | None,
    parent_request_id: str | None,
    retry_attempt: int | None = None,
    settings: Settings | None = None,
) -> None:
    correlation = _enqueue_correlation(
        document_id=document_id,
        celery_task_id=celery_task_id,
        parent_request_id=parent_request_id,
        pipeline_phase=pipeline_phase,
    )
    message = f"{pipeline_phase} task enqueued."
    logger.info(
        message,
        extra={
            **_log_correlation(correlation),
            "pipeline_status": "enqueued",
            "retry_attempt": retry_attempt,
        },
    )
    try:
        await _record_enqueue_event(
            pipeline_phase=pipeline_phase,
            message=message,
            correlation=correlation,
            parent_request_id=parent_request_id,
            retry_attempt=retry_attempt,
            settings=settings or get_settings(),
        )
    except Exception:
        logger.warning("Failed to record pipeline observability event.", exc_info=True)


async def async_record_enqueued_pipeline_task(
    dispatch: EnqueuedPipelineTask,
    *,
    retry_attempt: int | None = None,
    settings: Settings | None = None,
) -> None:
    await async_record_pipeline_enqueue_event(
        pipeline_phase=dispatch.pipeline_phase,
        document_id=dispatch.document_id,
        celery_task_id=dispatch.celery_task_id,
        parent_request_id=dispatch.parent_request_id,
        retry_attempt=retry_attempt,
        settings=settings,
    )


def record_pipeline_enqueue_event(
    *,
    pipeline_phase: str,
    document_id: UUID | str,
    celery_task_id: str | None,
    parent_request_id: str | None,
    retry_attempt: int | None = None,
    settings: Settings | None = None,
) -> None:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        asyncio.run(
            async_record_pipeline_enqueue_event(
                pipeline_phase=pipeline_phase,
                document_id=document_id,
                celery_task_id=celery_task_id,
                parent_request_id=parent_request_id,
                retry_attempt=retry_attempt,
                settings=settings,
            )
        )
        return
    raise RuntimeError(
        "record_pipeline_enqueue_event() cannot be used inside a running event loop; "
        "await async_record_pipeline_enqueue_event() instead."
    )


def record_enqueued_pipeline_task(
    dispatch: EnqueuedPipelineTask,
    *,
    retry_attempt: int | None = None,
    settings: Settings | None = None,
) -> None:
    record_pipeline_enqueue_event(
        pipeline_phase=dispatch.pipeline_phase,
        document_id=dispatch.document_id,
        celery_task_id=dispatch.celery_task_id,
        parent_request_id=dispatch.parent_request_id,
        retry_attempt=retry_attempt,
        settings=settings,
    )


def _pipeline_task_correlation(
    *,
    document_id: UUID | str,
    pipeline_phase: str,
    celery_request: object | None,
) -> CorrelationSnapshot:
    return CorrelationSnapshot(
        document_id=parse_document_uuid(document_id),
        celery_task_id=celery_task_id(celery_request),
        parent_request_id=celery_parent_request_id(celery_request),
        pipeline_phase=pipeline_phase,
    )


def _enqueue_correlation(
    *,
    document_id: UUID | str,
    celery_task_id: str | None,
    parent_request_id: str | None,
    pipeline_phase: str,
) -> CorrelationSnapshot:
    return CorrelationSnapshot(
        document_id=parse_document_uuid(document_id),
        celery_task_id=celery_task_id,
        parent_request_id=parent_request_id,
        pipeline_phase=pipeline_phase,
    )


def parse_document_uuid(document_id: UUID | str) -> UUID:
    if isinstance(document_id, UUID):
        return document_id
    try:
        return UUID(str(document_id))
    except (TypeError, ValueError, AttributeError):
        raise ValueError(f"Invalid document_id UUID: {document_id!r}.") from None


def _log_correlation(correlation: CorrelationSnapshot) -> dict[str, Any]:
    if not isinstance(correlation, CorrelationSnapshot):
        raise TypeError("correlation must be a CorrelationSnapshot.")
    return correlation.to_logger_extra(
        allowed_fields=(
            "document_id",
            "celery_task_id",
            "parent_request_id",
            "pipeline_phase",
        )
    )


async def _record_enqueue_event(
    *,
    pipeline_phase: str,
    message: str,
    correlation: CorrelationSnapshot,
    parent_request_id: str | None,
    retry_attempt: int | None,
    settings: Settings,
) -> None:
    record = PipelineEventFactory(logger_name=__name__).enqueue_record(
        pipeline_phase=pipeline_phase,
        message=message,
        correlation=correlation,
        retry_attempt=retry_attempt,
        parent_request_id=parent_request_id,
    )
    async with task_session_factory_context() as session_factory:
        await ObservabilityService(session_factory, settings).record_event_record(
            record
        )


def _duration_ms(start: float) -> int:
    return duration_ms_since(start)


def _log_message(
    *,
    message: str,
    error_type: str | None,
    error_message: str | None,
) -> str:
    if not error_type and not error_message:
        return message
    if error_type and error_message:
        return f"{message} {error_type}: {error_message}"
    return f"{message} {error_type or error_message}"
