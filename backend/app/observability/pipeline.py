from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from enum import StrEnum
import logging
from time import perf_counter
from typing import Any
from uuid import UUID

from app.core.config import Settings, get_settings
from app.db.session import task_session_factory_context
from app.observability.context import (
    bind_correlation_context,
    get_correlation_context,
)
from app.observability.contracts import CorrelationSnapshot, ObservabilityEventRecord
from app.observability.service import ObservabilityService


logger = logging.getLogger(__name__)

PARENT_REQUEST_ID_HEADER = "parent_request_id"


@dataclass(frozen=True, slots=True)
class EnqueuedPipelineTask:
    pipeline_phase: str
    document_id: UUID | str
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


def current_parent_request_id() -> str | None:
    context = get_correlation_context()
    request_id = context.get("request_id")
    if isinstance(request_id, str) and request_id:
        return request_id
    parent_request_id = context.get("parent_request_id")
    if isinstance(parent_request_id, str) and parent_request_id:
        return parent_request_id
    return None


def pipeline_task_headers(parent_request_id: str | None) -> dict[str, str]:
    if not parent_request_id:
        return {}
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
    return task_id if isinstance(task_id, str) and task_id else None


class PipelineTaskDispatcher:
    def dispatch(
        self,
        *,
        spec: PipelineTaskDispatchSpec,
        document_id: UUID | str,
        args: list[Any],
    ) -> EnqueuedPipelineTask:
        parent_request_id = current_parent_request_id()
        result = spec.task.apply_async(
            args=args,
            queue=spec.queue,
            headers=pipeline_task_headers(parent_request_id),
        )
        return EnqueuedPipelineTask(
            pipeline_phase=spec.pipeline_phase,
            document_id=document_id,
            celery_task_id=celery_task_id(result),
            parent_request_id=parent_request_id,
        )

    async def dispatch_and_record(
        self,
        *,
        spec: PipelineTaskDispatchSpec,
        document_id: UUID | str,
        args: list[Any],
        settings: Settings | None = None,
    ) -> EnqueuedPipelineTask:
        dispatch = self.dispatch(spec=spec, document_id=document_id, args=args)
        await async_record_enqueued_pipeline_task(dispatch, settings=settings)
        return dispatch

    def dispatch_and_record_sync(
        self,
        *,
        spec: PipelineTaskDispatchSpec,
        document_id: UUID | str,
        args: list[Any],
        function_name: str,
        settings: Settings | None = None,
    ) -> EnqueuedPipelineTask:
        ensure_no_running_event_loop_for_sync_enqueue(function_name)
        dispatch = self.dispatch(spec=spec, document_id=document_id, args=args)
        record_enqueued_pipeline_task(dispatch, settings=settings)
        return dispatch


def celery_retry_attempt(celery_request: object | None) -> int | None:
    retries = getattr(celery_request, "retries", None)
    if isinstance(retries, int):
        return retries
    return None


def celery_parent_request_id(celery_request: object | None) -> str | None:
    headers = getattr(celery_request, "headers", None)
    if not isinstance(headers, Mapping):
        return None
    parent_request_id = headers.get(PARENT_REQUEST_ID_HEADER)
    return (
        parent_request_id
        if isinstance(parent_request_id, str) and parent_request_id
        else None
    )


@contextmanager
def bind_pipeline_task_context(
    *,
    document_id: UUID | str,
    pipeline_phase: str,
    celery_request: object | None,
):
    with bind_correlation_context(
        _pipeline_task_correlation(
            document_id=document_id,
            pipeline_phase=pipeline_phase,
            celery_request=celery_request,
        )
    ):
        yield


async def run_pipeline_task_lifecycle(
    *,
    document_id: UUID | str,
    pipeline_phase: str,
    celery_request: object | None,
    operation: Callable[[], Awaitable[PipelineTaskOutcome | None]],
    settings: Settings | None = None,
) -> PipelineTaskOutcome:
    resolved_settings = settings or get_settings()
    correlation = _pipeline_task_correlation(
        document_id=document_id,
        pipeline_phase=pipeline_phase,
        celery_request=celery_request,
    )
    with bind_correlation_context(correlation):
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
            outcome = await operation()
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

        status = (
            PipelineTaskOutcome.SKIPPED
            if outcome == PipelineTaskOutcome.SKIPPED
            else PipelineTaskOutcome.COMPLETED
        )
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
    correlation: Mapping[str, Any] | None = None,
    retry_attempt: int | None = None,
    settings: Settings | None = None,
) -> None:
    payload = _event_payload(status=status, retry_attempt=retry_attempt)
    correlation_snapshot = CorrelationSnapshot.from_context().merge(
        correlation,
        pipeline_phase=pipeline_phase,
    )
    log_extra = {
        "duration_ms": duration_ms,
        "error_message": error_message,
        "error_type": error_type,
        "pipeline_status": status,
        "retry_attempt": retry_attempt,
    }
    log_extra.update(_log_correlation(correlation_snapshot))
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
            ).record_event_record(
                ObservabilityEventRecord(
                    event_type=_event_type(pipeline_phase, status),
                    message=message,
                    level=level,
                    logger_name=__name__,
                    status=status,
                    duration_ms=duration_ms,
                    error_type=error_type,
                    error_message=error_message,
                    correlation=correlation_snapshot,
                    payload_json=payload,
                )
            )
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
    payload = _event_payload(
        status="enqueued",
        retry_attempt=retry_attempt,
        parent_request_id=parent_request_id,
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
            event_type=_event_type(pipeline_phase, "enqueued"),
            message=message,
            correlation=correlation,
            payload_json=payload,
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
) -> dict[str, Any]:
    return _valid_correlation(
        {
            "document_id": _document_uuid(document_id),
            "celery_task_id": celery_task_id(celery_request),
            "parent_request_id": celery_parent_request_id(celery_request),
            "pipeline_phase": pipeline_phase,
        }
    )


def _enqueue_correlation(
    *,
    document_id: UUID | str,
    celery_task_id: str | None,
    parent_request_id: str | None,
    pipeline_phase: str,
) -> dict[str, Any]:
    return _valid_correlation(
        {
            "document_id": _document_uuid(document_id),
            "celery_task_id": celery_task_id,
            "parent_request_id": parent_request_id,
            "pipeline_phase": pipeline_phase,
        }
    )


def _valid_correlation(fields: Mapping[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in fields.items() if value is not None}


def _document_uuid(document_id: UUID | str) -> UUID | None:
    if isinstance(document_id, UUID):
        return document_id
    try:
        return UUID(str(document_id))
    except (TypeError, ValueError, AttributeError):
        return None


def _log_correlation(
    correlation: Mapping[str, Any] | CorrelationSnapshot | None,
) -> dict[str, Any]:
    if isinstance(correlation, CorrelationSnapshot):
        return correlation.to_logger_extra(
            allowed_fields=(
                "document_id",
                "celery_task_id",
                "parent_request_id",
                "pipeline_phase",
            )
        )
    correlation = correlation or {}
    return {
        key: value
        for key, value in {
            "document_id": correlation.get("document_id"),
            "celery_task_id": correlation.get("celery_task_id"),
            "parent_request_id": correlation.get("parent_request_id"),
            "pipeline_phase": correlation.get("pipeline_phase"),
        }.items()
        if value not in (None, "")
    }


async def _record_enqueue_event(
    *,
    pipeline_phase: str,
    event_type: str,
    message: str,
    correlation: Mapping[str, Any],
    payload_json: dict[str, Any],
    settings: Settings,
) -> None:
    correlation_snapshot = CorrelationSnapshot.from_context().merge(
        correlation,
        pipeline_phase=pipeline_phase,
    )
    async with task_session_factory_context() as session_factory:
        await ObservabilityService(session_factory, settings).record_event_record(
            ObservabilityEventRecord(
                event_type=event_type,
                message=message,
                level="info",
                logger_name=__name__,
                correlation=correlation_snapshot,
                status="enqueued",
                payload_json=payload_json,
            )
        )


def _duration_ms(start: float) -> int:
    return max(0, round((perf_counter() - start) * 1000))


def _event_type(pipeline_phase: str, status: str) -> str:
    return f"document_pipeline.{pipeline_phase}.{status}"


def _event_payload(
    *,
    status: str,
    retry_attempt: int | None,
    parent_request_id: str | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {"status": status}
    if retry_attempt is not None:
        payload["retry_attempt"] = retry_attempt
    if parent_request_id is not None:
        payload["parent_request_id"] = parent_request_id
    return payload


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
