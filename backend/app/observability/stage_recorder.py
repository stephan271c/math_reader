"""Pipeline stage observability helpers.

PipelineStageRecorder.record() is the stage-level dual emitter: it writes a
normal structured log line and stores an ObservabilityEvent row on a
best-effort basis. Use it for user-visible pipeline timeline stages, not for
ordinary process logs.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
import inspect
import logging
from time import perf_counter
from typing import Any, TypeVar, cast, overload
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings
from app.observability.contracts import CorrelationSnapshot
from app.observability.event_factories import StageEventFactory
from app.observability.service import ObservabilityService
from app.observability.timing import duration_ms


_STAGE_LOG_LEVELS = {
    "debug": logging.DEBUG,
    "info": logging.INFO,
    "warning": logging.WARNING,
    "error": logging.ERROR,
}


@dataclass(frozen=True, slots=True)
class StageRecorderConfig:
    """Static naming contract for a family of pipeline stage events."""

    pipeline_phase: str
    event_type_prefix: str
    stage_log_extra_key: str
    include_duration_and_error_in_payload: bool = False


@dataclass(frozen=True, slots=True)
class ObservedStageExceptionStatus:
    """Map a domain exception to an observed status while still re-raising it."""

    exception_type: type[Exception]
    status: str
    message: str | Callable[[Exception], str]
    level: str = "info"
    payload: (
        Mapping[str, Any] | Callable[[Exception], Mapping[str, Any] | None] | None
    ) = None


class PipelineStageRecorder:
    """Dual emitter for user-visible stage logs and persisted event records."""

    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        settings: Settings,
        *,
        document_id: UUID,
        correlation: CorrelationSnapshot,
        logger: logging.Logger,
        logger_name: str,
        config: StageRecorderConfig,
        static_log_extra: Mapping[str, Any] | None = None,
        static_payload_json: Mapping[str, Any] | None = None,
    ) -> None:
        self.session_factory = session_factory
        self.settings = settings
        self.document_id = document_id
        self.correlation = correlation.merge(
            document_id=document_id,
            pipeline_phase=config.pipeline_phase,
        )
        self.logger = logger
        self.logger_name = logger_name
        self.config = config
        self.static_log_extra = dict(static_log_extra or {})
        self.static_payload_json = dict(static_payload_json or {})
        self.event_factory = StageEventFactory(
            pipeline_phase=config.pipeline_phase,
            event_type_prefix=config.event_type_prefix,
            logger_name=logger_name,
            include_duration_and_error_in_payload=(
                config.include_duration_and_error_in_payload
            ),
        )

    async def record(
        self,
        *,
        stage: str,
        status: str,
        message: str,
        level: str = "info",
        duration_ms: int | None = None,
        error_type: str | None = None,
        error_message: str | None = None,
        payload_json: dict[str, Any] | None = None,
        session: AsyncSession | None = None,
    ) -> None:
        python_log_level = _log_level(level)
        correlation = self.correlation
        event_payload = _merge_static_fields(
            self.static_payload_json,
            payload_json,
            destination="stage event payload",
        )
        record = self.event_factory.record(
            stage=stage,
            status=status,
            message=message,
            level=level,
            duration_ms=duration_ms,
            error_type=error_type,
            error_message=error_message,
            payload_json=event_payload,
            correlation=correlation,
        )
        log_extra = {
            **self.static_log_extra,
            **correlation.to_logger_extra(),
            self.config.stage_log_extra_key: stage,
            "pipeline_status": status,
            "duration_ms": duration_ms,
            "error_type": error_type,
            "error_message": error_message,
        }
        self.logger.log(python_log_level, message, extra=log_extra)

        service = ObservabilityService(self.session_factory, self.settings)
        if session is not None:
            await service.record_event_record_in_session(
                session=session,
                record=record,
            )
            return
        await service.record_event_record(record)


T = TypeVar("T")


@overload
async def run_observed_stage(
    *,
    recorder: PipelineStageRecorder,
    stage: str,
    started_message: str,
    completed_message: str,
    operation: Callable[[], Awaitable[T]],
    completed_status: str = "completed",
    started_status: str = "started",
    started_payload: Mapping[str, Any] | None = None,
    completed_payload: Callable[[T], dict[str, Any] | None]
    | Mapping[str, Any]
    | None = None,
    failed_message: str | None = None,
    failed_payload: Mapping[str, Any] | None = None,
    exception_statuses: Sequence[ObservedStageExceptionStatus] = (),
) -> T: ...


@overload
async def run_observed_stage(
    *,
    recorder: PipelineStageRecorder,
    stage: str,
    started_message: str,
    completed_message: str,
    operation: Callable[[], T],
    completed_status: str = "completed",
    started_status: str = "started",
    started_payload: Mapping[str, Any] | None = None,
    completed_payload: Callable[[T], dict[str, Any] | None]
    | Mapping[str, Any]
    | None = None,
    failed_message: str | None = None,
    failed_payload: Mapping[str, Any] | None = None,
    exception_statuses: Sequence[ObservedStageExceptionStatus] = (),
) -> T: ...


async def run_observed_stage(
    *,
    recorder: PipelineStageRecorder,
    stage: str,
    started_message: str,
    completed_message: str,
    operation: Callable[[], Awaitable[T] | T],
    completed_status: str = "completed",
    started_status: str = "started",
    started_payload: Mapping[str, Any] | None = None,
    completed_payload: Callable[[T], dict[str, Any] | None]
    | Mapping[str, Any]
    | None = None,
    failed_message: str | None = None,
    failed_payload: Mapping[str, Any] | None = None,
    exception_statuses: Sequence[ObservedStageExceptionStatus] = (),
) -> T:
    """Emit lifecycle events around one pipeline operation.

    The returned value and raised exception are the operation's domain contract;
    exception policies may record configured statuses instead of ``failed``.
    """

    await recorder.record(
        stage=stage,
        status=started_status,
        message=started_message,
        payload_json=_payload_snapshot(started_payload),
    )
    # The duration intentionally excludes the started event write so completed
    # and failed timings describe only the observed operation body.
    started_at = perf_counter()
    try:
        maybe_result = operation()
        result: T
        if inspect.isawaitable(maybe_result):
            result = await cast(Awaitable[T], maybe_result)
        else:
            result = cast(T, maybe_result)
    except Exception as exc:
        policy = _exception_status(exception_statuses, exc)
        if policy is not None:
            _log_level(policy.level)
            message = _policy_message(policy, exc)
            payload_json = _policy_payload(policy, exc)
            elapsed_ms = duration_ms(started_at, perf_counter())
            await recorder.record(
                stage=stage,
                status=policy.status,
                message=message,
                level=policy.level,
                duration_ms=elapsed_ms,
                payload_json=payload_json,
            )
            raise
        await recorder.record(
            stage=stage,
            status="failed",
            message=failed_message
            or f"{started_message.removesuffix(' started.')} failed.",
            level="error",
            duration_ms=duration_ms(started_at, perf_counter()),
            error_type=type(exc).__name__,
            error_message=str(exc),
            payload_json=_payload_snapshot(failed_payload),
        )
        raise

    payload = _completed_payload(completed_payload, result)
    await recorder.record(
        stage=stage,
        status=completed_status,
        message=completed_message,
        duration_ms=duration_ms(started_at, perf_counter()),
        payload_json=payload,
    )
    return result


def _completed_payload(
    completed_payload: Callable[[T], dict[str, Any] | None] | Mapping[str, Any] | None,
    result: T,
) -> dict[str, Any] | None:
    if completed_payload is None:
        return None
    if callable(completed_payload):
        return _payload_snapshot(completed_payload(result))
    return _payload_snapshot(completed_payload)


def _exception_status(
    exception_statuses: Sequence[ObservedStageExceptionStatus],
    exc: Exception,
) -> ObservedStageExceptionStatus | None:
    for policy in exception_statuses:
        if isinstance(exc, policy.exception_type):
            return policy
    return None


def _policy_message(
    policy: ObservedStageExceptionStatus,
    exc: Exception,
) -> str:
    if callable(policy.message):
        return policy.message(exc)
    return policy.message


def _policy_payload(
    policy: ObservedStageExceptionStatus,
    exc: Exception,
) -> dict[str, Any] | None:
    if policy.payload is None:
        return None
    if callable(policy.payload):
        return _payload_snapshot(policy.payload(exc))
    return _payload_snapshot(policy.payload)


def _payload_snapshot(payload: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if payload is None:
        return None
    return dict(payload)


def _merge_static_fields(
    static_fields: Mapping[str, Any],
    supplied_fields: Mapping[str, Any] | None,
    *,
    destination: str,
) -> dict[str, Any] | None:
    if not static_fields and supplied_fields is None:
        return None
    supplied = dict(supplied_fields or {})
    collisions = set(static_fields).intersection(supplied)
    if collisions:
        raise ValueError(
            f"{destination} cannot override static field(s): "
            + ", ".join(sorted(collisions))
        )
    return {**static_fields, **supplied}


def _log_level(level: str) -> int:
    if level in _STAGE_LOG_LEVELS:
        return _STAGE_LOG_LEVELS[level]
    supported_levels = ", ".join(sorted(_STAGE_LOG_LEVELS))
    raise ValueError(
        f"Unsupported stage log level {level!r}; expected one of: {supported_levels}."
    )
