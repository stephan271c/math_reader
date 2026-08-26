"""Policy helpers for log-first document-pipeline stage diagnostics."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
import inspect
import logging
from time import perf_counter
from typing import TypeVar, cast, overload
from uuid import UUID

from app.core.config import PipelineDiagnosticDetail
from app.observability.contracts import (
    CorrelationSnapshot,
    DiagnosticEvent,
    validate_diagnostic_event_token,
)
from app.observability.diagnostics import DiagnosticRecorder
from app.observability.timing import duration_ms


_STAGE_LOG_LEVELS = {
    "debug": logging.DEBUG,
    "info": logging.INFO,
    "warning": logging.WARNING,
    "error": logging.ERROR,
}
logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ObservedStageExceptionStatus:
    """Map a domain exception to an observed status while still re-raising it."""

    exception_type: type[Exception]
    status: str
    level: str = "info"

    def __post_init__(self) -> None:
        if not isinstance(self.exception_type, type) or not issubclass(
            self.exception_type, Exception
        ):
            raise TypeError("observed stage exception_type must be an Exception type")
        validate_diagnostic_event_token("status", self.status)
        _log_level(self.level)


class PipelineStageRecorder:
    """Apply pipeline detail policy before forwarding a stage diagnostic."""

    def __init__(
        self,
        diagnostic_recorder: DiagnosticRecorder,
        *,
        detail: PipelineDiagnosticDetail,
        document_id: UUID,
        correlation: CorrelationSnapshot,
        pipeline_phase: str,
        event_name_prefix: str,
    ) -> None:
        self.detail = detail
        self.document_id = document_id
        self.diagnostic_recorder = diagnostic_recorder
        self.correlation = correlation.merge(
            document_id=document_id,
            pipeline_phase=pipeline_phase,
        )
        validate_diagnostic_event_token("event_name_prefix", event_name_prefix)
        self.event_name_prefix = event_name_prefix

    def event_enabled(self, *, status: str) -> bool:
        """Return whether this stage event belongs to the configured level."""

        if self.detail is PipelineDiagnosticDetail.OFF:
            return False
        if self.detail is PipelineDiagnosticDetail.STANDARD:
            return status not in {"attempted", "started"}
        return True

    async def record(
        self,
        *,
        stage: str,
        status: str,
        level: str = "info",
        duration_ms: int | None = None,
        error_type: str | None = None,
        failure_stage: str | None = None,
        failure_code: str | None = None,
        exception: BaseException | None = None,
    ) -> None:
        validate_diagnostic_event_token("stage", stage)
        validate_diagnostic_event_token("status", status)
        _log_level(level)
        if not self.event_enabled(status=status):
            return
        await self.diagnostic_recorder.record(
            DiagnosticEvent(
                event_name=f"{self.event_name_prefix}.{stage}.{status}",
                correlation=self.correlation,
                level=level,
                status=status,
                duration_ms=duration_ms,
                error_type=error_type,
                failure_stage=failure_stage,
                failure_code=failure_code,
            ),
            exception=exception,
        )


T = TypeVar("T")


@overload
async def run_observed_stage(
    *,
    recorder: PipelineStageRecorder,
    stage: str,
    operation: Callable[[], Awaitable[T]],
    completed_status: str = "completed",
    started_status: str = "started",
    exception_statuses: Sequence[ObservedStageExceptionStatus] = (),
) -> T: ...


@overload
async def run_observed_stage(
    *,
    recorder: PipelineStageRecorder,
    stage: str,
    operation: Callable[[], T],
    completed_status: str = "completed",
    started_status: str = "started",
    exception_statuses: Sequence[ObservedStageExceptionStatus] = (),
) -> T: ...


async def run_observed_stage(
    *,
    recorder: PipelineStageRecorder,
    stage: str,
    operation: Callable[[], Awaitable[T] | T],
    completed_status: str = "completed",
    started_status: str = "started",
    exception_statuses: Sequence[ObservedStageExceptionStatus] = (),
) -> T:
    """Emit lifecycle events around one pipeline operation.

    The returned value and raised exception are the operation's domain contract;
    exception policies may record configured statuses instead of ``failed``.
    """

    policies = _validate_observed_stage_configuration(
        stage=stage,
        completed_status=completed_status,
        started_status=started_status,
        exception_statuses=exception_statuses,
    )
    if recorder.detail is PipelineDiagnosticDetail.OFF:
        maybe_result = operation()
        if inspect.isawaitable(maybe_result):
            return await cast(Awaitable[T], maybe_result)
        return cast(T, maybe_result)

    if recorder.event_enabled(status=started_status):
        await recorder.record(stage=stage, status=started_status)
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
        policy = _exception_status(policies, exc)
        if policy is not None:
            if recorder.event_enabled(status=policy.status):
                _log_level(policy.level)
                await recorder.record(
                    stage=stage,
                    status=policy.status,
                    level=policy.level,
                    duration_ms=duration_ms(started_at, perf_counter()),
                )
        elif recorder.event_enabled(status="failed"):
            await recorder.record(
                stage=stage,
                status="failed",
                level="error",
                duration_ms=duration_ms(started_at, perf_counter()),
                error_type=_bounded_error_type(exc),
                failure_stage=stage,
                failure_code="unexpected_exception",
                exception=exc,
            )
        raise

    if recorder.event_enabled(status=completed_status):
        await recorder.record(
            stage=stage,
            status=completed_status,
            duration_ms=duration_ms(started_at, perf_counter()),
        )
    return result


def _validate_observed_stage_configuration(
    *,
    stage: str,
    completed_status: str,
    started_status: str,
    exception_statuses: Sequence[ObservedStageExceptionStatus],
) -> tuple[ObservedStageExceptionStatus, ...]:
    """Validate trusted lifecycle vocabulary before domain work can begin."""

    validate_diagnostic_event_token("stage", stage)
    validate_diagnostic_event_token("status", completed_status)
    validate_diagnostic_event_token("status", started_status)
    policies = tuple(exception_statuses)
    if any(not isinstance(policy, ObservedStageExceptionStatus) for policy in policies):
        raise TypeError(
            "exception_statuses must contain ObservedStageExceptionStatus values"
        )
    return policies


def _exception_status(
    exception_statuses: Sequence[ObservedStageExceptionStatus],
    exc: Exception,
) -> ObservedStageExceptionStatus | None:
    for policy in exception_statuses:
        if isinstance(exc, policy.exception_type):
            return policy
    return None


def _bounded_error_type(exc: Exception) -> str:
    error_type = type(exc).__name__
    try:
        validate_diagnostic_event_token("error_type", error_type)
    except (TypeError, ValueError):
        return "Exception"
    return error_type


def _log_level(level: str) -> int:
    if level in _STAGE_LOG_LEVELS:
        return _STAGE_LOG_LEVELS[level]
    supported_levels = ", ".join(sorted(_STAGE_LOG_LEVELS))
    raise ValueError(
        f"Unsupported stage log level {level!r}; expected one of: {supported_levels}."
    )
