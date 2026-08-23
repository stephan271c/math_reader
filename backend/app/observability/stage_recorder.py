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
    STAGE_EVENT_RESERVED_FIELD_KEYS,
    CorrelationSnapshot,
    DiagnosticFields,
    DiagnosticEvent,
    JsonValue,
    snapshot_diagnostic_fields,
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
    message: str
    level: str = "info"
    fields: DiagnosticFields | Callable[[Exception], DiagnosticFields | None] | None = (
        None
    )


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
        static_fields: DiagnosticFields | None = None,
    ) -> None:
        self.detail = detail
        self.document_id = document_id
        self.diagnostic_recorder = diagnostic_recorder
        self._configuration_valid = True
        try:
            self.correlation = correlation.merge(
                document_id=document_id,
                pipeline_phase=pipeline_phase,
            )
            validate_diagnostic_event_token("event_name_prefix", event_name_prefix)
            self.static_fields = (
                snapshot_diagnostic_fields(static_fields)
                if static_fields is not None
                else {}
            )
        except Exception:  # noqa: BLE001
            self._configuration_valid = False
            self.correlation = CorrelationSnapshot(document_id=document_id)
            self.static_fields = {}
            _log_stage_telemetry_failure()
        self.event_name_prefix = event_name_prefix

    def event_enabled(self, *, status: str) -> bool:
        """Return whether this stage event belongs to the configured level."""

        if not self._configuration_valid or self.detail is PipelineDiagnosticDetail.OFF:
            return False
        if self.detail is PipelineDiagnosticDetail.STANDARD:
            return status not in {"attempted", "started"}
        return True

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
        fields: DiagnosticFields | None = None,
        exception: BaseException | None = None,
    ) -> None:
        try:
            if not self.event_enabled(status=status):
                return

            event_fields = _merge_static_fields(
                self.static_fields,
                fields,
                destination="stage diagnostic fields",
            )
            validate_diagnostic_event_token("stage", stage)
            validate_diagnostic_event_token("status", status)
            caller_fields = dict(event_fields or {})
            reserved_collisions = STAGE_EVENT_RESERVED_FIELD_KEYS.intersection(
                caller_fields
            )
            if reserved_collisions:
                raise ValueError(
                    "Stage diagnostic fields cannot override reserved field(s): "
                    + ", ".join(sorted(reserved_collisions))
                )
            event = DiagnosticEvent(
                event_name=f"{self.event_name_prefix}.{stage}.{status}",
                message=message,
                correlation=self.correlation,
                level=level,
                status=status,
                duration_ms=duration_ms,
                error_type=error_type,
                error_message=error_message,
                fields={"stage": stage, **caller_fields},
            )
            await self.diagnostic_recorder.record(event, exception=exception)
        except Exception:  # noqa: BLE001
            _log_stage_telemetry_failure()

    async def record_progress(self, *, completed: int, total: int) -> None:
        """Emit a real phase milestone independently of stage payload snapshots."""

        if not self._configuration_valid or self.detail is PipelineDiagnosticDetail.OFF:
            return
        try:
            await self.diagnostic_recorder.record_pipeline_progress(
                phase=self.correlation.pipeline_phase or "unknown",
                completed=completed,
                total=total,
            )
        except Exception:  # noqa: BLE001
            _log_stage_telemetry_failure()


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
    started_fields: DiagnosticFields | None = None,
    completed_fields: Callable[[T], DiagnosticFields | None]
    | DiagnosticFields
    | None = None,
    failed_message: str | None = None,
    failed_fields: DiagnosticFields | None = None,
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
    started_fields: DiagnosticFields | None = None,
    completed_fields: Callable[[T], DiagnosticFields | None]
    | DiagnosticFields
    | None = None,
    failed_message: str | None = None,
    failed_fields: DiagnosticFields | None = None,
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
    started_fields: DiagnosticFields | None = None,
    completed_fields: Callable[[T], DiagnosticFields | None]
    | DiagnosticFields
    | None = None,
    failed_message: str | None = None,
    failed_fields: DiagnosticFields | None = None,
    exception_statuses: Sequence[ObservedStageExceptionStatus] = (),
) -> T:
    """Emit lifecycle events around one pipeline operation.

    The returned value and raised exception are the operation's domain contract;
    exception policies may record configured statuses instead of ``failed``.
    """

    if recorder.detail is PipelineDiagnosticDetail.OFF:
        maybe_result = operation()
        if inspect.isawaitable(maybe_result):
            return await cast(Awaitable[T], maybe_result)
        return cast(T, maybe_result)

    try:
        if recorder.event_enabled(status=started_status):
            await recorder.record(
                stage=stage,
                status=started_status,
                message=started_message,
                fields=started_fields,
            )
    except Exception:  # noqa: BLE001
        _log_stage_telemetry_failure()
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
        try:
            policy = _exception_status(exception_statuses, exc)
            if policy is not None:
                if recorder.event_enabled(status=policy.status):
                    _log_level(policy.level)
                    fields = _policy_fields(policy, exc)
                    elapsed_ms = duration_ms(started_at, perf_counter())
                    await recorder.record(
                        stage=stage,
                        status=policy.status,
                        message=policy.message,
                        level=policy.level,
                        duration_ms=elapsed_ms,
                        fields=fields,
                    )
            elif recorder.event_enabled(status="failed"):
                await recorder.record(
                    stage=stage,
                    status="failed",
                    message=failed_message
                    or f"{started_message.removesuffix(' started.')} failed.",
                    level="error",
                    duration_ms=duration_ms(started_at, perf_counter()),
                    error_type=type(exc).__name__,
                    fields=failed_fields,
                    exception=exc,
                )
        except Exception:  # noqa: BLE001
            _log_stage_telemetry_failure()
        raise

    if recorder.event_enabled(status=completed_status):
        try:
            fields = _completed_fields(completed_fields, result)
            await recorder.record(
                stage=stage,
                status=completed_status,
                message=completed_message,
                duration_ms=duration_ms(started_at, perf_counter()),
                fields=fields,
            )
        except Exception:  # noqa: BLE001
            _log_stage_telemetry_failure()
    return result


def _completed_fields(
    completed_fields: Callable[[T], DiagnosticFields | None] | DiagnosticFields | None,
    result: T,
) -> dict[str, JsonValue] | None:
    if completed_fields is None:
        return None
    if callable(completed_fields):
        return _fields_snapshot(completed_fields(result))
    return _fields_snapshot(completed_fields)


def _exception_status(
    exception_statuses: Sequence[ObservedStageExceptionStatus],
    exc: Exception,
) -> ObservedStageExceptionStatus | None:
    for policy in exception_statuses:
        if isinstance(exc, policy.exception_type):
            return policy
    return None


def _policy_fields(
    policy: ObservedStageExceptionStatus,
    exc: Exception,
) -> dict[str, JsonValue] | None:
    if policy.fields is None:
        return None
    if callable(policy.fields):
        return _fields_snapshot(policy.fields(exc))
    return _fields_snapshot(policy.fields)


def _fields_snapshot(
    fields: DiagnosticFields | None,
) -> dict[str, JsonValue] | None:
    if fields is None:
        return None
    return snapshot_diagnostic_fields(fields)


def _merge_static_fields(
    static_fields: DiagnosticFields,
    supplied_fields: DiagnosticFields | None,
    *,
    destination: str,
) -> dict[str, JsonValue] | None:
    if not static_fields and supplied_fields is None:
        return None
    supplied = (
        snapshot_diagnostic_fields(supplied_fields)
        if supplied_fields is not None
        else {}
    )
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


def _log_stage_telemetry_failure() -> None:
    logger.warning("Failed to emit pipeline stage telemetry.")
