from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
import inspect
import logging
from time import perf_counter
from typing import Any, TypeVar
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings
from app.observability.contracts import CorrelationSnapshot, ObservabilityEventRecord
from app.observability.service import ObservabilityService


@dataclass(frozen=True, slots=True)
class StageRecorderConfig:
    pipeline_phase: str
    event_type_prefix: str
    stage_log_extra_key: str
    db_failure_message: str
    include_duration_and_error_in_payload: bool = False


@dataclass(frozen=True, slots=True)
class ObservedStageExceptionStatus:
    exception_type: type[Exception]
    status: str
    message: str | Callable[[Exception], str]
    level: str = "info"
    payload: (
        Mapping[str, Any] | Callable[[Exception], Mapping[str, Any] | None] | None
    ) = None


class PipelineStageRecorder:
    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        settings: Settings,
        *,
        document_id: UUID,
        logger: logging.Logger,
        logger_name: str,
        config: StageRecorderConfig,
    ) -> None:
        self.session_factory = session_factory
        self.settings = settings
        self.document_id = document_id
        self.logger = logger
        self.logger_name = logger_name
        self.config = config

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
        payload = {"stage": stage, "status": status}
        if self.config.include_duration_and_error_in_payload:
            if duration_ms is not None:
                payload["duration_ms"] = duration_ms
            if error_type is not None:
                payload["error_type"] = error_type
            if error_message is not None:
                payload["error_message"] = error_message
        payload.update(payload_json or {})

        correlation = self._correlation()
        log_extra = {
            **correlation.to_logger_extra(),
            self.config.stage_log_extra_key: stage,
            "pipeline_status": status,
            "duration_ms": duration_ms,
            "error_type": error_type,
            "error_message": error_message,
        }
        self.logger.log(_log_level(level), message, extra=log_extra)

        service = ObservabilityService(self.session_factory, self.settings)
        record = ObservabilityEventRecord(
            level=level,
            event_type=f"{self.config.event_type_prefix}.{stage}.{status}",
            message=message,
            logger_name=self.logger_name,
            status=status,
            duration_ms=duration_ms,
            error_type=error_type,
            error_message=error_message,
            payload_json=payload,
            correlation=correlation,
        )
        try:
            if session is not None:
                await service.record_event_record_in_session(
                    session=session,
                    record=record,
                )
                return
            await service.record_event_record(record)
        except Exception:
            self.logger.warning(self.config.db_failure_message, exc_info=True)

    def _correlation(self) -> CorrelationSnapshot:
        return CorrelationSnapshot.from_context().merge(
            document_id=self.document_id,
            pipeline_phase=self.config.pipeline_phase,
        )


T = TypeVar("T")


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
    await recorder.record(
        stage=stage,
        status=started_status,
        message=started_message,
        payload_json=_payload_snapshot(started_payload),
    )
    started_at = perf_counter()
    try:
        result = operation()
        if inspect.isawaitable(result):
            result = await result
    except Exception as exc:
        policy = _exception_status(exception_statuses, exc)
        if policy is not None:
            try:
                policy_kwargs = {
                    "stage": stage,
                    "status": policy.status,
                    "message": _policy_message(policy, exc),
                    "level": policy.level,
                    "duration_ms": duration_ms(started_at),
                    "payload_json": _policy_payload(policy, exc),
                }
            except Exception as policy_exc:
                try:
                    await recorder.record(
                        **_policy_failure_fallback_kwargs(
                            stage=stage,
                            started_message=started_message,
                            policy=policy,
                            original_exc=exc,
                            policy_exc=policy_exc,
                            started_at=started_at,
                        )
                    )
                except Exception:
                    recorder.logger.warning(
                        "Failed to record observed stage exception policy event.",
                        exc_info=True,
                    )
            else:
                try:
                    await recorder.record(**policy_kwargs)
                except Exception:
                    recorder.logger.warning(
                        "Failed to record observed stage exception policy event.",
                        exc_info=True,
                    )
            raise
        await recorder.record(
            stage=stage,
            status="failed",
            message=failed_message
            or f"{started_message.removesuffix(' started.')} failed.",
            level="error",
            duration_ms=duration_ms(started_at),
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
        duration_ms=duration_ms(started_at),
        payload_json=payload,
    )
    return result


def duration_ms(started_at: float) -> int:
    return max(0, round((perf_counter() - started_at) * 1000))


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


def _policy_failure_fallback_kwargs(
    *,
    stage: str,
    started_message: str,
    policy: ObservedStageExceptionStatus | None,
    original_exc: Exception,
    policy_exc: Exception,
    started_at: float,
) -> dict[str, Any]:
    payload = {
        "observability_policy_failed": True,
        "policy_error_type": type(policy_exc).__name__,
        "policy_error_message": str(policy_exc),
    }
    return {
        "stage": stage,
        "status": _safe_policy_attr(policy, "status", "failed"),
        "message": f"{started_message.removesuffix(' started.')} failed.",
        "level": _safe_policy_attr(policy, "level", "error"),
        "duration_ms": duration_ms(started_at),
        "error_type": type(original_exc).__name__,
        "error_message": str(original_exc),
        "payload_json": payload,
    }


def _safe_policy_attr(
    policy: ObservedStageExceptionStatus | None,
    attr: str,
    default: str,
) -> str:
    if policy is None:
        return default
    try:
        value = getattr(policy, attr)
    except Exception:  # noqa: BLE001
        return default
    return value if isinstance(value, str) else default


def _payload_snapshot(payload: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if payload is None:
        return None
    return dict(payload)


def _log_level(level: str) -> int:
    if level == "error":
        return logging.ERROR
    if level == "warning":
        return logging.WARNING
    if level == "debug":
        return logging.DEBUG
    return logging.INFO
