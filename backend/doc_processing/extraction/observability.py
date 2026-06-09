from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from enum import StrEnum
import inspect
import logging
from time import perf_counter
from typing import Any, Protocol, TypeVar


logger = logging.getLogger(__name__)
T = TypeVar("T")


class StatementTelemetryStage(StrEnum):
    CHUNKS_PLANNED = "chunks_planned"
    LLM_CHUNK_REQUEST = "llm_chunk_request"
    LLM_CHUNK_NORMALIZATION = "llm_chunk_normalization"
    EXTRACTION_CACHE_WRITE = "extraction_cache_write"
    CACHE_SUMMARY = "cache_summary"
    EXTRACTION_PIPELINE = "extraction_pipeline"
    PROGRESS = "progress"


class StatementTelemetryStatus(StrEnum):
    STARTED = "started"
    COMPLETED = "completed"
    FAILED = "failed"
    UPDATED = "updated"


@dataclass(frozen=True, slots=True)
class StatementPipelineTelemetryRecord:
    stage: StatementTelemetryStage
    status: StatementTelemetryStatus
    level: str = "info"
    duration_ms: int | None = None
    error_type: str | None = None
    error_message: str | None = None
    payload_json: dict[str, Any] | None = None


class StatementPipelineObserver(Protocol):
    async def record(
        self,
        record: StatementPipelineTelemetryRecord,
    ) -> None: ...


def statement_telemetry_record(
    *,
    stage: StatementTelemetryStage,
    status: StatementTelemetryStatus,
    level: str = "info",
    duration_ms: int | None = None,
    error: BaseException | None = None,
    payload_json: dict[str, Any] | None = None,
) -> StatementPipelineTelemetryRecord:
    return StatementPipelineTelemetryRecord(
        stage=stage,
        status=status,
        level=level,
        duration_ms=duration_ms,
        error_type=type(error).__name__ if error is not None else None,
        error_message=str(error) if error is not None else None,
        payload_json=payload_json,
    )


async def notify_statement_observer(
    observer: StatementPipelineObserver | None,
    record: StatementPipelineTelemetryRecord,
) -> None:
    if observer is None:
        return
    try:
        await observer.record(record)
    except Exception:  # noqa: BLE001
        logger.warning(
            "Statement extraction observability callback failed.", exc_info=True
        )


async def notify_statement_event(
    observer: StatementPipelineObserver | None,
    *,
    stage: StatementTelemetryStage,
    status: StatementTelemetryStatus,
    level: str = "info",
    duration_ms: int | None = None,
    error: BaseException | None = None,
    payload_json: dict[str, Any] | None = None,
) -> None:
    await notify_statement_observer(
        observer,
        statement_telemetry_record(
            stage=stage,
            status=status,
            level=level,
            duration_ms=duration_ms,
            error=error,
            payload_json=payload_json,
        ),
    )


async def observe_statement_stage(
    observer: StatementPipelineObserver | None,
    *,
    stage: StatementTelemetryStage,
    payload_json: dict[str, Any] | None,
    operation: Callable[[], T | Awaitable[T]],
    emit_started: bool = True,
    emit_completed: bool = True,
    failed_level: str = "error",
    completed_payload_json: Callable[[T], dict[str, Any] | None] | None = None,
) -> T:
    if emit_started:
        await notify_statement_event(
            observer,
            stage=stage,
            status=StatementTelemetryStatus.STARTED,
            payload_json=payload_json,
        )

    start = perf_counter()
    try:
        maybe_result = operation()
        if inspect.isawaitable(maybe_result):
            result = await maybe_result
        else:
            result = maybe_result
    except Exception as exc:
        await notify_statement_event(
            observer,
            stage=stage,
            status=StatementTelemetryStatus.FAILED,
            level=failed_level,
            duration_ms=duration_ms(start),
            error=exc,
            payload_json=payload_json,
        )
        raise

    if emit_completed:
        await notify_statement_event(
            observer,
            stage=stage,
            status=StatementTelemetryStatus.COMPLETED,
            duration_ms=duration_ms(start),
            payload_json=(
                completed_payload_json(result)
                if completed_payload_json is not None
                else payload_json
            ),
        )
    return result


def duration_ms(start: float) -> int:
    return max(0, round((perf_counter() - start) * 1000))


__all__ = [
    "StatementPipelineObserver",
    "StatementPipelineTelemetryRecord",
    "StatementTelemetryStage",
    "StatementTelemetryStatus",
    "duration_ms",
    "notify_statement_event",
    "notify_statement_observer",
    "observe_statement_stage",
    "statement_telemetry_record",
]
