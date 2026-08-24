"""Framework-neutral statement diagnostic callbacks.

doc_processing emits observer callbacks only. App code adapts these callbacks
to application logging and optional persistence.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from enum import StrEnum
import inspect
from time import perf_counter
from typing import Protocol, TypeVar, cast, overload

from app.observability.timing import duration_ms as calculate_duration_ms


T = TypeVar("T")


class StatementTelemetryStage(StrEnum):
    CHUNKS_PLANNED = "chunks_planned"
    OUTPUT_ATTEMPT = "output_attempt"
    CHUNK_COMPLETED = "chunk_completed"
    CHECKPOINT_SUMMARY = "checkpoint_summary"
    EXTRACTION_PIPELINE = "extraction_pipeline"
    STRUCTURAL_RECONCILIATION = "structural_reconciliation"
    GEOMETRY_ENRICHMENT = "geometry_enrichment"
    BASE_REFERENCE_GRAPH = "base_reference_graph"
    TEX_REFERENCE_PROJECTION = "tex_reference_projection"
    STATEMENT_PUBLICATION = "statement_publication"
    PROGRESS = "progress"


class StatementTelemetryStatus(StrEnum):
    STARTED = "started"
    COMPLETED = "completed"
    FAILED = "failed"
    UPDATED = "updated"


@dataclass(frozen=True, slots=True)
class StatementPipelineTelemetryRecord:
    """Framework-neutral event emitted by extraction without DB dependencies."""

    stage: StatementTelemetryStage
    status: StatementTelemetryStatus
    level: str = "info"
    duration_ms: int | None = None
    error_type: str | None = None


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
) -> StatementPipelineTelemetryRecord:
    return StatementPipelineTelemetryRecord(
        stage=stage,
        status=status,
        level=level,
        duration_ms=duration_ms,
        error_type=type(error).__name__ if error is not None else None,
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
        return


async def notify_statement_event(
    observer: StatementPipelineObserver | None,
    *,
    stage: StatementTelemetryStage,
    status: StatementTelemetryStatus,
    level: str = "info",
    duration_ms: int | None = None,
    error: BaseException | None = None,
) -> None:
    if observer is None:
        return
    await notify_statement_observer(
        observer,
        statement_telemetry_record(
            stage=stage,
            status=status,
            level=level,
            duration_ms=duration_ms,
            error=error,
        ),
    )


@overload
async def observe_statement_stage(
    observer: StatementPipelineObserver | None,
    *,
    stage: StatementTelemetryStage,
    operation: Callable[[], Awaitable[T]],
    emit_started: bool = True,
    emit_completed: bool = True,
    failed_level: str = "error",
) -> T: ...


@overload
async def observe_statement_stage(
    observer: StatementPipelineObserver | None,
    *,
    stage: StatementTelemetryStage,
    operation: Callable[[], T],
    emit_started: bool = True,
    emit_completed: bool = True,
    failed_level: str = "error",
) -> T: ...


async def observe_statement_stage(
    observer: StatementPipelineObserver | None,
    *,
    stage: StatementTelemetryStage,
    operation: Callable[[], T | Awaitable[T]],
    emit_started: bool = True,
    emit_completed: bool = True,
    failed_level: str = "error",
) -> T:
    """Emit started/completed/failed records around a sync or async operation."""

    if observer is None:
        maybe_result = operation()
        if inspect.isawaitable(maybe_result):
            return await cast(Awaitable[T], maybe_result)
        return cast(T, maybe_result)

    if emit_started:
        await notify_statement_event(
            observer,
            stage=stage,
            status=StatementTelemetryStatus.STARTED,
        )

    start = perf_counter()
    try:
        maybe_result = operation()
        result: T
        if inspect.isawaitable(maybe_result):
            result = await cast(Awaitable[T], maybe_result)
        else:
            result = cast(T, maybe_result)
    except Exception as exc:
        elapsed_ms = duration_ms(start)
        await notify_statement_event(
            observer,
            stage=stage,
            status=StatementTelemetryStatus.FAILED,
            level=failed_level,
            duration_ms=elapsed_ms,
            error=exc,
        )
        raise

    if emit_completed:
        await notify_statement_event(
            observer,
            stage=stage,
            status=StatementTelemetryStatus.COMPLETED,
            duration_ms=duration_ms(start),
        )
    return result


def duration_ms(start: float) -> int:
    return calculate_duration_ms(start, perf_counter())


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
