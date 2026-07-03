from __future__ import annotations

from collections.abc import Awaitable, Callable
import inspect

from .observability import (
    StatementPipelineObserver,
    StatementTelemetryStage,
    StatementTelemetryStatus,
    notify_statement_event,
)

ProgressCallback = Callable[[int, int], Awaitable[None] | None]


async def report_required_progress(
    *,
    progress_callback: ProgressCallback,
    observer: StatementPipelineObserver | None,
    completed: int,
    total: int,
) -> None:
    """Run required progress callbacks and surface callback failures as telemetry."""

    try:
        maybe_awaitable = progress_callback(completed, total)
        if inspect.isawaitable(maybe_awaitable):
            await maybe_awaitable
    except Exception as exc:
        await notify_statement_event(
            observer,
            stage=StatementTelemetryStage.PROGRESS,
            status=StatementTelemetryStatus.FAILED,
            level="error",
            error=exc,
            payload_json={"completed": completed, "total": total},
        )
        raise


__all__ = [
    "ProgressCallback",
    "report_required_progress",
]
