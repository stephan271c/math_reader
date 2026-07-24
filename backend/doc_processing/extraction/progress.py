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


def is_progress_milestone(
    *,
    last_reported: int,
    completed: int,
    total: int,
) -> bool:
    """Return whether progress crossed a bounded deterministic milestone.

    Jobs with at most ten chunks report every completion. Larger jobs report
    when they cross a ten-percent bucket, plus final completion. The pipeline
    separately reports the initial zero state.
    """

    if completed <= last_reported:
        return False
    if completed == total:
        return True
    if total <= 10:
        return True
    return (completed * 10) // total > (last_reported * 10) // total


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
    "is_progress_milestone",
    "report_required_progress",
]
