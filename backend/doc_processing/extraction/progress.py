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
    """Return whether a newly completed part should be reported.

    Every completion is user-visible progress. Provider calls can take several
    minutes, so coalescing large jobs into ten-percent buckets leaves the UI at
    a stale count even after a part has been cached successfully. ``last_reported``
    still suppresses duplicate or out-of-order callback attempts.
    """

    return completed <= total and completed > last_reported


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
