from __future__ import annotations

from collections.abc import Awaitable
import inspect
import logging
from time import perf_counter
from typing import Any, Protocol


logger = logging.getLogger(__name__)


class StatementPipelineObserver(Protocol):
    def record(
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
    ) -> Awaitable[None] | None: ...


async def notify_statement_observer(
    observer: StatementPipelineObserver | None,
    *,
    stage: str,
    status: str,
    message: str,
    level: str = "info",
    duration_ms: int | None = None,
    error_type: str | None = None,
    error_message: str | None = None,
    payload_json: dict[str, Any] | None = None,
) -> None:
    if observer is None:
        return
    try:
        maybe_awaitable = observer.record(
            stage=stage,
            status=status,
            message=message,
            level=level,
            duration_ms=duration_ms,
            error_type=error_type,
            error_message=error_message,
            payload_json=payload_json,
        )
        if inspect.isawaitable(maybe_awaitable):
            await maybe_awaitable
    except Exception:  # noqa: BLE001
        logger.warning(
            "Statement extraction observability callback failed.", exc_info=True
        )


def duration_ms(start: float) -> int:
    return max(0, round((perf_counter() - start) * 1000))


__all__ = [
    "StatementPipelineObserver",
    "duration_ms",
    "notify_statement_observer",
]
