from __future__ import annotations

from collections.abc import Awaitable
from dataclasses import dataclass
import inspect
import logging
from time import perf_counter
from typing import Any, Protocol


logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class StatementPipelineTelemetryRecord:
    stage: str
    status: str
    level: str = "info"
    duration_ms: int | None = None
    error_type: str | None = None
    error_message: str | None = None
    payload_json: dict[str, Any] | None = None


class StatementPipelineObserver(Protocol):
    def record(
        self,
        record: StatementPipelineTelemetryRecord,
    ) -> Awaitable[None] | None: ...


async def notify_statement_observer(
    observer: StatementPipelineObserver | None,
    record: StatementPipelineTelemetryRecord,
) -> None:
    if observer is None:
        return
    try:
        maybe_awaitable = observer.record(record)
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
    "StatementPipelineTelemetryRecord",
    "duration_ms",
    "notify_statement_observer",
]
