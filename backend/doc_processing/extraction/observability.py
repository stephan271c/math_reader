from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
import logging
from time import perf_counter
from typing import Any, Protocol


logger = logging.getLogger(__name__)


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


def duration_ms(start: float) -> int:
    return max(0, round((perf_counter() - start) * 1000))


__all__ = [
    "StatementPipelineObserver",
    "StatementPipelineTelemetryRecord",
    "StatementTelemetryStage",
    "StatementTelemetryStatus",
    "duration_ms",
    "notify_statement_observer",
]
