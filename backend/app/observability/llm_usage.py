"""Best-effort structured logs containing complete normalized LLM usage."""

from __future__ import annotations

import json
import logging
from uuid import UUID

from app.observability.contracts import JsonScalar, LlmUsageRecord

logger = logging.getLogger(__name__)


class NormalizedLlmUsageRecorder:
    """Project normalized usage into one safe structured log per call."""

    async def record(self, record: LlmUsageRecord) -> None:
        try:
            _log_usage(record)
        except Exception:  # noqa: BLE001
            logger.warning("Failed to emit normalized LLM usage telemetry.")


def _log_usage(record: LlmUsageRecord) -> None:
    correlation: dict[str, JsonScalar] = {
        key: str(value) if isinstance(value, UUID) else value
        for key, value in record.correlation.to_mapping().items()
    }
    payload: dict[str, object] = {
        "event": "llm.usage",
        "operation": record.operation,
        "outcome": record.outcome,
        "correlation": correlation,
    }
    for field_name in (
        "input_tokens",
        "cached_input_tokens",
        "output_tokens",
        "reasoning_tokens",
        "total_tokens",
        "duration_ms",
    ):
        value = getattr(record.metrics, field_name)
        if value is not None:
            payload[field_name] = value
    if record.metrics.cost is not None:
        # Preserve the normalized decimal exactly, without a float round-trip.
        payload["cost"] = str(record.metrics.cost)
    if record.error_type is not None:
        payload["error_type"] = record.error_type
    logger.info(
        "diagnostic=%s",
        json.dumps(payload, sort_keys=True, separators=(",", ":")),
    )
