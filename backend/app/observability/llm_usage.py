"""Best-effort structured logs and aggregate metrics for normalized LLM usage."""

from __future__ import annotations

import json
import logging
from uuid import UUID

from app.observability.contracts import JsonScalar, LlmUsageRecord
from app.observability.metrics import DEFAULT_METRIC_SINK, MetricSample, MetricSink

logger = logging.getLogger(__name__)


class NormalizedLlmUsageRecorder:
    """Project normalized usage into safe logs and low-cardinality metrics."""

    def __init__(self, metrics: MetricSink = DEFAULT_METRIC_SINK) -> None:
        self.metrics = metrics

    async def record(self, record: LlmUsageRecord) -> None:
        try:
            _log_usage(record)
        except Exception:  # noqa: BLE001
            logger.warning("Failed to emit normalized LLM usage log.")
        try:
            _emit_usage_metrics(self.metrics, record)
        except Exception:  # noqa: BLE001
            logger.warning("Failed to emit normalized LLM usage metrics.")


def _log_usage(record: LlmUsageRecord) -> None:
    correlation: dict[str, JsonScalar] = {
        key: str(value) if isinstance(value, UUID) else value
        for key, value in record.correlation.to_mapping().items()
    }
    payload: dict[str, object] = {
        "event": "llm.usage",
        "operation": record.operation,
        "outcome": "success" if record.success else "failure",
        "correlation": correlation,
    }
    if record.metrics.duration_ms is not None:
        payload["duration_ms"] = record.metrics.duration_ms
    if record.error_type is not None:
        payload["error_code"] = record.error_type
    logger.info(
        "diagnostic=%s",
        json.dumps(payload, sort_keys=True, separators=(",", ":")),
    )


def _emit_usage_metrics(metrics: MetricSink, record: LlmUsageRecord) -> None:
    labels = {
        "operation": record.operation,
        "outcome": "success" if record.success else "failure",
    }
    metrics.emit(
        MetricSample(
            name="math_reader_llm_calls_total",
            kind="counter",
            value=1,
            labels=labels,
        )
    )
    for field_name, metric_name in (
        ("input_tokens", "math_reader_llm_input_tokens_total"),
        ("cached_input_tokens", "math_reader_llm_cached_input_tokens_total"),
        ("output_tokens", "math_reader_llm_output_tokens_total"),
        ("reasoning_tokens", "math_reader_llm_reasoning_tokens_total"),
        ("cost", "math_reader_llm_cost_total"),
    ):
        value = getattr(record.metrics, field_name)
        if value is not None:
            metrics.emit(
                MetricSample(
                    name=metric_name,
                    kind="counter",
                    value=value,
                    labels=labels,
                )
            )
    if record.metrics.duration_ms is not None:
        metrics.emit(
            MetricSample(
                name="math_reader_llm_duration_ms",
                kind="histogram",
                value=record.metrics.duration_ms,
                labels=labels,
            )
        )
