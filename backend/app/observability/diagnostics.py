"""Best-effort structured logs and low-cardinality diagnostic metrics."""

from __future__ import annotations

import json
import logging
from uuid import UUID

from fastapi import Request

from app.observability.contracts import DiagnosticEvent, JsonScalar
from app.observability.metrics import DEFAULT_METRIC_SINK, MetricSample, MetricSink

logger = logging.getLogger(__name__)
_LOG_LEVELS = {
    "debug": logging.DEBUG,
    "info": logging.INFO,
    "warning": logging.WARNING,
    "error": logging.ERROR,
}


class DiagnosticRecorder:
    """Project one diagnostic intent into a safe log and aggregate metrics."""

    def __init__(self, metrics: MetricSink = DEFAULT_METRIC_SINK) -> None:
        self.metrics = metrics

    async def record(
        self,
        event: DiagnosticEvent,
        *,
        exception: BaseException | None = None,
    ) -> None:
        """Emit telemetry without exposing exception text or changing outcomes."""

        del exception
        try:
            _log_event(event, correlation=_json_correlation(event))
        except Exception:  # noqa: BLE001
            _log_telemetry_failure("structured log", event.event_name)
        try:
            _emit_metrics(self.metrics, event)
        except Exception:  # noqa: BLE001
            _log_telemetry_failure("metrics", event.event_name)

    async def record_pipeline_progress(
        self,
        *,
        phase: str,
        completed: int,
        total: int,
    ) -> None:
        """Observe one aggregate-safe completed/total progress milestone."""

        try:
            if (
                isinstance(completed, bool)
                or isinstance(total, bool)
                or not isinstance(completed, int)
                or not isinstance(total, int)
                or not 0 <= completed <= total
            ):
                raise ValueError(
                    "pipeline progress must satisfy 0 <= completed <= total"
                )
            for measure, value in (("completed", completed), ("total", total)):
                self.metrics.emit(
                    MetricSample(
                        name="math_reader_pipeline_progress_units",
                        kind="histogram",
                        value=value,
                        labels={"phase": phase, "measure": measure},
                    )
                )
        except Exception:  # noqa: BLE001
            _log_telemetry_failure("progress metrics", "document_pipeline")


def require_diagnostic_recorder(request: Request) -> DiagnosticRecorder:
    recorder = getattr(request.app.state, "diagnostic_recorder", None)
    if not isinstance(recorder, DiagnosticRecorder):
        raise RuntimeError("FastAPI app state is missing diagnostic_recorder.")
    return recorder


def _log_event(
    event: DiagnosticEvent,
    *,
    correlation: dict[str, JsonScalar],
) -> None:
    diagnostic: dict[str, JsonScalar | dict[str, JsonScalar]] = {
        "event": event.event_name,
        "correlation": correlation,
    }
    for key, value in (
        ("outcome", event.status),
        ("duration_ms", event.duration_ms),
        ("error_code", event.error_type),
    ):
        if value is not None:
            diagnostic[key] = value
    logger.log(
        _LOG_LEVELS[event.level],
        "diagnostic=%s",
        json.dumps(diagnostic, sort_keys=True, separators=(",", ":")),
    )


def _json_correlation(event: DiagnosticEvent) -> dict[str, JsonScalar]:
    return {
        key: str(value) if isinstance(value, UUID) else value
        for key, value in event.correlation.to_mapping().items()
    }


def _emit_metrics(metrics: MetricSink, event: DiagnosticEvent) -> None:
    labels = {
        "operation": event.event_name,
        "outcome": event.status or "observed",
    }
    metrics.emit(
        MetricSample(
            name="math_reader_operations_total",
            kind="counter",
            value=1,
            labels=labels,
        )
    )
    if event.duration_ms is not None:
        metrics.emit(
            MetricSample(
                name="math_reader_operation_duration_ms",
                kind="histogram",
                value=event.duration_ms,
                labels=labels,
            )
        )


def _log_telemetry_failure(sink: str, event_name: str) -> None:
    logger.warning(
        "Failed to emit diagnostic %s for %s.",
        sink,
        event_name,
    )
