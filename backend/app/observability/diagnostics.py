"""Best-effort structured diagnostic logs."""

from __future__ import annotations

import json
import logging
from uuid import UUID

from fastapi import Request

from app.observability.contracts import DiagnosticEvent, JsonScalar

logger = logging.getLogger(__name__)
_LOG_LEVELS = {
    "debug": logging.DEBUG,
    "info": logging.INFO,
    "warning": logging.WARNING,
    "error": logging.ERROR,
}


class DiagnosticRecorder:
    """Project one diagnostic intent into one safe structured log."""

    async def record(
        self,
        event: DiagnosticEvent,
        *,
        exception: BaseException | None = None,
    ) -> None:
        """Emit telemetry at the one non-throwing observability boundary."""

        try:
            _log_event(
                event,
                correlation=_json_correlation(event),
                exception=exception,
            )
        except BaseException:  # noqa: BLE001
            _log_telemetry_failure(event.event_name)


def require_diagnostic_recorder(request: Request) -> DiagnosticRecorder:
    recorder = getattr(request.app.state, "diagnostic_recorder", None)
    if not isinstance(recorder, DiagnosticRecorder):
        raise RuntimeError("FastAPI app state is missing diagnostic_recorder.")
    return recorder


def _log_event(
    event: DiagnosticEvent,
    *,
    correlation: dict[str, JsonScalar],
    exception: BaseException | None,
) -> None:
    diagnostic: dict[str, JsonScalar | dict[str, JsonScalar]] = {
        "event": event.event_name,
        "correlation": correlation,
    }
    for key, value in (
        ("outcome", event.status),
        ("duration_ms", event.duration_ms),
        ("error_type", event.error_type),
        ("failure_stage", event.failure_stage),
        ("failure_code", event.failure_code),
    ):
        if value is not None:
            diagnostic[key] = value
    logger.log(
        _LOG_LEVELS[event.level],
        "diagnostic=%s",
        json.dumps(diagnostic, sort_keys=True, separators=(",", ":")),
        exc_info=(
            None
            if exception is None
            else (type(exception), exception, exception.__traceback__)
        ),
    )


def _json_correlation(event: DiagnosticEvent) -> dict[str, JsonScalar]:
    return {
        key: str(value) if isinstance(value, UUID) else value
        for key, value in event.correlation.to_mapping().items()
    }


def _log_telemetry_failure(event_name: str) -> None:
    try:
        logger.warning(
            "Failed to emit diagnostic log for %s.",
            event_name,
        )
    except BaseException:  # noqa: BLE001
        pass
