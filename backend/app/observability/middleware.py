"""HTTP request timing middleware for logs and slow/failed diagnostics.

Every timed request is logged with request correlation. Only slow or failed
requests emit safe structured diagnostic logs and aggregate metrics.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from http import HTTPStatus
import logging
from time import perf_counter

from fastapi import Request, Response

from app.core.config import Settings
from app.core.request_id import get_request_id
from app.observability.contracts import CorrelationSnapshot, DiagnosticEvent
from app.observability.diagnostics import require_diagnostic_recorder


PROCESS_TIME_HEADER = "X-Process-Time-Ms"

logger = logging.getLogger(__name__)


async def request_timing_middleware(
    request: Request,
    call_next: Callable[[Request], Awaitable[Response]],
) -> Response:
    settings: Settings = request.app.state.settings
    started_at = perf_counter()
    status_code = 500
    error_type: str | None = None
    try:
        response = await call_next(request)
        status_code = response.status_code
        return response
    except Exception as exc:
        error_type = exc.__class__.__name__
        raise
    finally:
        duration_ms = int(round((perf_counter() - started_at) * 1000))
        response = locals().get("response")
        # The exception handler reads this state after a re-raised route failure
        # and adds the header to its synthesized response.
        request.state.process_time_ms = duration_ms
        if isinstance(response, Response):
            response.headers[PROCESS_TIME_HEADER] = str(duration_ms)

        route_path = _route_path(request)
        route_label = route_path or "<unmatched>"
        failed = status_code >= int(HTTPStatus.INTERNAL_SERVER_ERROR) or (
            error_type is not None
        )
        slow = duration_ms >= settings.slow_request_threshold_ms
        if not (failed or slow):
            logger.debug(
                "HTTP request completed method=%s path=%s status_code=%s duration_ms=%s",
                request.method,
                route_label,
                status_code,
                duration_ms,
                extra={"request_id": get_request_id(request)},
            )
        else:
            await _record_request_diagnostic_best_effort(
                request=request,
                route_label=route_label,
                status_code=status_code,
                duration_ms=duration_ms,
                error_type=error_type,
                failed=failed,
                slow=slow,
            )


async def _record_request_diagnostic_best_effort(
    *,
    request: Request,
    route_label: str,
    status_code: int,
    duration_ms: int,
    error_type: str | None,
    failed: bool,
    slow: bool,
) -> None:
    try:
        recorder = require_diagnostic_recorder(request)
        event = DiagnosticEvent(
            event_name="http.request",
            message=f"{request.method} {route_label} completed with {status_code}",
            level="error" if failed else "warning",
            status=str(status_code),
            duration_ms=duration_ms,
            error_type=error_type,
            correlation=CorrelationSnapshot(request_id=get_request_id(request)),
            fields={
                "method": request.method,
                "route_path": route_label,
                "status_code": status_code,
                "failed": failed,
                "slow": slow,
            },
        )
        await recorder.record(event)
    except Exception:  # noqa: BLE001
        logger.warning("Failed to emit HTTP request telemetry.")


def _route_path(request: Request) -> str | None:
    route = request.scope.get("route")
    path = getattr(route, "path", None)
    if isinstance(path, str):
        return path
    return None
