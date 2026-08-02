"""HTTP request timing middleware for logs and slow/failed event rows.

Every timed request is logged with request correlation. Only slow or failed
requests are optionally persisted as diagnostic events for manual inspection.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from http import HTTPStatus
import logging
from time import perf_counter

from fastapi import Request, Response

from app.core.config import PipelineDiagnosticDetail, Settings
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
    diagnostic_detail = settings.pipeline_diagnostic_detail
    if diagnostic_detail is PipelineDiagnosticDetail.OFF:
        return await call_next(request)

    started_at = perf_counter()
    status_code = 500
    error_type: str | None = None
    caught_exception: BaseException | None = None
    try:
        response = await call_next(request)
        status_code = response.status_code
        return response
    except Exception as exc:
        error_type = exc.__class__.__name__
        caught_exception = exc
        raise
    finally:
        duration_ms = int(round((perf_counter() - started_at) * 1000))
        response = locals().get("response")
        if diagnostic_detail is PipelineDiagnosticDetail.VERBOSE:
            # The exception handler reads this state after a re-raised route
            # failure and adds the header to its synthesized response.
            request.state.process_time_ms = duration_ms
            if isinstance(response, Response):
                response.headers[PROCESS_TIME_HEADER] = str(duration_ms)

        route_path = _route_path(request)
        route_label = route_path or "<unmatched>"
        failed = status_code >= int(HTTPStatus.INTERNAL_SERVER_ERROR) or (
            error_type is not None
        )
        slow = duration_ms >= settings.slow_request_threshold_ms
        if failed:
            log_level = logging.ERROR
        elif slow:
            log_level = logging.WARNING
        else:
            log_level = logging.INFO
        if diagnostic_detail is PipelineDiagnosticDetail.VERBOSE and not (
            failed or slow
        ):
            logger.log(
                log_level,
                "HTTP request completed method=%s path=%s status_code=%s duration_ms=%s",
                request.method,
                route_label,
                status_code,
                duration_ms,
                extra={"request_id": get_request_id(request)},
            )

        if failed or slow:
            recorder = require_diagnostic_recorder(request)
            await recorder.record(
                DiagnosticEvent(
                    event_name="http.request",
                    message=(
                        f"{request.method} {route_label} completed with {status_code}"
                    ),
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
                ),
                exception=caught_exception,
            )


def _route_path(request: Request) -> str | None:
    route = request.scope.get("route")
    path = getattr(route, "path", None)
    if isinstance(path, str):
        return path
    return None
