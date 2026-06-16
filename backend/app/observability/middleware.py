from __future__ import annotations

from collections.abc import Awaitable, Callable
from http import HTTPStatus
import logging
from time import perf_counter

from fastapi import Request, Response

from app.core.config import Settings
from app.core.request_id import get_request_id
from app.observability.contracts import CorrelationSnapshot
from app.observability.service import ObservabilityService


PROCESS_TIME_HEADER = "X-Process-Time-Ms"

logger = logging.getLogger(__name__)


async def request_timing_middleware(
    request: Request,
    call_next: Callable[[Request], Awaitable[Response]],
) -> Response:
    settings: Settings = request.app.state.settings
    if not settings.request_timing_enabled:
        return await call_next(request)

    started_at = perf_counter()
    status_code = 500
    error_type: str | None = None
    error_message: str | None = None
    try:
        response = await call_next(request)
        status_code = response.status_code
        return response
    except Exception as exc:
        error_type = exc.__class__.__name__
        error_message = str(exc)
        raise
    finally:
        duration_ms = int(round((perf_counter() - started_at) * 1000))
        request.state.process_time_ms = duration_ms
        response = locals().get("response")
        if isinstance(response, Response):
            response.headers[PROCESS_TIME_HEADER] = str(duration_ms)

        route_path = _route_path(request)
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
        logger.log(
            log_level,
            "HTTP request completed method=%s path=%s status_code=%s duration_ms=%s",
            request.method,
            route_path or request.url.path,
            status_code,
            duration_ms,
            extra={"request_id": get_request_id(request)},
        )

        if failed or slow:
            service = _observability_service(request)
            await service.record_request_timing(
                method=request.method,
                path=request.url.path,
                route_path=route_path,
                status_code=status_code,
                duration_ms=duration_ms,
                failed=failed,
                slow=slow,
                correlation=CorrelationSnapshot(request_id=get_request_id(request)),
                client_host=request.client.host if request.client else None,
                error_type=error_type,
                error_message=error_message,
            )


def _route_path(request: Request) -> str | None:
    route = request.scope.get("route")
    path = getattr(route, "path", None)
    if isinstance(path, str):
        return path
    return None


def _observability_service(request: Request) -> ObservabilityService:
    service = getattr(request.app.state, "observability_service", None)
    if not isinstance(service, ObservabilityService):
        raise RuntimeError("FastAPI app state is missing observability_service.")
    return service
