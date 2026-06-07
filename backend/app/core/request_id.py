from __future__ import annotations

from collections.abc import Awaitable, Callable
from uuid import uuid4

from fastapi import Request, Response

from app.observability.context import reset_correlation_context, set_correlation_context


REQUEST_ID_HEADER = "X-Request-ID"


def get_request_id(request: Request) -> str:
    request_id = getattr(request.state, "request_id", None)
    if isinstance(request_id, str) and request_id:
        return request_id
    request_id = f"req_{uuid4().hex}"
    request.state.request_id = request_id
    return request_id


async def request_id_middleware(
    request: Request,
    call_next: Callable[[Request], Awaitable[Response]],
) -> Response:
    incoming_request_id = request.headers.get(REQUEST_ID_HEADER)
    request.state.request_id = incoming_request_id or f"req_{uuid4().hex}"
    token = set_correlation_context(request_id=request.state.request_id)
    try:
        response = await call_next(request)
        response.headers[REQUEST_ID_HEADER] = request.state.request_id
        return response
    finally:
        reset_correlation_context(token)
