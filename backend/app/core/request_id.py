from __future__ import annotations

from collections.abc import Awaitable, Callable
from uuid import uuid4

from fastapi import Request, Response


REQUEST_ID_HEADER = "X-Request-ID"


def get_request_id(request: Request) -> str:
    request_id = getattr(request.state, "request_id", None)
    if isinstance(request_id, str) and request_id.strip():
        request.state.request_id = request_id.strip()
        return request.state.request_id
    request_id = f"req_{uuid4().hex}"
    request.state.request_id = request_id
    return request_id


def require_request_id(request: Request) -> str:
    request_id = getattr(request.state, "request_id", None)
    if isinstance(request_id, str) and request_id.strip():
        request.state.request_id = request_id.strip()
        return request.state.request_id
    raise RuntimeError("Request ID middleware did not set request.state.request_id.")


async def request_id_middleware(
    request: Request,
    call_next: Callable[[Request], Awaitable[Response]],
) -> Response:
    incoming_request_id = request.headers.get(REQUEST_ID_HEADER)
    request.state.request_id = (
        incoming_request_id.strip()
        if incoming_request_id is not None and incoming_request_id.strip()
        else f"req_{uuid4().hex}"
    )
    response = await call_next(request)
    response.headers[REQUEST_ID_HEADER] = request.state.request_id
    return response
