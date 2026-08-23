"""Request ID propagation for API responses, logs, and error payloads."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
import re
from uuid import uuid4

from fastapi import Request, Response


REQUEST_ID_HEADER = "X-Request-ID"
_OPAQUE_REQUEST_ID = re.compile(r"^req[-_][A-Za-z0-9][A-Za-z0-9_.:-]{0,123}$")


def _new_request_id() -> str:
    return f"req_{uuid4().hex}"


def is_safe_request_id(value: object) -> bool:
    """Return whether a value is an opaque, bounded correlation token."""

    return (
        isinstance(value, str)
        and _OPAQUE_REQUEST_ID.fullmatch(value.strip()) is not None
    )


def get_request_id(request: Request) -> str:
    """Return the current request ID, creating one for early boundary code."""

    request_id = getattr(request.state, "request_id", None)
    if isinstance(request_id, str) and is_safe_request_id(request_id):
        request.state.request_id = request_id.strip()
        return request.state.request_id
    request_id = _new_request_id()
    request.state.request_id = request_id
    return request_id


def require_request_id(request: Request) -> str:
    """Return the middleware-established request ID or fail fast."""

    request_id = getattr(request.state, "request_id", None)
    if isinstance(request_id, str) and is_safe_request_id(request_id):
        request.state.request_id = request_id.strip()
        return request.state.request_id
    raise RuntimeError("Request ID middleware did not set request.state.request_id.")


async def request_id_middleware(
    request: Request,
    call_next: Callable[[Request], Awaitable[Response]],
) -> Response:
    """Store a request ID on state and echo it in the response header."""

    incoming_request_id = request.headers.get(REQUEST_ID_HEADER)
    request.state.request_id = (
        incoming_request_id.strip()
        if isinstance(incoming_request_id, str)
        and is_safe_request_id(incoming_request_id)
        else _new_request_id()
    )
    response = await call_next(request)
    response.headers[REQUEST_ID_HEADER] = request.state.request_id
    return response
