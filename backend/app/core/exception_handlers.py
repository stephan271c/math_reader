"""Translate framework and application exceptions into one API error envelope."""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping
from http import HTTPStatus
from typing import Any, cast

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.encoders import jsonable_encoder
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.types import ExceptionHandler

from app.core.exceptions import AppError
from app.core.request_id import REQUEST_ID_HEADER, get_request_id
from app.observability.middleware import PROCESS_TIME_HEADER


logger = logging.getLogger(__name__)


def _error_response(
    *,
    status_code: int,
    code: str,
    message: str,
    details: dict[str, Any],
    request_id: str,
    headers: Mapping[str, str] | None = None,
) -> JSONResponse:
    """Build the JSON error envelope and always echo the request ID header."""

    response_headers = dict(headers or {})
    response_headers[REQUEST_ID_HEADER] = request_id
    return JSONResponse(
        status_code=status_code,
        content=jsonable_encoder(
            {
                "error": {
                    "code": code,
                    "message": message,
                    "details": details,
                    "request_id": request_id,
                }
            }
        ),
        headers=response_headers,
    )


async def app_error_handler(request: Request, exc: AppError) -> JSONResponse:
    """Expose AppError metadata exactly as the public error contract."""

    request_id = get_request_id(request)
    return _error_response(
        status_code=exc.status_code,
        code=exc.code,
        message=exc.message,
        details=exc.details,
        request_id=request_id,
    )


async def request_validation_error_handler(
    request: Request,
    exc: RequestValidationError,
) -> JSONResponse:
    """Normalize FastAPI validation errors into the public issues shape."""

    request_id = get_request_id(request)
    issues = [
        {
            "path": list(error.get("loc", ())),
            "message": str(error.get("msg", "")),
            "type": str(error.get("type", "")),
        }
        for error in exc.errors()
    ]
    return _error_response(
        status_code=int(HTTPStatus.UNPROCESSABLE_ENTITY),
        code="request_validation_failed",
        message="Request validation failed.",
        details={"issues": issues},
        request_id=request_id,
    )


def _http_error_code(status_code: int) -> str:
    """Derive a deterministic machine code for Starlette HTTP exceptions."""

    try:
        phrase = HTTPStatus(status_code).phrase
    except ValueError:
        return f"http_{status_code}"
    slug = re.sub(r"[^a-z0-9]+", "_", phrase.lower()).strip("_")
    return f"http_{slug or status_code}"


async def http_exception_handler(
    request: Request,
    exc: StarletteHTTPException,
) -> JSONResponse:
    """Convert framework HTTP exceptions to the application error envelope."""

    request_id = get_request_id(request)
    try:
        message = str(exc.detail or HTTPStatus(exc.status_code).phrase)
    except ValueError:
        message = str(exc.detail or "HTTP error.")
    return _error_response(
        status_code=exc.status_code,
        code=_http_error_code(exc.status_code),
        message=message,
        details={},
        request_id=request_id,
        headers=exc.headers,
    )


async def unexpected_exception_handler(
    request: Request,
    exc: Exception,
) -> JSONResponse:
    """Hide internal exception details while preserving request correlation."""

    request_id = get_request_id(request)
    try:
        logger.error(
            "Unhandled request exception. request_id=%s failure_stage=%s "
            "failure_code=%s error_type=%s",
            request_id,
            "http_request",
            "unexpected_exception",
            type(exc).__name__,
            extra={
                "request_id": request_id,
                "failure_stage": "http_request",
                "failure_code": "unexpected_exception",
                "error_type": type(exc).__name__,
            },
            exc_info=(type(exc), exc, exc.__traceback__),
        )
    except BaseException:  # noqa: BLE001
        pass
    response = _error_response(
        status_code=int(HTTPStatus.INTERNAL_SERVER_ERROR),
        code="internal_server_error",
        message="Internal server error.",
        details={},
        request_id=request_id,
    )
    process_time_ms = getattr(request.state, "process_time_ms", None)
    if isinstance(process_time_ms, int):
        # Timing middleware records this on exception paths before this handler
        # can synthesize the final 500 response.
        response.headers[PROCESS_TIME_HEADER] = str(process_time_ms)
    return response


def register_exception_handlers(app: FastAPI) -> None:
    """Register the application-wide exception to response boundary."""

    app.add_exception_handler(AppError, cast(ExceptionHandler, app_error_handler))
    app.add_exception_handler(
        StarletteHTTPException,
        cast(ExceptionHandler, http_exception_handler),
    )
    app.add_exception_handler(
        RequestValidationError,
        cast(ExceptionHandler, request_validation_error_handler),
    )
    app.add_exception_handler(
        Exception,
        cast(ExceptionHandler, unexpected_exception_handler),
    )
