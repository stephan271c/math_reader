"""Public error response schemas advertised by routes and OpenAPI."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class ErrorBody(BaseModel):
    """Stable payload nested under the top-level API error envelope."""

    code: str
    message: str
    details: dict[str, Any] = Field(default_factory=dict)
    request_id: str


class ErrorResponse(BaseModel):
    """Top-level API error envelope returned by exception handlers."""

    error: ErrorBody


def error_response_metadata(
    *status_codes: int,
) -> dict[int | str, dict[str, Any]]:
    """Declare the standard error model for route response metadata."""

    return {status_code: {"model": ErrorResponse} for status_code in status_codes}
