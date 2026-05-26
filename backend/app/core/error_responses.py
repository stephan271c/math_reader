from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class ErrorBody(BaseModel):
    code: str
    message: str
    details: dict[str, Any] = Field(default_factory=dict)
    request_id: str


class ErrorResponse(BaseModel):
    error: ErrorBody


def error_response_metadata(
    *status_codes: int,
) -> dict[int, dict[str, type[ErrorResponse]]]:
    return {status_code: {"model": ErrorResponse} for status_code in status_codes}
