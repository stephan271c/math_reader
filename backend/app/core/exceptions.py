"""Application exceptions translated into standardized HTTP error responses."""

from __future__ import annotations

from collections.abc import Mapping
from http import HTTPStatus
from typing import Any


class AppError(Exception):
    """Base for failures that are safe to expose through the API contract.

    Subclasses define the HTTP status and machine-readable code; details should
    contain JSON-serializable context for clients and logs.
    """

    status_code: int = int(HTTPStatus.INTERNAL_SERVER_ERROR)
    code: str = "internal_server_error"
    message: str = "Internal server error."

    def __init__(
        self,
        message: str | None = None,
        *,
        details: Mapping[str, Any] | None = None,
    ) -> None:
        if message is not None:
            self.message = message
        self.details = dict(details or {})
        super().__init__(self.message)

    @property
    def detail(self) -> str:
        """Compatibility alias for handlers expecting HTTPException-style detail."""

        return self.message


class NotFoundError(AppError):
    """Requested application resource was not found."""

    status_code = int(HTTPStatus.NOT_FOUND)
    code = "not_found"


class ConflictError(AppError):
    """Requested operation conflicts with current application state."""

    status_code = int(HTTPStatus.CONFLICT)
    code = "conflict"


class UnprocessableEntityError(AppError):
    """Request payload was syntactically valid but violates app-level rules."""

    status_code = int(HTTPStatus.UNPROCESSABLE_ENTITY)
    code = "unprocessable_entity"


class ServiceUnavailableError(AppError):
    """Required application dependency is temporarily unavailable."""

    status_code = int(HTTPStatus.SERVICE_UNAVAILABLE)
    code = "service_unavailable"
