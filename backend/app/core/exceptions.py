from __future__ import annotations

from collections.abc import Mapping
from http import HTTPStatus
from typing import Any


class AppError(Exception):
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
        return self.message


class NotFoundError(AppError):
    status_code = int(HTTPStatus.NOT_FOUND)
    code = "not_found"


class ConflictError(AppError):
    status_code = int(HTTPStatus.CONFLICT)
    code = "conflict"


class UnprocessableEntityError(AppError):
    status_code = int(HTTPStatus.UNPROCESSABLE_ENTITY)
    code = "unprocessable_entity"


class ServiceUnavailableError(AppError):
    status_code = int(HTTPStatus.SERVICE_UNAVAILABLE)
    code = "service_unavailable"
