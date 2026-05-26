from __future__ import annotations

from http import HTTPStatus


class AppError(Exception):
    status_code: int = int(HTTPStatus.INTERNAL_SERVER_ERROR)
    detail: str = "Internal server error."

    def __init__(self, detail: str | None = None) -> None:
        if detail is not None:
            self.detail = detail
        super().__init__(self.detail)


class NotFoundError(AppError):
    status_code = int(HTTPStatus.NOT_FOUND)


class ConflictError(AppError):
    status_code = int(HTTPStatus.CONFLICT)


class UnprocessableEntityError(AppError):
    status_code = int(HTTPStatus.UNPROCESSABLE_ENTITY)


class ServiceUnavailableError(AppError):
    status_code = int(HTTPStatus.SERVICE_UNAVAILABLE)
