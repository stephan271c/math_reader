from __future__ import annotations

import logging

from fastapi import Body, FastAPI
from httpx import ASGITransport, AsyncClient
from pydantic import BaseModel, Field
import pytest

from app.core.exceptions import ConflictError, UnprocessableEntityError
import app.core.exception_handlers as exception_handlers
from app.core.exception_handlers import register_exception_handlers
from app.core.request_id import request_id_middleware
from app.core.config import Settings
from app.main import create_app


class ExampleConflictError(ConflictError):
    code = "example_conflict"
    message = "Example conflict."


class ExampleUnprocessableEntityError(UnprocessableEntityError):
    code = "example_unprocessable_entity"
    message = "Example unprocessable entity."


class ValidationTestPayload(BaseModel):
    name: str = Field(min_length=1)


@pytest.fixture
def handler_app() -> FastAPI:
    app = FastAPI()
    app.middleware("http")(request_id_middleware)
    register_exception_handlers(app)
    return app


@pytest.fixture
async def handler_client(handler_app: FastAPI):
    async with AsyncClient(
        transport=ASGITransport(app=handler_app, raise_app_exceptions=False),
        base_url="http://testserver",
    ) as client:
        yield client


def _error(response) -> dict:
    payload = response.json()
    assert "detail" not in payload
    assert response.headers["x-request-id"] == payload["error"]["request_id"]
    return payload["error"]


async def test_app_error_handler_returns_error_response(
    handler_app,
    handler_client,
) -> None:
    @handler_app.get("/app-error-test")
    async def raise_app_error() -> None:
        raise ExampleConflictError(details={"field": "name"})

    response = await handler_client.get(
        "/app-error-test",
        headers={"X-Request-ID": "req_test"},
    )

    assert response.status_code == 409
    assert _error(response) == {
        "code": "example_conflict",
        "message": "Example conflict.",
        "details": {"field": "name"},
        "request_id": "req_test",
    }


async def test_app_error_handler_returns_422_error_response(
    handler_app,
    handler_client,
) -> None:
    @handler_app.get("/app-error-422-test")
    async def raise_app_error() -> None:
        raise ExampleUnprocessableEntityError()

    response = await handler_client.get("/app-error-422-test")

    assert response.status_code == 422
    error = _error(response)
    assert error["code"] == "example_unprocessable_entity"
    assert error["message"] == "Example unprocessable entity."
    assert error["details"] == {}
    assert error["request_id"].startswith("req_")


async def test_request_validation_error_handler_returns_error_response(
    handler_app,
    handler_client,
) -> None:
    @handler_app.post("/validation-error-test")
    async def validate_payload(
        payload: ValidationTestPayload = Body(...),
    ) -> dict[str, str]:
        return {"name": payload.name}

    response = await handler_client.post("/validation-error-test", json={})

    assert response.status_code == 422
    error = _error(response)
    assert error["code"] == "request_validation_failed"
    assert error["message"] == "Request validation failed."
    assert error["request_id"].startswith("req_")
    assert error["details"]["issues"] == [
        {
            "path": ["body", "name"],
            "message": "Field required",
            "type": "missing",
        }
    ]


async def test_http_exception_handler_returns_not_found_error_response(
    handler_client,
) -> None:
    response = await handler_client.get("/not-a-route")

    assert response.status_code == 404
    error = _error(response)
    assert error["code"] == "http_not_found"
    assert error["message"] == "Not Found"
    assert error["details"] == {}


async def test_http_exception_handler_returns_method_not_allowed_error_response(
    handler_app,
    handler_client,
) -> None:
    @handler_app.get("/method-not-allowed-test")
    async def method_not_allowed_test() -> dict[str, bool]:
        return {"ok": True}

    response = await handler_client.post(
        "/method-not-allowed-test",
        headers={"X-Request-ID": "req_405"},
    )

    assert response.status_code == 405
    assert set(response.headers["allow"].split(", ")) >= {"GET"}
    error = _error(response)
    assert error == {
        "code": "http_method_not_allowed",
        "message": "Method Not Allowed",
        "details": {},
        "request_id": "req_405",
    }


async def test_unexpected_exception_handler_returns_safe_error(
    handler_app,
    handler_client,
    caplog: pytest.LogCaptureFixture,
) -> None:
    @handler_app.get("/unexpected-error-test")
    async def raise_unexpected_error() -> None:
        raise RuntimeError("provider secret leaked")

    with caplog.at_level(logging.ERROR, logger="app.core.exception_handlers"):
        response = await handler_client.get("/unexpected-error-test")

    assert response.status_code == 500
    assert "provider secret leaked" not in response.text
    error = _error(response)
    assert error["code"] == "internal_server_error"
    assert error["message"] == "Internal server error."
    assert error["details"] == {}
    [failure_log] = [
        record
        for record in caplog.records
        if record.message.startswith("Unhandled request exception.")
    ]
    assert failure_log.exc_info is not None
    assert failure_log.exc_info[1].args == ("provider secret leaked",)
    assert "failure_stage=http_request" in failure_log.message
    assert "failure_code=unexpected_exception" in failure_log.message
    assert "error_type=RuntimeError" in failure_log.message


async def test_unexpected_exception_handler_returns_safe_error_when_logging_fails(
    handler_app,
    handler_client,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    @handler_app.get("/unexpected-logging-error-test")
    async def raise_unexpected_error() -> None:
        raise RuntimeError("provider secret leaked")

    def fail_log(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("logging unavailable")

    monkeypatch.setattr(exception_handlers.logger, "error", fail_log)

    response = await handler_client.get(
        "/unexpected-logging-error-test",
        headers={"X-Request-ID": "req_broken_logger"},
    )

    assert response.status_code == 500
    assert _error(response) == {
        "code": "internal_server_error",
        "message": "Internal server error.",
        "details": {},
        "request_id": "req_broken_logger",
    }
    assert "provider secret leaked" not in response.text


async def test_create_app_wires_public_exception_contract() -> None:
    app = create_app(Settings(_env_file=None))
    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://testserver",
    ) as client:
        response = await client.get(
            "/api/v1/not-a-route",
            headers={"X-Request-ID": "req_full_app"},
        )

    assert response.status_code == 404
    assert _error(response) == {
        "code": "http_not_found",
        "message": "Not Found",
        "details": {},
        "request_id": "req_full_app",
    }
