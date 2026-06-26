from __future__ import annotations

from fastapi import Body
from httpx import ASGITransport, AsyncClient
from pydantic import BaseModel, Field

from app.core.exceptions import ConflictError, UnprocessableEntityError


class ExampleConflictError(ConflictError):
    code = "example_conflict"
    message = "Example conflict."


class ExampleUnprocessableEntityError(UnprocessableEntityError):
    code = "example_unprocessable_entity"
    message = "Example unprocessable entity."


class ValidationTestPayload(BaseModel):
    name: str = Field(min_length=1)


def _error(response) -> dict:
    payload = response.json()
    assert "detail" not in payload
    assert response.headers["x-request-id"] == payload["error"]["request_id"]
    return payload["error"]


async def test_app_error_handler_returns_error_response(app, client) -> None:
    @app.get("/app-error-test")
    async def raise_app_error() -> None:
        raise ExampleConflictError(details={"field": "name"})

    response = await client.get(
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


async def test_app_error_handler_returns_422_error_response(app, client) -> None:
    @app.get("/app-error-422-test")
    async def raise_app_error() -> None:
        raise ExampleUnprocessableEntityError()

    response = await client.get("/app-error-422-test")

    assert response.status_code == 422
    error = _error(response)
    assert error["code"] == "example_unprocessable_entity"
    assert error["message"] == "Example unprocessable entity."
    assert error["details"] == {}
    assert error["request_id"].startswith("req_")


async def test_request_validation_error_handler_returns_error_response(
    app, client
) -> None:
    @app.post("/validation-error-test")
    async def validate_payload(
        payload: ValidationTestPayload = Body(...),
    ) -> dict[str, str]:
        return {"name": payload.name}

    response = await client.post("/validation-error-test", json={})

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


async def test_http_exception_handler_returns_not_found_error_response(client) -> None:
    response = await client.get("/api/v1/not-a-route")

    assert response.status_code == 404
    error = _error(response)
    assert error["code"] == "http_not_found"
    assert error["message"] == "Not Found"
    assert error["details"] == {}


async def test_http_exception_handler_returns_method_not_allowed_error_response(
    app,
    client,
) -> None:
    @app.get("/method-not-allowed-test")
    async def method_not_allowed_test() -> dict[str, bool]:
        return {"ok": True}

    response = await client.post(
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


async def test_unexpected_exception_handler_returns_safe_error(app) -> None:
    @app.get("/unexpected-error-test")
    async def raise_unexpected_error() -> None:
        raise RuntimeError("provider secret leaked")

    async with AsyncClient(
        transport=ASGITransport(app=app, raise_app_exceptions=False),
        base_url="http://testserver",
    ) as client:
        response = await client.get("/unexpected-error-test")

    assert response.status_code == 500
    assert "provider secret leaked" not in response.text
    error = _error(response)
    assert error["code"] == "internal_server_error"
    assert error["message"] == "Internal server error."
    assert error["details"] == {}
