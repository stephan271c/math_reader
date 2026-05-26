from __future__ import annotations

from app.core.exceptions import ConflictError


class ExampleConflictError(ConflictError):
    detail = "Example conflict."


async def test_app_error_handler_returns_detail_response(app, client) -> None:
    @app.get("/app-error-test")
    async def raise_app_error() -> None:
        raise ExampleConflictError()

    response = await client.get("/app-error-test")

    assert response.status_code == 409
    assert response.json() == {"detail": "Example conflict."}
