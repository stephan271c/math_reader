from __future__ import annotations

import pytest
from httpx import ASGITransport, AsyncClient

from app.core.config import Settings
from app.main import create_app


@pytest.mark.parametrize("frontend_port", [3000, 3100])
@pytest.mark.parametrize("host", ["localhost", "127.0.0.1"])
async def test_cors_allows_only_configured_loopback_frontend(
    frontend_port: int,
    host: str,
) -> None:
    app = create_app(Settings(_env_file=None, frontend_port=frontend_port))
    origin = f"http://{host}:{frontend_port}"
    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://testserver",
    ) as client:
        response = await client.options(
            "/health",
            headers={
                "Access-Control-Request-Method": "GET",
                "Origin": origin,
            },
        )

    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == origin


@pytest.mark.parametrize(
    "origin",
    [
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://192.168.1.20:3100",
        "https://localhost:3100",
    ],
)
async def test_cors_rejects_every_origin_outside_the_configured_loopback_pair(
    origin: str,
) -> None:
    app = create_app(Settings(_env_file=None, frontend_port=3100))
    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://testserver",
    ) as client:
        response = await client.options(
            "/health",
            headers={
                "Access-Control-Request-Method": "GET",
                "Origin": origin,
            },
        )

    assert "access-control-allow-origin" not in response.headers
