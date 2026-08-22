from __future__ import annotations

from uuid import UUID

import pytest
from sqlalchemy import select
from sqlalchemy.orm import undefer

from app.llm_registry.models import LlmProviderConnection, LlmProviderModel


@pytest.mark.asyncio
async def test_singular_connection_routes_replace_without_returning_secrets(
    client, session_factory
) -> None:
    providers = (await client.get("/api/v1/llm/providers")).json()
    openai = next(provider for provider in providers if provider["slug"] == "openai")
    path = f"/api/v1/llm/providers/{openai['id']}/connection"

    missing = await client.get(path)
    assert missing.status_code == 200
    assert missing.json() is None

    response = await client.put(
        path,
        json={
            "authentication_kind": "api_key",
            "secret_json": {"api_key": "super-secret"},
        },
    )
    assert response.status_code == 200
    connection = response.json()
    assert connection["provider_id"] == openai["id"]
    assert connection["configured"] is True
    assert "secret" not in str(connection).lower()
    assert "id" not in connection

    replaced = await client.put(
        path,
        json={
            "authentication_kind": "api_key",
            "secret_json": {"api_key": "replacement-secret"},
            "enabled": False,
        },
    )
    assert replaced.status_code == 200
    assert replaced.json()["enabled"] is False

    url_updated = await client.patch(
        path,
        json={"base_url_override": "https://openai-proxy.example/v1"},
    )
    assert url_updated.status_code == 200
    assert url_updated.json()["base_url_override"] == "https://openai-proxy.example/v1"
    assert url_updated.json()["enabled"] is False

    status = await client.get(path)
    assert status.status_code == 200
    assert "replacement-secret" not in status.text
    assert "secret_json" not in status.text

    async with session_factory() as session:
        rows = (
            await session.scalars(
                select(LlmProviderConnection)
                .options(undefer(LlmProviderConnection.secret_json))
                .where(LlmProviderConnection.provider_id == UUID(openai["id"]))
            )
        ).all()
        assert len(rows) == 1
        assert rows[0].secret_json == {"api_key": "replacement-secret"}
        assert rows[0].base_url_override == "https://openai-proxy.example/v1"

    deleted = await client.delete(path)
    assert deleted.status_code == 204
    assert (await client.get(path)).json() is None


def test_registry_openapi_marks_secret_write_only_and_has_no_credential_identity(
    openapi_schema: dict,
) -> None:
    schemas = openapi_schema["components"]["schemas"]
    writable = schemas["ConnectionUpsert"]
    assert writable["properties"]["secret_json"]["writeOnly"] is True
    for name, schema in schemas.items():
        if name != "ConnectionUpsert":
            assert "secret_json" not in schema.get("properties", {}), name
        properties = schema.get("properties", {})
        assert "credentialId" not in properties, name
        assert "credential_id" not in properties, name
        assert "credentialLabel" not in properties, name


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "authentication_kind,secret_json",
    [
        ("oauth", {"api_key": "connection-secret"}),
        ("api_key", {}),
        ("api_key", {"api_key": "   "}),
        ("api_key", {"api_key": {"nested": "connection-secret"}}),
        ("api_key", {"api_key": 12345}),
        ("api_key", {"api_key": "connection-secret", "extra": "connection-secret"}),
    ],
)
async def test_connection_validation_rejects_unsupported_secret_shapes_without_echo(
    client,
    authentication_kind,
    secret_json,
) -> None:
    providers = (await client.get("/api/v1/llm/providers")).json()
    provider = next(row for row in providers if row["slug"] == "openai")

    response = await client.put(
        f"/api/v1/llm/providers/{provider['id']}/connection",
        json={
            "authentication_kind": authentication_kind,
            "secret_json": secret_json,
        },
    )

    assert response.status_code == 422
    assert "connection-secret" not in response.text
    assert "12345" not in response.text
    assert '"input"' not in response.text


@pytest.mark.asyncio
async def test_status_only_reports_supported_stored_connection_as_configured(
    client, session_factory
) -> None:
    providers = (await client.get("/api/v1/llm/providers")).json()
    provider = next(row for row in providers if row["slug"] == "openai")
    async with session_factory() as session:
        session.add(
            LlmProviderConnection(
                provider_id=UUID(provider["id"]),
                base_url_override=None,
                authentication_kind="oauth",
                secret_json={"token": "must-not-leak"},
                enabled=True,
            )
        )
        await session.commit()

    response = await client.get(f"/api/v1/llm/providers/{provider['id']}/connection")

    assert response.status_code == 200
    assert response.json()["configured"] is False
    assert "must-not-leak" not in response.text


@pytest.mark.asyncio
async def test_status_requires_an_effective_base_url(client) -> None:
    providers = (await client.get("/api/v1/llm/providers")).json()
    provider = next(row for row in providers if row["slug"] == "openai-compatible")

    response = await client.put(
        f"/api/v1/llm/providers/{provider['id']}/connection",
        json={"secret_json": {"api_key": "write-only"}},
    )

    assert response.status_code == 200
    assert response.json()["configured"] is False
    assert "write-only" not in response.text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "base_url",
    (
        "ftp://provider.example/v1",
        "https://embedded-secret@provider.example/v1",
        "https://provider.example:not-a-port/v1",
        "https://provider.example/v1?api_key=embedded-secret",
        "https://provider.example/v1#embedded-secret",
    ),
)
async def test_connection_rejects_malformed_or_secret_bearing_base_urls(
    client,
    base_url: str,
) -> None:
    providers = (await client.get("/api/v1/llm/providers")).json()
    provider = next(row for row in providers if row["slug"] == "openai-compatible")

    response = await client.put(
        f"/api/v1/llm/providers/{provider['id']}/connection",
        json={
            "base_url_override": base_url,
            "secret_json": {"api_key": "write-only"},
        },
    )

    assert response.status_code == 422
    assert "embedded-secret" not in response.text
    assert "write-only" not in response.text


@pytest.mark.asyncio
async def test_status_redacts_malformed_stored_base_url(
    client,
    session_factory,
) -> None:
    providers = (await client.get("/api/v1/llm/providers")).json()
    provider = next(row for row in providers if row["slug"] == "openai-compatible")
    async with session_factory() as session:
        session.add(
            LlmProviderConnection(
                provider_id=UUID(provider["id"]),
                base_url_override="https://stored-secret@provider.example/v1",
                authentication_kind="api_key",
                secret_json={"api_key": "write-only"},
                enabled=True,
            )
        )
        await session.commit()

    response = await client.get(f"/api/v1/llm/providers/{provider['id']}/connection")

    assert response.status_code == 200
    assert response.json()["configured"] is False
    assert response.json()["base_url_override"] is None
    assert "stored-secret" not in response.text
    assert "write-only" not in response.text


@pytest.mark.asyncio
async def test_manual_model_create_and_update_routes(client) -> None:
    providers = (await client.get("/api/v1/llm/providers")).json()
    provider = next(row for row in providers if row["slug"] == "openai-compatible")
    await client.put(
        f"/api/v1/llm/providers/{provider['id']}/connection",
        json={
            "base_url_override": "https://manual.example.test/v1",
            "secret_json": {"api_key": "secret"},
        },
    )
    created = await client.post(
        f"/api/v1/llm/providers/{provider['id']}/models",
        json={"remote_model_id": "private/model"},
    )
    assert created.status_code == 201
    assert created.json()["display_name"] == "private/model"

    updated = await client.patch(
        f"/api/v1/llm/providers/{provider['id']}/models/{created.json()['id']}",
        json={"display_name": "Private Model"},
    )
    assert updated.status_code == 200
    assert updated.json()["display_name"] == "Private Model"


@pytest.mark.asyncio
async def test_manual_model_rejects_nul_identity_without_persisting_rows(
    client, session_factory
) -> None:
    providers = (await client.get("/api/v1/llm/providers")).json()
    provider = next(row for row in providers if row["slug"] == "openai-compatible")
    await client.put(
        f"/api/v1/llm/providers/{provider['id']}/connection",
        json={
            "base_url_override": "https://manual.example.test/v1",
            "secret_json": {"api_key": "secret"},
        },
    )

    rejected = await client.post(
        f"/api/v1/llm/providers/{provider['id']}/models",
        json={"remote_model_id": "mo\x00del"},
    )

    assert rejected.status_code == 422
    async with session_factory() as session:
        provider_models = await session.scalars(
            select(LlmProviderModel).where(
                LlmProviderModel.provider_id == UUID(provider["id"])
            )
        )
        assert list(provider_models) == []
