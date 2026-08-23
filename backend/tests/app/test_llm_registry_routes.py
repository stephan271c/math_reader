from __future__ import annotations

from uuid import UUID

import httpx
import pytest
from sqlalchemy import select

from app.llm_registry.models import LlmProviderConnection, LlmProviderModel
from app.llm_registry.service import LlmRegistryService


@pytest.mark.asyncio
async def test_singular_connection_routes_replace_without_returning_secrets(
    app, client, session_factory
) -> None:
    providers = (await client.get("/api/v1/llm/providers")).json()
    assert all(
        set(provider)
        == {"id", "display_name", "default_base_url", "supports_manual_models"}
        for provider in providers
    )
    openai = next(
        provider for provider in providers if provider["display_name"] == "OpenAI"
    )
    path = f"/api/v1/llm/providers/{openai['id']}/connection"

    missing = await client.get(path)
    assert missing.status_code == 200
    assert missing.json() is None

    response = await client.put(
        path,
        json={"api_key": "super-secret"},
    )
    assert response.status_code == 200
    connection = response.json()
    assert set(connection) == {"base_url_override", "enabled", "configured"}
    assert connection["configured"] is True
    assert "secret" not in str(connection).lower()
    assert "id" not in connection

    replaced = await client.put(
        path,
        json={"api_key": "replacement-secret", "enabled": False},
    )
    assert replaced.status_code == 200
    assert replaced.json()["enabled"] is False

    class RecordingRefresher:
        def __init__(self) -> None:
            self.provider_ids: list[UUID] = []

        def request_refresh(self, provider_id: UUID) -> None:
            self.provider_ids.append(provider_id)

    refresher = RecordingRefresher()
    app.state.llm_catalog_refresher = refresher

    url_updated = await client.patch(
        path,
        json={"base_url_override": "https://openai-proxy.example/v1"},
    )
    assert url_updated.status_code == 200
    assert url_updated.json()["base_url_override"] == "https://openai-proxy.example/v1"
    assert url_updated.json()["enabled"] is False

    enabled = await client.patch(path, json={"enabled": True})
    assert enabled.status_code == 200
    assert enabled.json()["base_url_override"] == "https://openai-proxy.example/v1"
    assert enabled.json()["enabled"] is True

    reset = await client.patch(path, json={"base_url_override": None})
    assert reset.status_code == 200
    assert reset.json()["base_url_override"] is None
    assert reset.json()["enabled"] is True
    assert reset.json()["configured"] is True

    status = await client.get(path)
    assert status.status_code == 200
    assert status.json()["base_url_override"] is None
    assert status.json()["enabled"] is True
    assert "replacement-secret" not in status.text
    assert "api_key" not in status.text

    discovery_requests: list[httpx.Request] = []

    def discover(request: httpx.Request) -> httpx.Response:
        discovery_requests.append(request)
        return httpx.Response(200, json={"data": []})

    async with session_factory() as session:
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(discover)
        ) as http_client:
            await LlmRegistryService(session, client=http_client).refresh_models(
                UUID(openai["id"])
            )

    assert [str(request.url) for request in discovery_requests] == [
        "https://api.openai.com/v1/models"
    ]
    assert discovery_requests[0].headers["Authorization"] == (
        "Bearer replacement-secret"
    )
    assert refresher.provider_ids == [UUID(openai["id"]), UUID(openai["id"])]

    deleted = await client.delete(path)
    assert deleted.status_code == 204
    assert (await client.get(path)).json() is None


def test_registry_openapi_marks_secret_write_only_and_has_no_credential_identity(
    openapi_schema: dict,
) -> None:
    schemas = openapi_schema["components"]["schemas"]
    writable = schemas["ConnectionUpsert"]
    assert writable["properties"]["api_key"]["writeOnly"] is True
    assert set(schemas["ProviderRead"]["properties"]) == {
        "id",
        "display_name",
        "default_base_url",
        "supports_manual_models",
    }
    assert set(schemas["ConnectionStatusRead"]["properties"]) == {
        "base_url_override",
        "enabled",
        "configured",
    }
    assert set(schemas["ModelRead"]["properties"]) == {
        "id",
        "remote_model_id",
        "display_name",
        "editable",
        "available",
        "reasoning_control",
    }
    assert set(schemas["CatalogRead"]["properties"]) == {"models"}
    assert "remoteModelId" not in schemas["TaskSelectionRead"]["properties"]
    for name, schema in schemas.items():
        if name != "ConnectionUpsert":
            assert "api_key" not in schema.get("properties", {}), name
        properties = schema.get("properties", {})
        assert "credentialId" not in properties, name
        assert "credential_id" not in properties, name
        assert "credentialLabel" not in properties, name


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "payload",
    [
        {"authentication_kind": "oauth", "api_key": "connection-secret"},
        {},
        {"api_key": "   "},
        {"api_key": {"nested": "connection-secret"}},
        {"api_key": 12345},
        {"api_key": "connection-secret", "extra": "connection-secret"},
    ],
)
async def test_connection_validation_rejects_unsupported_secret_shapes_without_echo(
    client,
    payload,
) -> None:
    providers = (await client.get("/api/v1/llm/providers")).json()
    provider = next(row for row in providers if row["display_name"] == "OpenAI")

    response = await client.put(
        f"/api/v1/llm/providers/{provider['id']}/connection",
        json=payload,
    )

    assert response.status_code == 422
    assert "connection-secret" not in response.text
    assert "12345" not in response.text
    assert '"input"' not in response.text


@pytest.mark.asyncio
async def test_status_fails_closed_for_unreadable_stored_ciphertext(
    client, session_factory
) -> None:
    providers = (await client.get("/api/v1/llm/providers")).json()
    provider = next(row for row in providers if row["display_name"] == "OpenAI")
    async with session_factory() as session:
        session.add(
            LlmProviderConnection(
                provider_id=UUID(provider["id"]),
                base_url_override=None,
                api_key_ciphertext="must-not-leak",
                enabled=True,
            )
        )
        await session.commit()

    response = await client.get(f"/api/v1/llm/providers/{provider['id']}/connection")

    assert response.status_code == 409
    assert "must-not-leak" not in response.text


@pytest.mark.asyncio
async def test_status_requires_an_effective_base_url(client) -> None:
    providers = (await client.get("/api/v1/llm/providers")).json()
    provider = next(
        row for row in providers if row["display_name"] == "OpenAI-compatible"
    )

    response = await client.put(
        f"/api/v1/llm/providers/{provider['id']}/connection",
        json={"api_key": "write-only"},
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
    provider = next(
        row for row in providers if row["display_name"] == "OpenAI-compatible"
    )

    response = await client.put(
        f"/api/v1/llm/providers/{provider['id']}/connection",
        json={
            "base_url_override": base_url,
            "api_key": "write-only",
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
    provider = next(
        row for row in providers if row["display_name"] == "OpenAI-compatible"
    )
    path = f"/api/v1/llm/providers/{provider['id']}/connection"
    created = await client.put(
        path,
        json={"api_key": "write-only", "base_url_override": "https://valid.example/v1"},
    )
    assert created.status_code == 200
    async with session_factory() as session:
        connection = await session.get(LlmProviderConnection, UUID(provider["id"]))
        assert connection is not None
        connection.base_url_override = "https://stored-secret@provider.example/v1"
        await session.commit()

    response = await client.get(path)

    assert response.status_code == 200
    assert response.json()["configured"] is False
    assert response.json()["base_url_override"] is None
    assert "stored-secret" not in response.text
    assert "write-only" not in response.text


@pytest.mark.asyncio
async def test_manual_model_route_changes_create_new_immutable_identity(
    client, session_factory
) -> None:
    providers = (await client.get("/api/v1/llm/providers")).json()
    provider = next(
        row for row in providers if row["display_name"] == "OpenAI-compatible"
    )
    await client.put(
        f"/api/v1/llm/providers/{provider['id']}/connection",
        json={
            "base_url_override": "https://manual.example.test/v1",
            "api_key": "secret",
        },
    )
    created = await client.post(
        f"/api/v1/llm/providers/{provider['id']}/models",
        json={"remote_model_id": "private/model"},
    )
    assert created.status_code == 201
    assert set(created.json()) == {
        "id",
        "remote_model_id",
        "display_name",
        "editable",
        "available",
        "reasoning_control",
    }
    assert created.json()["display_name"] == "private/model"

    updated = await client.patch(
        f"/api/v1/llm/providers/{provider['id']}/models/{created.json()['id']}",
        json={"display_name": "Private Model"},
    )
    assert updated.status_code == 200
    assert updated.json()["display_name"] == "Private Model"

    rotated = await client.put(
        f"/api/v1/llm/providers/{provider['id']}/connection",
        json={
            "base_url_override": "https://revised.example.test/v1",
            "api_key": "rotated-secret",
        },
    )
    assert rotated.status_code == 200
    revision = await client.post(
        f"/api/v1/llm/providers/{provider['id']}/models",
        json={"remote_model_id": "private/model"},
    )
    assert revision.status_code == 201
    assert revision.json()["id"] != created.json()["id"]
    catalog = await client.get(f"/api/v1/llm/providers/{provider['id']}/models")
    assert set(catalog.json()) == {"models"}
    by_id = {row["id"]: row for row in catalog.json()["models"]}
    assert by_id[created.json()["id"]]["available"] is False
    assert by_id[revision.json()["id"]]["available"] is True

    async with session_factory() as session:
        admitted = await LlmRegistryService(session).resolve_admitted_model(
            model_id=UUID(created.json()["id"])
        )
    assert admitted.base_url == "https://manual.example.test/v1"
    assert admitted.api_key == "rotated-secret"


@pytest.mark.asyncio
async def test_manual_model_rejects_nul_identity_without_persisting_rows(
    client, session_factory
) -> None:
    providers = (await client.get("/api/v1/llm/providers")).json()
    provider = next(
        row for row in providers if row["display_name"] == "OpenAI-compatible"
    )
    await client.put(
        f"/api/v1/llm/providers/{provider['id']}/connection",
        json={
            "base_url_override": "https://manual.example.test/v1",
            "api_key": "secret",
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
