from __future__ import annotations

import pytest

from app.llm_registry.models import LlmProviderConnection


@pytest.mark.asyncio
async def test_connection_routes_use_provider_slug_and_never_return_secrets(
    client,
) -> None:
    providers = (await client.get("/api/v1/llm/providers")).json()
    assert all(
        set(provider)
        == {"slug", "display_name", "default_base_url", "supports_manual_models"}
        for provider in providers
    )
    assert any(provider["slug"] == "openai" for provider in providers)
    path = "/api/v1/llm/providers/openai/connection"

    assert (await client.get(path)).json() is None
    created = await client.put(path, json={"api_key": "super-secret"})
    assert created.status_code == 200
    assert created.json() == {
        "base_url_override": None,
        "enabled": True,
        "configured": True,
    }
    assert "secret" not in created.text.lower()

    updated = await client.patch(
        path,
        json={"base_url_override": "https://proxy.example/v1", "enabled": False},
    )
    assert updated.status_code == 200
    assert updated.json() == {
        "base_url_override": "https://proxy.example/v1",
        "enabled": False,
        "configured": True,
    }
    assert "api_key" not in (await client.get(path)).text

    deleted = await client.delete(path)
    assert deleted.status_code == 204
    assert (await client.get(path)).json() is None


def test_registry_openapi_is_symbolic_and_marks_secret_write_only(
    openapi_schema: dict,
) -> None:
    schemas = openapi_schema["components"]["schemas"]
    assert schemas["ConnectionUpsert"]["properties"]["api_key"]["writeOnly"] is True
    assert set(schemas["ProviderRead"]["properties"]) == {
        "slug",
        "display_name",
        "default_base_url",
        "supports_manual_models",
    }
    assert set(schemas["ModelRead"]["properties"]) == {
        "remote_model_id",
        "display_name",
        "editable",
        "available",
        "reasoning_control",
    }
    assert set(schemas["TaskSelectionUpdate"]["properties"]) == {
        "providerSlug",
        "remoteModelId",
        "reasoningEffort",
    }
    assert set(schemas["TaskSelectionRead"]["properties"]) == {
        "taskKind",
        "configured",
        "available",
        "providerSlug",
        "remoteModelId",
        "providerDisplayName",
        "modelDisplayName",
        "reasoningEffort",
    }
    assert "TaskAuthorityUpdate" not in schemas
    assert all(
        "modelId" not in schema.get("properties", {}) for schema in schemas.values()
    )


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
async def test_connection_validation_rejects_secret_shapes_without_echo(
    client,
    payload,
) -> None:
    response = await client.put(
        "/api/v1/llm/providers/openai/connection",
        json=payload,
    )
    assert response.status_code == 422
    assert "connection-secret" not in response.text
    assert "12345" not in response.text
    assert '"input"' not in response.text


@pytest.mark.asyncio
async def test_status_fails_closed_for_unreadable_stored_ciphertext(
    client,
    session_factory,
) -> None:
    async with session_factory() as session:
        session.add(
            LlmProviderConnection(
                provider_slug="openai",
                base_url_override=None,
                api_key_ciphertext="must-not-leak",
                enabled=True,
            )
        )
        await session.commit()

    response = await client.get("/api/v1/llm/providers/openai/connection")
    assert response.status_code == 409
    assert "must-not-leak" not in response.text


@pytest.mark.asyncio
async def test_manual_model_routes_use_remote_model_id_as_symbolic_key(client) -> None:
    await client.put(
        "/api/v1/llm/providers/openai-compatible/connection",
        json={
            "api_key": "write-only",
            "base_url_override": "https://compatible.example/v1",
        },
    )
    created = await client.post(
        "/api/v1/llm/providers/openai-compatible/models",
        json={"remote_model_id": "private/model", "display_name": "Private"},
    )
    assert created.status_code == 201
    assert created.json()["remote_model_id"] == "private/model"
    assert "id" not in created.json()

    updated = await client.patch(
        "/api/v1/llm/providers/openai-compatible/models/private/model",
        json={"display_name": "Renamed"},
    )
    assert updated.status_code == 200
    assert updated.json()["display_name"] == "Renamed"

    catalog = await client.get("/api/v1/llm/providers/openai-compatible/models")
    assert catalog.status_code == 200
    assert catalog.json()["models"] == [updated.json()]


@pytest.mark.asyncio
async def test_unknown_provider_slug_is_not_found(client) -> None:
    response = await client.get("/api/v1/llm/providers/not-a-provider/models")
    assert response.status_code == 404
