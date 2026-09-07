from __future__ import annotations

import pytest

from app.llm_registry.models import LlmProviderConnection, LlmTaskSelection
from app.llm_registry.model_context import MAX_CONTEXT_LIMIT_TOKENS


@pytest.fixture(autouse=True)
def deterministic_manual_protocol(monkeypatch: pytest.MonkeyPatch) -> None:
    async def resolve_chat_protocol(**_kwargs: object) -> str:
        return "chat_completions"

    monkeypatch.setattr(
        "app.llm_registry.service.resolve_model_api_protocol",
        resolve_chat_protocol,
    )


@pytest.mark.asyncio
async def test_connection_routes_use_provider_slug_and_never_return_secrets(
    client,
) -> None:
    providers = (await client.get("/api/v1/llm/providers")).json()
    assert all(
        set(provider)
        == {
            "slug",
            "display_name",
            "default_base_url",
            "supports_manual_models",
            "credential_fields",
            "connected",
            "connection_enabled",
            "enabled_model_count",
            "catalog_model_count",
            "catalog_error",
            "catalog_refresh_required",
        }
        for provider in providers
    )
    assert any(provider["slug"] == "openai" for provider in providers)
    path = "/api/v1/llm/providers/openai/connection"

    assert (await client.get(path)).json() is None


@pytest.mark.asyncio
async def test_opencode_requires_and_accepts_an_explicit_base_url(client) -> None:
    path = "/api/v1/llm/providers/opencode/connection"
    missing = await client.put(path, json={"api_key": "secret"})
    assert missing.status_code == 422
    assert "requires a base API URL" in missing.text
    assert (await client.get(path)).json() is None

    for endpoint in (
        "https://gateway.example/v1/responses",
        "https://gateway.example/v1/chat/completions",
    ):
        rejected = await client.put(
            path,
            json={"api_key": "secret", "base_url_override": endpoint},
        )
        assert rejected.status_code == 422
        assert "provider base URL" in rejected.text

    created = await client.put(
        path,
        json={
            "api_key": "super-secret",
            "base_url_override": "https://gateway.example/api/v1",
        },
    )
    assert created.status_code == 200
    assert created.json() == {
        "base_url_override": "https://gateway.example/api/v1",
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
    assert set(schemas["ManualModelCreate"]["properties"]) == {
        "remote_model_id",
        "display_name",
    }
    assert set(schemas["ManualModelUpdate"]["properties"]) == {"display_name"}
    assert set(schemas["ProviderSummaryRead"]["properties"]) == {
        "slug",
        "display_name",
        "default_base_url",
        "supports_manual_models",
        "credential_fields",
        "connected",
        "connection_enabled",
        "enabled_model_count",
        "catalog_model_count",
        "catalog_error",
        "catalog_refresh_required",
    }
    assert set(schemas["ModelRead"]["properties"]) == {
        "remote_model_id",
        "display_name",
        "api_protocol",
        "preferred_protocol",
        "supported_protocols",
        "editable",
        "enabled",
        "available",
        "deprecated",
        "max_output_tokens",
        "input_cost_per_token",
        "output_cost_per_token",
        "cache_read_input_cost_per_token",
        "cache_creation_input_cost_per_token",
        "cost_unit",
        "input_modalities",
        "output_modalities",
        "catalog_source",
        "catalog_revision",
        "reasoning_control",
        "context",
    }
    assert schemas["ModelContextRead"]["discriminator"]["propertyName"] == "status"
    assert set(schemas["ModelContextAvailableRead"]["properties"]) == {
        "status",
        "provider_slug",
        "remote_model_id",
        "context_limit_tokens",
        "effective_compaction_threshold_tokens",
        "compaction_threshold_tokens_override",
        "compaction_threshold_source",
    }
    assert set(schemas["ModelContextUnavailableRead"]["properties"]) == {
        "status",
        "provider_slug",
        "remote_model_id",
    }
    assert (
        schemas["ModelContextAvailableRead"]["properties"]["context_limit_tokens"][
            "maximum"
        ]
        == MAX_CONTEXT_LIMIT_TOKENS
    )
    update_limit_schema = schemas["ModelContextUpdate"]["properties"][
        "context_limit_tokens"
    ]["anyOf"]
    assert any(
        item.get("maximum") == MAX_CONTEXT_LIMIT_TOKENS for item in update_limit_schema
    )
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
    assert "title_generation" in schemas["LlmTaskKind"]["enum"]


@pytest.mark.asyncio
async def test_title_task_selection_is_unconfigured_and_delete_is_idempotent(
    client,
    session_factory,
) -> None:
    selections = (await client.get("/api/v1/llm/task-selections")).json()
    title_selection = next(
        item for item in selections if item["taskKind"] == "title_generation"
    )
    assert title_selection == {
        "taskKind": "title_generation",
        "configured": False,
        "available": False,
        "providerSlug": None,
        "remoteModelId": None,
        "providerDisplayName": None,
        "modelDisplayName": None,
        "reasoningEffort": None,
    }

    async with session_factory() as session:
        session.add(
            LlmTaskSelection(
                task_kind="title_generation",
                provider_slug="missing-provider",
                remote_model_id="missing-model",
            )
        )
        await session.commit()

    path = "/api/v1/llm/task-selections/title_generation"
    assert (await client.delete(path)).status_code == 204
    assert (await client.delete(path)).status_code == 204
    async with session_factory() as session:
        assert await session.get(LlmTaskSelection, "title_generation") is None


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


@pytest.mark.asyncio
async def test_model_context_routes_update_reset_and_never_return_secrets(
    client,
) -> None:
    path = "/api/v1/llm/providers/openai/model-context/custom/model"
    unavailable = await client.get(path)
    assert unavailable.status_code == 200
    assert unavailable.json() == {
        "status": "unavailable",
        "provider_slug": "openai",
        "remote_model_id": "custom/model",
    }

    updated = await client.patch(
        path,
        json={
            "context_limit_tokens": 258_000,
            "compaction_threshold_tokens_override": 200_000,
        },
    )
    assert updated.status_code == 200
    assert updated.json()["effective_compaction_threshold_tokens"] == 200_000
    assert updated.json()["compaction_threshold_source"] == "override"
    assert "secret" not in updated.text.lower()

    reset = await client.patch(
        path,
        json={"compaction_threshold_tokens_override": None},
    )
    assert reset.status_code == 200
    assert reset.json()["effective_compaction_threshold_tokens"] == 232_200
    assert reset.json()["compaction_threshold_source"] == "default"


@pytest.mark.asyncio
async def test_model_context_route_accepts_the_postgresql_integer_maximum(
    client,
) -> None:
    response = await client.patch(
        "/api/v1/llm/providers/openai/model-context/integer-maximum",
        json={"context_limit_tokens": MAX_CONTEXT_LIMIT_TOKENS},
    )

    assert response.status_code == 200
    assert response.json()["context_limit_tokens"] == MAX_CONTEXT_LIMIT_TOKENS


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"context_limit_tokens": 1},
        {"context_limit_tokens": 0},
        {"context_limit_tokens": -1},
        {"context_limit_tokens": True},
        {"context_limit_tokens": MAX_CONTEXT_LIMIT_TOKENS + 1},
        {"compaction_threshold_tokens_override": 0},
        {"context_limit_tokens": 100, "compaction_threshold_tokens_override": 101},
    ],
)
async def test_model_context_routes_reject_invalid_updates(client, payload) -> None:
    response = await client.patch(
        "/api/v1/llm/providers/openai/model-context/invalid-model",
        json=payload,
    )
    assert response.status_code == 422
