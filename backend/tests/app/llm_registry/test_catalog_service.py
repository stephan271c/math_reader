from __future__ import annotations

import asyncio
from collections import Counter
from dataclasses import replace
from datetime import date
from typing import Any

import httpx
import openai
import pytest
from langchain_core.messages import HumanMessage
from sqlalchemy import event, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.chat.agent.chat_model import create_chat_model
from app.core.config import Settings
from app.core.exceptions import (
    ConflictError,
    NotFoundError,
    ServiceUnavailableError,
    UnprocessableEntityError,
)
from app.llm_registry.litellm_catalog import build_litellm_catalog_snapshot
from app.llm_registry.contracts import DiscoveredModel, ProviderModelRef
from app.llm_registry.discovery import OpenCodeDiscoveryAdapter
from app.llm_registry.discovery_overlay import (
    DiscoveredModelAdmission,
    DiscoveryObservation,
    encode_discovery_overlay,
)
from app.llm_registry.opencode_catalog import OpenCodeCatalog
from app.llm_registry.models import (
    LlmModelContextPreference,
    LlmProvider,
    LlmProviderConnection,
    LlmProviderModel,
    LlmTaskSelection,
)
from app.llm_registry.model_capabilities import (
    CapabilitySourceRef,
    build_model_capabilities,
    decode_model_capabilities,
    encode_model_capabilities,
)
from app.llm_registry.provider_catalog import ProviderDescriptor, provider_descriptor
from app.llm_registry.protocol_resolution import ProtocolResolutionError
from app.llm_registry.schemas import (
    ConnectionUpdate,
    ConnectionUpsert,
    ManualModelCreate,
)
from app.llm_registry.route_authority import LlmTaskRouter
from app.llm_registry.service import LlmRegistryService
from app.llm_registry.task_routing import LlmTaskKind


_API_KEY = "catalog-test-secret"
_OPENAI_MODEL = "catalog-alpha"
_RESPONSES_MODEL = "catalog-beta"
_DEPRECATED_MODEL = "catalog-deprecated"


def _opencode_catalog_payload() -> dict[str, object]:
    return {
        "opencode": {
            "id": "opencode",
            "npm": "@ai-sdk/openai-compatible",
            "models": {
                "muse-spark-1.2-contributor-free": {
                    "id": "muse-spark-1.2-contributor-free",
                    "provider": {"npm": "@ai-sdk/openai"},
                    "reasoning": True,
                    "reasoning_options": [
                        {
                            "type": "effort",
                            "values": ["minimal", "low", "medium", "high", "xhigh"],
                        }
                    ],
                },
                "zen-chat": {"id": "zen-chat"},
                "catalog-only": {"id": "catalog-only"},
                "unsupported-live": {
                    "id": "unsupported-live",
                    "provider": {"npm": "@ai-sdk/anthropic"},
                },
            },
        }
    }


def _discovery_and_chat_validation_response(
    request: httpx.Request,
    *,
    models: list[dict[str, str]],
) -> httpx.Response:
    if request.method == "GET" and request.url.path.endswith("/models"):
        return httpx.Response(200, json={"data": models})
    if request.method == "POST" and request.url.path.endswith("/chat/completions"):
        return httpx.Response(200, json={"choices": []})
    raise AssertionError(f"Unexpected provider request: {request.method} {request.url}")


@pytest.fixture(autouse=True)
def deterministic_catalog(monkeypatch: pytest.MonkeyPatch) -> None:
    snapshot = build_litellm_catalog_snapshot(
        {
            f"openai/{_OPENAI_MODEL}": {
                "litellm_provider": "openai",
                "mode": "chat",
                "max_output_tokens": 16_384,
                "input_cost_per_token": 0.000_001,
                "output_cost_per_token": 0.000_004,
                "supported_modalities": ["text", "image"],
                "supported_output_modalities": ["text"],
            },
            f"openai/{_RESPONSES_MODEL}": {
                "litellm_provider": "openai",
                "mode": "responses",
            },
            f"openai/{_DEPRECATED_MODEL}": {
                "litellm_provider": "openai",
                "mode": "chat",
                "deprecation_date": "2025-01-01",
            },
        },
        revision="litellm-test",
        as_of=date(2026, 1, 1),
    )
    monkeypatch.setattr(
        "app.llm_registry.service.litellm_catalog_snapshot", lambda: snapshot
    )


@pytest.mark.asyncio
async def test_disconnected_provider_lists_summary_but_hides_catalog(client) -> None:
    providers_response = await client.get("/api/v1/llm/providers")
    catalog_response = await client.get("/api/v1/llm/providers/openai/models")

    assert providers_response.status_code == 200
    openai = next(
        provider
        for provider in providers_response.json()
        if provider["slug"] == "openai"
    )
    assert openai["connected"] is False
    assert openai["catalog_model_count"] == 0
    assert openai["enabled_model_count"] == 0
    assert catalog_response.status_code == 200
    assert catalog_response.json() == {
        "models": [],
        "total": 0,
        "offset": 0,
        "limit": 50,
    }
    assert _OPENAI_MODEL not in catalog_response.text


@pytest.mark.asyncio
async def test_corrupt_provider_secret_does_not_break_aggregate_provider_browse(
    client,
    session_factory,
) -> None:
    async with session_factory() as session:
        session.add(
            LlmProviderConnection(
                provider_slug="openai",
                base_url_override=None,
                api_key_ciphertext="unreadable-secret-sentinel",
                enabled=True,
            )
        )
        await session.commit()

    response = await client.get("/api/v1/llm/providers")

    assert response.status_code == 200
    assert "unreadable-secret-sentinel" not in response.text
    providers = response.json()
    assert any(item["slug"] == "anthropic" for item in providers)
    openai = next(item for item in providers if item["slug"] == "openai")
    assert openai["connected"] is False
    assert openai["connection_enabled"] is False
    assert openai["catalog_model_count"] == 0


@pytest.mark.asyncio
async def test_invalid_provider_catalog_is_isolated_from_summaries_and_routes(
    client,
    session_factory,
) -> None:
    invalid_model_id = "invalid-cached-model"
    valid_capabilities = build_model_capabilities(
        supported_protocols=("chat_completions",),
        preferred_protocol="chat_completions",
        reasoning_control=None,
        sources=(CapabilitySourceRef("remote", "test"),),
    )
    invalid_capabilities: dict[str, object] = dict(
        encode_model_capabilities(valid_capabilities)
    )
    invalid_capabilities["sources"] = [{"kind": "removed_source", "revision": "legacy"}]

    async with session_factory() as session:
        service = LlmRegistryService(session)
        await service.put_connection("openai", ConnectionUpsert(api_key=_API_KEY))
        await service.enable_model("openai", _OPENAI_MODEL)
        await service.put_connection(
            "openai-compatible",
            ConnectionUpsert(
                api_key=_API_KEY,
                base_url_override="https://compatible.example/v1",
            ),
        )
        connection = await service.get_connection("openai-compatible")
        connection.discovery_overlay_json = {
            "schema_version": 1,
            "membership": [
                {"remote_model_id": invalid_model_id, "display_name": "Invalid model"}
            ],
            "capabilities": [
                {
                    "remote_model_id": invalid_model_id,
                    "capabilities": invalid_capabilities,
                }
            ],
            "unsupported_model_ids": [],
        }
        session.add(
            LlmProviderModel(
                provider_slug="openai-compatible",
                remote_model_id=invalid_model_id,
                display_name="Legacy cached model",
                api_protocol="chat_completions",
                capability_hints=encode_model_capabilities(valid_capabilities),
                discovery_source="remote",
                enabled=True,
            )
        )
        await session.commit()

    providers_response = await client.get("/api/v1/llm/providers")
    routes_response = await client.get("/api/v1/llm/route-options")

    assert providers_response.status_code == 200
    providers = providers_response.json()
    openai = next(item for item in providers if item["slug"] == "openai")
    invalid_provider = next(
        item for item in providers if item["slug"] == "openai-compatible"
    )
    assert openai["catalog_error"] is None
    assert invalid_provider["connected"] is True
    assert invalid_provider["catalog_model_count"] == 0
    assert invalid_provider["enabled_model_count"] == 0
    assert (
        invalid_provider["catalog_error"]
        == "Stored model discovery observation is invalid."
    )
    assert routes_response.status_code == 200
    assert [
        (model["provider_slug"], model["remote_model_id"])
        for model in routes_response.json()["models"]
    ] == [("openai", _OPENAI_MODEL)]


@pytest.mark.asyncio
async def test_put_replaces_unreadable_provider_secret_without_decrypting_it(
    client,
    session_factory,
) -> None:
    async with session_factory() as session:
        session.add(
            LlmProviderConnection(
                provider_slug="openai",
                base_url_override=None,
                api_key_ciphertext="unreadable-secret-sentinel",
                discovery_overlay_json={
                    "schema_version": 1,
                    "membership": [],
                    "capabilities": [],
                    "unsupported_model_ids": [],
                },
                enabled=True,
            )
        )
        await session.commit()

    response = await client.put(
        "/api/v1/llm/providers/openai/connection",
        json={"api_key": "replacement-secret"},
    )

    assert response.status_code == 200
    async with session_factory() as session:
        ciphertext = await session.scalar(
            select(LlmProviderConnection.api_key_ciphertext).where(
                LlmProviderConnection.provider_slug == "openai"
            )
        )
        connection = await session.get(LlmProviderConnection, "openai")
        assert ciphertext is not None
        assert connection is not None
        assert ciphertext != "unreadable-secret-sentinel"
        assert connection.discovery_overlay_json is None


@pytest.mark.asyncio
async def test_saving_key_reveals_closed_baseline_without_live_discovery(
    client,
) -> None:
    connected = await client.put(
        "/api/v1/llm/providers/openai/connection",
        json={"api_key": _API_KEY},
    )
    catalog_response = await client.get("/api/v1/llm/providers/openai/models")

    assert connected.status_code == 200
    assert catalog_response.status_code == 200
    catalog = catalog_response.json()
    assert catalog["total"] == 2
    by_id = {model["remote_model_id"]: model for model in catalog["models"]}
    projected = by_id[_OPENAI_MODEL]
    assert projected == {
        "remote_model_id": _OPENAI_MODEL,
        "display_name": _OPENAI_MODEL,
        "api_protocol": "chat_completions",
        "editable": False,
        "enabled": False,
        "available": True,
        "deprecated": False,
        "max_output_tokens": 16_384,
        "input_cost_per_token": 0.000_001,
        "output_cost_per_token": 0.000_004,
        "cache_read_input_cost_per_token": None,
        "cache_creation_input_cost_per_token": None,
        "cost_unit": "usd_per_token",
        "input_modalities": ["image", "text"],
        "output_modalities": ["text"],
        "catalog_source": "litellm",
        "catalog_revision": "litellm-test",
        "reasoning_control": None,
        "supported_protocols": ["chat_completions"],
        "preferred_protocol": "chat_completions",
        "context": projected["context"],
    }
    assert by_id[_RESPONSES_MODEL]["api_protocol"] == "responses"
    assert by_id[_RESPONSES_MODEL]["max_output_tokens"] is None
    assert by_id[_RESPONSES_MODEL]["input_cost_per_token"] is None
    assert by_id[_RESPONSES_MODEL]["output_cost_per_token"] is None
    assert _API_KEY not in connected.text
    assert _API_KEY not in catalog_response.text


@pytest.mark.asyncio
async def test_enable_disable_is_idempotent_and_preserves_credentials(
    client,
    session_factory,
) -> None:
    connection_path = "/api/v1/llm/providers/openai/connection"
    enable_path = f"/api/v1/llm/providers/openai/models/{_OPENAI_MODEL}/enable"
    await client.put(connection_path, json={"api_key": _API_KEY})
    async with session_factory() as session:
        original_ciphertext = await session.scalar(
            select(LlmProviderConnection.api_key_ciphertext).where(
                LlmProviderConnection.provider_slug == "openai"
            )
        )

    first = await client.put(enable_path)
    second = await client.put(enable_path)
    route_options = await client.get("/api/v1/llm/route-options")

    assert first.status_code == second.status_code == 200
    assert first.json()["enabled"] is True
    assert second.json() == first.json()
    assert [model["remote_model_id"] for model in route_options.json()["models"]] == [
        _OPENAI_MODEL
    ]
    async with session_factory() as session:
        assert (
            await session.scalar(
                select(func.count())
                .select_from(LlmProviderModel)
                .where(LlmProviderModel.provider_slug == "openai")
            )
            == 1
        )
        assert (
            await session.scalar(
                select(LlmProviderConnection.api_key_ciphertext).where(
                    LlmProviderConnection.provider_slug == "openai"
                )
            )
            == original_ciphertext
        )

    assert (await client.delete(enable_path)).status_code == 204
    assert (await client.delete(enable_path)).status_code == 204
    assert (await client.get("/api/v1/llm/route-options")).json() == {"models": []}
    async with session_factory() as session:
        model = await session.get(LlmProviderModel, ("openai", _OPENAI_MODEL))
        assert model is not None
        assert model.enabled is False
        assert (
            await session.scalar(
                select(LlmProviderConnection.api_key_ciphertext).where(
                    LlmProviderConnection.provider_slug == "openai"
                )
            )
            == original_ciphertext
        )


@pytest.mark.asyncio
async def test_enabling_legacy_baseline_row_repairs_bundled_responses_protocol(
    client,
    session_factory,
) -> None:
    await client.put(
        "/api/v1/llm/providers/openai/connection",
        json={"api_key": _API_KEY},
    )
    async with session_factory() as session:
        session.add(
            LlmProviderModel(
                provider_slug="openai",
                remote_model_id=_RESPONSES_MODEL,
                display_name=_RESPONSES_MODEL,
                api_protocol="chat_completions",
                capability_hints={
                    "schema_version": 1,
                    "reasoning_control": None,
                },
                discovery_source="remote",
                enabled=False,
            )
        )
        await session.commit()

    enabled = await client.put(
        f"/api/v1/llm/providers/openai/models/{_RESPONSES_MODEL}/enable"
    )

    assert enabled.status_code == 200
    assert enabled.json()["api_protocol"] == "responses"
    assert (await client.get("/api/v1/llm/route-options")).json()["models"][0][
        "api_protocol"
    ] == "responses"
    async with session_factory() as session:
        row = await session.get(LlmProviderModel, ("openai", _RESPONSES_MODEL))
        assert row is not None
        assert row.api_protocol == "responses"


@pytest.mark.asyncio
async def test_concurrent_first_enable_requests_converge_idempotently(
    session_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with session_factory() as setup_session:
        await LlmRegistryService(setup_session).put_connection(
            "openai", ConnectionUpsert(api_key=_API_KEY)
        )

    original_get = AsyncSession.get
    both_observed_missing = asyncio.Event()
    observed_sessions: set[int] = set()

    async def synchronized_get(
        session: AsyncSession,
        entity: object,
        ident: object,
        **kwargs: Any,
    ) -> Any:
        result = await original_get(session, entity, ident, **kwargs)  # type: ignore[arg-type]
        if (
            entity is LlmProviderModel
            and ident == ("openai", _OPENAI_MODEL)
            and result is None
            and id(session) not in observed_sessions
        ):
            observed_sessions.add(id(session))
            if len(observed_sessions) == 2:
                both_observed_missing.set()
            await both_observed_missing.wait()
        return result

    monkeypatch.setattr(AsyncSession, "get", synchronized_get)
    async with session_factory() as first_session, session_factory() as second_session:
        first, second = await asyncio.gather(
            LlmRegistryService(first_session).enable_model("openai", _OPENAI_MODEL),
            LlmRegistryService(second_session).enable_model("openai", _OPENAI_MODEL),
        )

    assert first.enabled is second.enabled is True
    async with session_factory() as session:
        assert (
            await session.scalar(
                select(func.count())
                .select_from(LlmProviderModel)
                .where(
                    LlmProviderModel.provider_slug == "openai",
                    LlmProviderModel.remote_model_id == _OPENAI_MODEL,
                )
            )
            == 1
        )


@pytest.mark.asyncio
async def test_deleting_connection_hides_route_but_retains_dormant_identity(
    client,
    session_factory,
) -> None:
    await client.put(
        "/api/v1/llm/providers/openai/connection",
        json={"api_key": _API_KEY},
    )
    await client.put(f"/api/v1/llm/providers/openai/models/{_OPENAI_MODEL}/enable")

    disabled = await client.patch(
        "/api/v1/llm/providers/openai/connection",
        json={"enabled": False},
    )
    assert disabled.status_code == 200
    assert (await client.get("/api/v1/llm/route-options")).json() == {"models": []}
    await client.patch(
        "/api/v1/llm/providers/openai/connection",
        json={"enabled": True},
    )
    assert [
        model["remote_model_id"]
        for model in (await client.get("/api/v1/llm/route-options")).json()["models"]
    ] == [_OPENAI_MODEL]

    assert (
        await client.delete("/api/v1/llm/providers/openai/connection")
    ).status_code == 204
    assert (await client.get("/api/v1/llm/route-options")).json() == {"models": []}
    assert (await client.get("/api/v1/llm/providers/openai/models")).json()[
        "models"
    ] == []
    async with session_factory() as session:
        model = await session.get(LlmProviderModel, ("openai", _OPENAI_MODEL))
        assert model is not None
        assert model.enabled is True


@pytest.mark.asyncio
async def test_selected_deprecated_model_is_warning_only_and_cannot_be_reselected(
    client,
    session_factory,
) -> None:
    await client.put(
        "/api/v1/llm/providers/openai/connection",
        json={"api_key": _API_KEY},
    )
    async with session_factory() as session:
        session.add(
            LlmProviderModel(
                provider_slug="openai",
                remote_model_id=_DEPRECATED_MODEL,
                display_name="Deprecated model",
                api_protocol="chat_completions",
                capability_hints={
                    "schema_version": 1,
                    "reasoning_control": None,
                },
                discovery_source="litellm",
                enabled=True,
            )
        )
        session.add(
            LlmTaskSelection(
                task_kind="agent_chat",
                provider_slug="openai",
                remote_model_id=_DEPRECATED_MODEL,
                reasoning_effort=None,
            )
        )
        await session.commit()

    catalog = await client.get("/api/v1/llm/providers/openai/models")
    deprecated = next(
        model
        for model in catalog.json()["models"]
        if model["remote_model_id"] == _DEPRECATED_MODEL
    )
    assert deprecated["enabled"] is True
    assert deprecated["deprecated"] is True
    assert deprecated["available"] is False
    assert (await client.get("/api/v1/llm/route-options")).json() == {"models": []}

    selection = await client.put(
        "/api/v1/llm/task-selections/agent_chat",
        json={
            "providerSlug": "openai",
            "remoteModelId": _DEPRECATED_MODEL,
            "reasoningEffort": None,
        },
    )
    assert selection.status_code == 409


@pytest.mark.asyncio
async def test_discovery_overlay_is_sparse_and_unknown_model_can_be_enabled(
    session_factory,
) -> None:
    discovered_id = "account/private-chat"
    transport = httpx.MockTransport(
        lambda request: _discovery_and_chat_validation_response(
            request,
            models=[
                {"id": _OPENAI_MODEL},
                {"id": discovered_id, "name": "Private chat"},
            ],
        )
    )
    async with (
        session_factory() as session,
        httpx.AsyncClient(transport=transport) as discovery_client,
    ):
        service = LlmRegistryService(session, client=discovery_client)
        await service.put_connection("openai", ConnectionUpsert(api_key=_API_KEY))
        pending_summary = next(
            item
            for item in await service.list_provider_summaries()
            if item.slug == "openai"
        )

        catalog = await service.refresh_models("openai")
        model_count = await session.scalar(
            select(func.count()).select_from(LlmProviderModel)
        )
        context_count = await session.scalar(
            select(func.count()).select_from(LlmModelContextPreference)
        )
        summary = next(
            item
            for item in await service.list_provider_summaries()
            if item.slug == "openai"
        )

        assert {model.remote_model_id for model in catalog.models} == {
            _OPENAI_MODEL,
            discovered_id,
        }
        ordered_ids = [model.remote_model_id for model in catalog.models]
        second_page = await service.list_models("openai", offset=1, limit=1)
        filtered = await service.list_models("openai", query="PRIVATE")
        assert [model.remote_model_id for model in second_page.models] == ordered_ids[
            1:2
        ]
        assert second_page.total == 2
        assert [model.remote_model_id for model in filtered.models] == [discovered_id]
        assert filtered.total == 1
        bundled_match = next(
            model for model in catalog.models if model.remote_model_id == _OPENAI_MODEL
        )
        assert bundled_match.max_output_tokens == 16_384
        assert bundled_match.input_modalities == ["image", "text"]
        assert model_count == 0
        assert context_count == 0
        assert pending_summary.catalog_refresh_required is True
        assert summary.catalog_model_count == 2
        assert summary.enabled_model_count == 0
        assert summary.catalog_refresh_required is False

    # The provider-scoped observation survives a service/session boundary while
    # still avoiding one durable row per discovered model.
    async with session_factory() as session:
        service = LlmRegistryService(session)
        enabled = await service.enable_model("openai", discovered_id)
        route_options = await service.list_route_options()
        context_count = await session.scalar(
            select(func.count()).select_from(LlmModelContextPreference)
        )
        enabled_summary = next(
            item
            for item in await service.list_provider_summaries()
            if item.slug == "openai"
        )

    assert enabled.enabled is True
    assert enabled.catalog_source == "discovery"
    assert enabled.max_output_tokens is None
    assert enabled.input_cost_per_token is None
    assert enabled.output_cost_per_token is None
    assert enabled.input_modalities is None
    assert enabled.output_modalities is None
    assert [model.remote_model_id for model in route_options.models] == [discovered_id]
    assert context_count == 0
    assert enabled_summary.catalog_model_count == 2
    assert enabled_summary.enabled_model_count == 1
    assert enabled_summary.catalog_refresh_required is False


@pytest.mark.asyncio
async def test_endpoint_priorities_sort_without_restricting_live_membership(
    session_factory,
) -> None:
    remote_model_ids = [
        "glm-4.5-air",
        "glm-4.7",
        "glm-5-turbo",
        "glm-5.3",
        "glm-5.3-flash",
        "glm-6",
    ]
    transport = httpx.MockTransport(
        lambda request: _discovery_and_chat_validation_response(
            request,
            models=[{"id": model_id} for model_id in remote_model_ids],
        )
    )
    async with (
        session_factory() as session,
        httpx.AsyncClient(transport=transport) as discovery_client,
    ):
        service = LlmRegistryService(session, client=discovery_client)
        await service.put_connection(
            "zai",
            ConnectionUpsert(
                api_key=_API_KEY,
                base_url_override="https://api.z.ai/api/coding/paas/v4",
            ),
        )

        catalog = await service.refresh_models("zai")
        first_page = await service.list_models("zai", limit=4)

    assert catalog.total == len(remote_model_ids)
    assert [model.remote_model_id for model in catalog.models] == [
        "glm-5-turbo",
        "glm-5.3",
        "glm-5.3-flash",
        "glm-4.5-air",
        "glm-4.7",
        "glm-6",
    ]
    assert [model.remote_model_id for model in first_page.models] == [
        "glm-5-turbo",
        "glm-5.3",
        "glm-5.3-flash",
        "glm-4.5-air",
    ]


@pytest.mark.asyncio
async def test_complete_empty_live_catalog_excludes_bundled_models_but_retains_state(
    session_factory,
) -> None:
    transport = httpx.MockTransport(
        lambda request: _discovery_and_chat_validation_response(request, models=[])
    )
    async with (
        session_factory() as session,
        httpx.AsyncClient(transport=transport) as discovery_client,
    ):
        service = LlmRegistryService(session, client=discovery_client)
        router = LlmTaskRouter(session)
        await service.put_connection("openai", ConnectionUpsert(api_key=_API_KEY))
        await service.enable_model("openai", _OPENAI_MODEL)
        session.add(
            LlmTaskSelection(
                task_kind=LlmTaskKind.AGENT_CHAT.value,
                provider_slug="openai",
                remote_model_id=_OPENAI_MODEL,
            )
        )
        session.add(
            LlmModelContextPreference(
                provider_slug="openai",
                remote_model_id=_OPENAI_MODEL,
                context_limit_tokens=32_000,
                compaction_threshold_tokens_override=24_000,
            )
        )
        await session.commit()

        catalog = await service.refresh_models("openai")
        routes = await service.list_route_options()
        summary = next(
            item
            for item in await service.list_provider_summaries()
            if item.slug == "openai"
        )
        selection = await router.get_task_selection(
            LlmTaskKind.AGENT_CHAT,
            settings=Settings(_env_file=None),
        )
        captured = await router.resolve_captured_reference(
            ProviderModelRef("openai", _OPENAI_MODEL),
            task_kind=LlmTaskKind.AGENT_CHAT,
            settings=Settings(_env_file=None),
            captured_api_protocol="chat_completions",
            captured_reasoning_control_kind=None,
        )
        with pytest.raises(NotFoundError, match="live provider catalog"):
            await service.enable_model("openai", _RESPONSES_MODEL)

        retained_model = await session.get(LlmProviderModel, ("openai", _OPENAI_MODEL))
        retained_selection = await session.get(
            LlmTaskSelection, LlmTaskKind.AGENT_CHAT.value
        )
        retained_context = await session.get(
            LlmModelContextPreference, ("openai", _OPENAI_MODEL)
        )

    assert catalog.models == []
    assert catalog.total == 0
    assert routes.models == []
    assert summary.catalog_model_count == 0
    assert summary.enabled_model_count == 0
    assert selection.configured is True
    assert selection.available is False
    assert retained_model is not None and retained_model.enabled is True
    assert retained_selection is not None
    assert retained_context is not None
    assert captured.remote_model_id == _OPENAI_MODEL
    assert captured.api_protocol == "chat_completions"


@pytest.mark.asyncio
async def test_opencode_discovery_joins_live_availability_to_external_protocols(
    session_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests: list[httpx.Request] = []
    live_model_ids = [
        "muse-spark-1.2-contributor-free",
        "zen-chat",
        "unsupported-live",
        "live-unknown",
    ]
    catalog_payload = _opencode_catalog_payload()

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.host == "models.dev":
            return httpx.Response(200, json=catalog_payload)
        if request.method == "GET":
            return httpx.Response(
                200,
                json={"data": [{"id": model_id} for model_id in live_model_ids]},
            )
        if request.url.path.endswith("/chat/completions"):
            return httpx.Response(
                200,
                json={"choices": [{"message": {"role": "assistant", "content": "OK"}}]},
            )
        raise AssertionError(f"Unexpected request: {request.method} {request.url}")

    adapter = OpenCodeDiscoveryAdapter(catalog=OpenCodeCatalog())
    monkeypatch.setattr(
        "app.llm_registry.service.discovery_adapter", lambda _slug: adapter
    )
    async with (
        session_factory() as session,
        httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client,
    ):
        service = LlmRegistryService(session, client=client)
        status = await service.put_connection(
            "opencode",
            ConnectionUpsert(
                api_key=_API_KEY,
                base_url_override="https://gateway.example/api/v1",
            ),
        )
        catalog = await service.refresh_models("opencode")
        muse = await service.enable_model("opencode", "muse-spark-1.2-contributor-free")
        chat = await service.enable_model("opencode", "zen-chat")
        unknown = await service.enable_model("opencode", "live-unknown")
        with pytest.raises(
            ConflictError,
            match="Current model capability metadata is unavailable",
        ):
            await service.enable_model("opencode", "unsupported-live")
        resolved_muse = await LlmTaskRouter(session).resolve_route(
            LlmTaskKind.AGENT_CHAT,
            settings=Settings(_env_file=None),
            route_ref=ProviderModelRef(
                provider_slug="opencode",
                remote_model_id="muse-spark-1.2-contributor-free",
            ),
        )
        route_options = await service.list_route_options()
        live_model_ids[:] = ["zen-chat"]
        catalog_payload["opencode"]["models"]["zen-chat"]["provider"] = {
            "npm": "@ai-sdk/anthropic"
        }
        unsupported_refresh = await service.refresh_models("opencode")
        unsupported_routes = await service.list_route_options()
        unsupported_zen = await session.get(
            LlmProviderModel,
            ("opencode", "zen-chat"),
        )
        unsupported_capability_hints = (
            None if unsupported_zen is None else dict(unsupported_zen.capability_hints)
        )
        catalog_payload["opencode"]["models"]["zen-chat"]["provider"] = {
            "npm": "@ai-sdk/openai"
        }
        refreshed = await service.refresh_models("opencode")
        refreshed_routes = await service.list_route_options()
        refreshed_summary = next(
            item
            for item in await service.list_provider_summaries()
            if item.slug == "opencode"
        )
        with pytest.raises(NotFoundError, match="live provider catalog"):
            await service.enable_model(
                "opencode",
                "muse-spark-1.2-contributor-free",
            )
        retained_muse = await session.get(
            LlmProviderModel,
            ("opencode", "muse-spark-1.2-contributor-free"),
        )

    assert status.configured is True
    assert status.base_url_override == "https://gateway.example/api/v1"
    assert {model.remote_model_id for model in catalog.models} == {
        "muse-spark-1.2-contributor-free",
        "zen-chat",
        "unsupported-live",
        "live-unknown",
    }
    unsupported = next(
        model for model in catalog.models if model.remote_model_id == "unsupported-live"
    )
    assert unsupported.available is True
    assert unsupported.api_protocol is None
    assert unsupported.preferred_protocol is None
    assert unsupported.supported_protocols == []
    assert unsupported.enabled is False
    assert muse.api_protocol == "responses"
    assert muse.supported_protocols == ["responses"]
    assert muse.preferred_protocol == "responses"
    assert muse.reasoning_control is not None
    assert muse.reasoning_control.kind == "effort"
    assert muse.reasoning_control.options == [
        "minimal",
        "low",
        "medium",
        "high",
        "xhigh",
    ]
    assert muse.reasoning_control.default == "medium"
    assert resolved_muse.base_url == "https://gateway.example/api/v1"
    assert resolved_muse.api_protocol == "responses"
    assert resolved_muse.reasoning_control_kind == "effort"
    assert resolved_muse.reasoning_effort == "medium"
    assert chat.api_protocol == "chat_completions"
    assert unknown.api_protocol == "chat_completions"
    assert {
        (model.provider_slug, model.remote_model_id, model.api_protocol)
        for model in route_options.models
    } == {
        ("opencode", "muse-spark-1.2-contributor-free", "responses"),
        ("opencode", "zen-chat", "chat_completions"),
        ("opencode", "live-unknown", "chat_completions"),
    }
    assert "catalog-only" not in {model.remote_model_id for model in catalog.models}
    assert [
        str(request.url)
        for request in requests
        if request.method == "GET" and request.url.host != "models.dev"
    ] == [
        "https://gateway.example/api/v1/models",
        "https://gateway.example/api/v1/models",
        "https://gateway.example/api/v1/models",
    ]
    assert [request for request in requests if request.method == "POST"] == []
    assert [model.remote_model_id for model in unsupported_refresh.models] == [
        "zen-chat"
    ]
    assert unsupported_refresh.models[0].api_protocol is None
    assert unsupported_routes.models == []
    assert unsupported_zen is not None
    assert unsupported_capability_hints == {
        "schema_version": 1,
        "reasoning_control": None,
    }
    assert [model.remote_model_id for model in refreshed.models] == ["zen-chat"]
    assert [
        (model.remote_model_id, model.api_protocol) for model in refreshed_routes.models
    ] == [("zen-chat", "responses")]
    assert refreshed_summary.catalog_model_count == 1
    assert refreshed_summary.enabled_model_count == 1
    assert retained_muse is not None
    assert retained_muse.enabled is True
    retained_capabilities = decode_model_capabilities(retained_muse.capability_hints)
    assert retained_muse.api_protocol == retained_capabilities.preferred_protocol
    assert retained_capabilities.reasoning_control is not None
    assert retained_capabilities.reasoning_control.options == (
        "minimal",
        "low",
        "medium",
        "high",
        "xhigh",
    )


@pytest.mark.asyncio
async def test_opencode_resolved_route_reaches_configured_responses_transport(
    session_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    configured_base_url = "https://gateway.example/api/v1"

    def discovery_handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "models.dev":
            return httpx.Response(200, json=_opencode_catalog_payload())
        if request.method == "GET" and request.url.path == "/api/v1/models":
            return httpx.Response(
                200,
                json={"data": [{"id": "muse-spark-1.2-contributor-free"}]},
            )
        raise AssertionError(
            f"Unexpected discovery request: {request.method} {request.url}"
        )

    adapter = OpenCodeDiscoveryAdapter(catalog=OpenCodeCatalog())
    monkeypatch.setattr(
        "app.llm_registry.service.discovery_adapter", lambda _slug: adapter
    )
    async with (
        session_factory() as session,
        httpx.AsyncClient(
            transport=httpx.MockTransport(discovery_handler)
        ) as discovery_client,
    ):
        service = LlmRegistryService(session, client=discovery_client)
        await service.put_connection(
            "opencode",
            ConnectionUpsert(
                api_key=_API_KEY,
                base_url_override=configured_base_url,
            ),
        )
        await service.refresh_models("opencode")
        await service.enable_model("opencode", "muse-spark-1.2-contributor-free")
        route = await LlmTaskRouter(session).resolve_route(
            LlmTaskKind.AGENT_CHAT,
            settings=Settings(_env_file=None),
            route_ref=ProviderModelRef(
                provider_slug="opencode",
                remote_model_id="muse-spark-1.2-contributor-free",
            ),
        )

    execution_requests: list[httpx.Request] = []

    def execution_handler(request: httpx.Request) -> httpx.Response:
        execution_requests.append(request)
        return httpx.Response(
            200,
            json={
                "id": "resp_custom_gateway",
                "object": "response",
                "status": "completed",
                "model": route.remote_model_id,
                "output": [],
                "usage": {
                    "input_tokens": 1,
                    "output_tokens": 0,
                    "total_tokens": 1,
                },
            },
        )

    real_sync_openai = openai.OpenAI
    real_async_openai = openai.AsyncOpenAI
    with httpx.Client(transport=httpx.MockTransport(execution_handler)) as sync_client:
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(execution_handler)
        ) as async_client:

            def build_sync_openai(**kwargs: Any) -> openai.OpenAI:
                kwargs["http_client"] = sync_client
                return real_sync_openai(**kwargs)

            def build_async_openai(**kwargs: Any) -> openai.AsyncOpenAI:
                kwargs["http_client"] = async_client
                return real_async_openai(**kwargs)

            with monkeypatch.context() as patch_context:
                patch_context.setattr(openai, "OpenAI", build_sync_openai)
                patch_context.setattr(openai, "AsyncOpenAI", build_async_openai)
                model = create_chat_model(
                    route=route,
                    settings=Settings(_env_file=None),
                )
                await model.ainvoke(
                    [HumanMessage(content="Use the configured route.")],
                    stream=False,
                )

    assert [str(request.url) for request in execution_requests] == [
        f"{configured_base_url}/responses"
    ]
    assert all(request.url.host != "opencode.ai" for request in execution_requests)


@pytest.mark.asyncio
async def test_opencode_refresh_publishes_membership_when_enrichment_fails(
    session_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    live_model_ids = ["zen-chat"]
    metadata_status = 200
    live_status = 200
    adapter = OpenCodeDiscoveryAdapter(catalog=OpenCodeCatalog())

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "models.dev":
            if metadata_status != 200:
                return httpx.Response(metadata_status)
            return httpx.Response(200, json=_opencode_catalog_payload())
        if live_status != 200:
            return httpx.Response(live_status)
        return httpx.Response(
            200,
            json={"data": [{"id": model_id} for model_id in live_model_ids]},
        )

    monkeypatch.setattr(
        "app.llm_registry.service.discovery_adapter", lambda _slug: adapter
    )
    async with (
        session_factory() as session,
        httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client,
    ):
        service = LlmRegistryService(session, client=client)
        await service.put_connection(
            "opencode",
            ConnectionUpsert(
                api_key=_API_KEY,
                base_url_override="https://gateway.example/api/v1",
            ),
        )
        await service.refresh_models("opencode")
        await service.enable_model("opencode", "zen-chat")
        connection = await service.get_connection("opencode")
        admitted_overlay = connection.discovery_overlay_json

        live_model_ids[:] = ["muse-spark-1.2-contributor-free"]
        metadata_status = 503
        adapter = OpenCodeDiscoveryAdapter(catalog=OpenCodeCatalog())
        replaced_without_metadata = await service.refresh_models("opencode")
        replaced_overlay = connection.discovery_overlay_json
        replaced_routes = await service.list_route_options()
        retained_model = await session.get(LlmProviderModel, ("opencode", "zen-chat"))
        assert replaced_overlay != admitted_overlay
        assert [
            model.remote_model_id for model in replaced_without_metadata.models
        ] == ["muse-spark-1.2-contributor-free"]
        assert replaced_routes.models == []
        assert retained_model is not None
        assert retained_model.enabled is True
        assert retained_model.api_protocol == "chat_completions"

        metadata_status = 200
        live_status = 503
        with pytest.raises(ServiceUnavailableError, match="catalog was retained"):
            await service.refresh_models("opencode")
        assert connection.discovery_overlay_json == replaced_overlay

        live_status = 200
        replaced = await service.refresh_models("opencode")
        replaced_routes = await service.list_route_options()

    assert [model.remote_model_id for model in replaced.models] == [
        "muse-spark-1.2-contributor-free"
    ]
    assert replaced_routes.models == []


@pytest.mark.asyncio
async def test_manual_connection_changes_revalidate_routes_before_publish(
    session_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    validations: list[tuple[str, str, str]] = []

    async def resolve_candidate_protocol(
        *, remote_model_id: str, base_url: str, api_key, **_kwargs: object
    ) -> str:
        secret = api_key.get_secret_value()
        validations.append((remote_model_id, base_url, secret))
        if "invalid" in base_url or secret == "invalid-key":
            raise ProtocolResolutionError("candidate route could not be verified")
        return (
            "responses" if base_url.endswith("/responses-api") else "chat_completions"
        )

    monkeypatch.setattr(
        "app.llm_registry.service.resolve_model_api_protocol",
        resolve_candidate_protocol,
    )
    async with session_factory() as session:
        service = LlmRegistryService(session)
        await service.put_connection(
            "openai-compatible",
            ConnectionUpsert(
                api_key="original-key",
                base_url_override="https://manual.example/chat-api",
            ),
        )
        await service.create_manual_model(
            "openai-compatible",
            ManualModelCreate(remote_model_id="manual-model"),
        )
        model = await session.get(
            LlmProviderModel, ("openai-compatible", "manual-model")
        )
        assert model is not None
        initial_capabilities = model.capability_hints
        initial_validation_count = len(validations)

        await service.update_connection(
            "openai-compatible",
            ConnectionUpdate(base_url_override="https://manual.example/chat-api/"),
        )
        connection = await service.get_connection("openai-compatible", with_secret=True)
        assert len(validations) == initial_validation_count
        assert model.capability_hints == initial_capabilities
        assert connection.base_url_override == "https://manual.example/chat-api/"

        await service.update_connection(
            "openai-compatible",
            ConnectionUpdate(base_url_override="https://manual.example/responses-api"),
        )
        assert model.api_protocol == "responses"
        assert connection.base_url_override == "https://manual.example/responses-api"

        await service.put_connection(
            "openai-compatible",
            ConnectionUpsert(
                api_key="replacement-key",
                base_url_override="https://manual.example/responses-api",
            ),
        )
        replacement_ciphertext = connection.api_key_ciphertext
        assert validations[-1] == (
            "manual-model",
            "https://manual.example/responses-api",
            "replacement-key",
        )

        with pytest.raises(
            UnprocessableEntityError, match="candidate route could not be verified"
        ):
            await service.update_connection(
                "openai-compatible",
                ConnectionUpdate(
                    base_url_override="https://invalid.example/responses-api"
                ),
            )
        assert connection.base_url_override == "https://manual.example/responses-api"
        assert model.api_protocol == "responses"

        with pytest.raises(
            UnprocessableEntityError, match="candidate route could not be verified"
        ):
            await service.put_connection(
                "openai-compatible",
                ConnectionUpsert(
                    api_key="invalid-key",
                    base_url_override="https://manual.example/responses-api",
                ),
            )
        assert connection.api_key_ciphertext == replacement_ciphertext
        assert connection.base_url_override == "https://manual.example/responses-api"
        assert model.api_protocol == "responses"


@pytest.mark.asyncio
async def test_manual_connection_recreation_revalidates_retained_models_atomically(
    session_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    failing_model: str | None = None

    async def resolve_candidate_protocol(
        *, remote_model_id: str, base_url: str, **_kwargs: object
    ) -> str:
        if remote_model_id == failing_model:
            raise ProtocolResolutionError("candidate route could not be verified")
        return (
            "responses" if base_url.endswith("/responses-api") else "chat_completions"
        )

    monkeypatch.setattr(
        "app.llm_registry.service.resolve_model_api_protocol",
        resolve_candidate_protocol,
    )
    async with session_factory() as session:
        service = LlmRegistryService(session)
        await service.put_connection(
            "openai-compatible",
            ConnectionUpsert(
                api_key="original-key",
                base_url_override="https://manual.example/chat-api",
            ),
        )
        for remote_model_id in ("model-a", "model-b"):
            await service.create_manual_model(
                "openai-compatible",
                ManualModelCreate(remote_model_id=remote_model_id),
            )
        await service.delete_connection("openai-compatible")

    async with session_factory() as session:
        service = LlmRegistryService(session)
        await service.put_connection(
            "openai-compatible",
            ConnectionUpsert(
                api_key="replacement-key",
                base_url_override="https://manual.example/responses-api",
            ),
        )
        models = list(
            await session.scalars(
                select(LlmProviderModel)
                .where(LlmProviderModel.provider_slug == "openai-compatible")
                .order_by(LlmProviderModel.remote_model_id)
            )
        )
        assert [model.api_protocol for model in models] == ["responses", "responses"]
        assert all(model.enabled for model in models)
        await service.delete_connection("openai-compatible")

    failing_model = "model-b"
    async with session_factory() as session:
        with pytest.raises(
            UnprocessableEntityError, match="candidate route could not be verified"
        ):
            await LlmRegistryService(session).put_connection(
                "openai-compatible",
                ConnectionUpsert(
                    api_key="third-key",
                    base_url_override="https://manual.example/chat-api",
                ),
            )
        connection = await session.get(LlmProviderConnection, "openai-compatible")
        models = list(
            await session.scalars(
                select(LlmProviderModel)
                .where(LlmProviderModel.provider_slug == "openai-compatible")
                .order_by(LlmProviderModel.remote_model_id)
            )
        )
        assert connection is None
        assert [model.api_protocol for model in models] == ["responses", "responses"]

    async with session_factory() as session:
        connection = await session.get(LlmProviderConnection, "openai-compatible")
        models = list(
            await session.scalars(
                select(LlmProviderModel)
                .where(LlmProviderModel.provider_slug == "openai-compatible")
                .order_by(LlmProviderModel.remote_model_id)
            )
        )
        assert connection is None
        assert [model.api_protocol for model in models] == ["responses", "responses"]


@pytest.mark.asyncio
async def test_reenabling_manual_model_revalidates_current_connection(
    session_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    validations: list[tuple[str, str]] = []

    async def resolve_candidate_protocol(
        *, base_url: str, api_key, **_kwargs: object
    ) -> str:
        validations.append((base_url, api_key.get_secret_value()))
        if "invalid" in base_url:
            raise ProtocolResolutionError("candidate route could not be verified")
        return (
            "responses" if base_url.endswith("/responses-api") else "chat_completions"
        )

    monkeypatch.setattr(
        "app.llm_registry.service.resolve_model_api_protocol",
        resolve_candidate_protocol,
    )
    async with session_factory() as session:
        service = LlmRegistryService(session)
        await service.put_connection(
            "openai-compatible",
            ConnectionUpsert(
                api_key=_API_KEY,
                base_url_override="https://manual.example/chat-api",
            ),
        )
        await service.create_manual_model(
            "openai-compatible",
            ManualModelCreate(remote_model_id="dormant-model"),
        )
        await service.disable_model("openai-compatible", "dormant-model")
        await service.update_connection(
            "openai-compatible",
            ConnectionUpdate(base_url_override="https://manual.example/responses-api"),
        )
        await service.put_connection(
            "openai-compatible",
            ConnectionUpsert(
                api_key="replacement-key",
                base_url_override="https://manual.example/responses-api",
            ),
        )

        dormant = await session.get(
            LlmProviderModel, ("openai-compatible", "dormant-model")
        )
        assert dormant is not None
        assert dormant.enabled is False
        assert dormant.api_protocol == "chat_completions"

        await service.enable_model("openai-compatible", "dormant-model")
        assert validations[-1] == (
            "https://manual.example/responses-api",
            "replacement-key",
        )
        assert dormant.enabled is True
        assert dormant.api_protocol == "responses"

        await service.disable_model("openai-compatible", "dormant-model")
        await service.update_connection(
            "openai-compatible",
            ConnectionUpdate(base_url_override="https://invalid.example/v1"),
        )
        with pytest.raises(
            UnprocessableEntityError, match="candidate route could not be verified"
        ):
            await service.enable_model("openai-compatible", "dormant-model")
        assert dormant.enabled is False
        assert dormant.api_protocol == "responses"


@pytest.mark.asyncio
async def test_descriptor_policy_ignores_legacy_provider_capability_columns(
    session_factory,
) -> None:
    transport = httpx.MockTransport(
        lambda request: _discovery_and_chat_validation_response(
            request,
            models=[{"id": "observed"}],
        )
    )
    async with (
        session_factory() as session,
        httpx.AsyncClient(transport=transport) as discovery_client,
    ):
        openai = await session.get(LlmProvider, "openai")
        compatible = await session.get(LlmProvider, "openai-compatible")
        assert openai is not None and compatible is not None
        openai.discovery_capability = "manual"
        compatible.discovery_capability = "remote"
        await session.commit()

        service = LlmRegistryService(session, client=discovery_client)
        await service.put_connection("openai", ConnectionUpsert(api_key=_API_KEY))
        discovered = await service.refresh_models("openai")
        await service.put_connection(
            "openai-compatible",
            ConnectionUpsert(
                api_key=_API_KEY,
                base_url_override="https://compatible.example/v1",
            ),
        )
        manual = await service.create_manual_model(
            "openai-compatible",
            ManualModelCreate(remote_model_id="manual/model"),
        )

    assert "observed" in {model.remote_model_id for model in discovered.models}
    assert manual.remote_model_id == "manual/model"


@pytest.mark.asyncio
async def test_manual_summary_counts_the_same_overlay_identities_as_catalog(
    session_factory,
) -> None:
    observed = DiscoveredModel("observed/manual-compatible", "Observed")
    capabilities = build_model_capabilities(
        supported_protocols=("chat_completions",),
        preferred_protocol="chat_completions",
        reasoning_control=None,
        sources=(CapabilitySourceRef("remote", "test"),),
    )
    async with session_factory() as session:
        service = LlmRegistryService(session)
        await service.put_connection(
            "openai-compatible",
            ConnectionUpsert(
                api_key=_API_KEY,
                base_url_override="https://compatible.example/v1",
            ),
        )
        connection = await service.get_connection("openai-compatible")
        connection.discovery_overlay_json = encode_discovery_overlay(
            DiscoveryObservation(
                membership=(observed,),
                capabilities=(DiscoveredModelAdmission(observed, capabilities),),
            )
        )
        await session.commit()

        catalog = await service.list_models("openai-compatible")
        summaries = await service.list_provider_summaries()

    summary = next(item for item in summaries if item.slug == "openai-compatible")
    assert catalog.total == 1
    assert summary.catalog_model_count == catalog.total


@pytest.mark.asyncio
async def test_descriptor_capability_changes_govern_admission(
    session_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with session_factory() as session:
        service = LlmRegistryService(session)
        await service.put_connection("openai", ConnectionUpsert(api_key=_API_KEY))
        await service.put_connection(
            "openai-compatible",
            ConnectionUpsert(
                api_key=_API_KEY,
                base_url_override="https://compatible.example/v1",
            ),
        )
        original_descriptor = provider_descriptor

        def changed_descriptor(provider_slug: str) -> ProviderDescriptor:
            descriptor = original_descriptor(provider_slug)
            if provider_slug == "openai":
                return replace(descriptor, supports_live_discovery=False)
            if provider_slug == "openai-compatible":
                return replace(descriptor, supports_manual_models=False)
            return descriptor

        monkeypatch.setattr(
            "app.llm_registry.service.provider_descriptor", changed_descriptor
        )

        with pytest.raises(UnprocessableEntityError, match="model discovery"):
            await service.refresh_models("openai")
        with pytest.raises(UnprocessableEntityError, match="manual model"):
            await service.create_manual_model(
                "openai-compatible",
                ManualModelCreate(remote_model_id="manual/rejected"),
            )

        openai = await session.get(LlmProvider, "openai")
        compatible = await session.get(LlmProvider, "openai-compatible")
        assert openai is not None and openai.discovery_capability == "remote"
        assert compatible is not None and compatible.discovery_capability == "manual"


@pytest.mark.asyncio
async def test_route_options_bulk_reads_and_opens_each_provider_secret_once(
    session_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with session_factory() as session:
        setup = LlmRegistryService(session)
        await setup.put_connection("openai", ConnectionUpsert(api_key=_API_KEY))
        await setup.put_connection("openrouter", ConnectionUpsert(api_key=_API_KEY))
        bulk_snapshot = build_litellm_catalog_snapshot(
            {
                f"{provider_slug}/bulk-{index}": {
                    "litellm_provider": provider_slug,
                    "mode": "chat",
                }
                for provider_slug in ("openai", "openrouter")
                for index in range(10)
            },
            revision="bulk-test",
        )
        monkeypatch.setattr(
            "app.llm_registry.service.litellm_catalog_snapshot",
            lambda: bulk_snapshot,
        )
        models = [
            LlmProviderModel(
                provider_slug=provider_slug,
                remote_model_id=f"bulk-{index}",
                display_name=f"Model {index:02d}",
                api_protocol="chat_completions",
                capability_hints={
                    "schema_version": 1,
                    "reasoning_control": None,
                },
                discovery_source="litellm",
                enabled=True,
            )
            for provider_slug in ("openai", "openrouter")
            for index in range(10)
        ]
        session.add(models[0])
        await session.commit()

        service = LlmRegistryService(session)
        opened: list[str] = []
        original_open = service._open_connection_secret

        def count_open(connection: LlmProviderConnection):
            opened.append(connection.provider_slug)
            return original_open(connection)

        monkeypatch.setattr(service, "_open_connection_secret", count_open)
        assert session.bind is not None
        engine = session.bind.sync_engine

        async def measured_route_options():
            selects: list[str] = []

            def capture_sql(_conn, _cursor, statement, _parameters, _context, _many):
                if statement.lstrip().lower().startswith("select"):
                    selects.append(statement)

            opened.clear()
            event.listen(engine, "before_cursor_execute", capture_sql)
            try:
                options = await service.list_route_options()
            finally:
                event.remove(engine, "before_cursor_execute", capture_sql)
            return len(selects), Counter(opened), options

        single_selects, single_opens, single_options = await measured_route_options()
        session.add_all(models[1:])
        await session.commit()
        expanded_selects, expanded_opens, route_options = await measured_route_options()

    assert single_selects == expanded_selects == 3
    assert single_opens == {"openai": 1}
    assert expanded_opens == {"openai": 1, "openrouter": 1}
    assert len(single_options.models) == 1
    assert len(route_options.models) == 20
    assert route_options.models == sorted(
        route_options.models,
        key=lambda item: (
            item.provider_display_name.casefold(),
            item.model_display_name.casefold(),
            item.remote_model_id,
        ),
    )


@pytest.mark.asyncio
async def test_connection_identity_changes_clear_but_disable_retains_live_observation(
    session_factory,
) -> None:
    discovery_status = {"value": 200}

    def discovery_response(request: httpx.Request) -> httpx.Response:
        if discovery_status["value"] != 200:
            return httpx.Response(discovery_status["value"])
        return _discovery_and_chat_validation_response(
            request,
            models=[{"id": "account/observed-chat"}],
        )

    transport = httpx.MockTransport(discovery_response)
    async with (
        session_factory() as session,
        httpx.AsyncClient(transport=transport) as discovery_client,
    ):
        service = LlmRegistryService(session, client=discovery_client)
        await service.put_connection("openai", ConnectionUpsert(api_key=_API_KEY))
        await service.refresh_models("openai")
        await service.enable_model("openai", "account/observed-chat")
        connection = await service.get_connection("openai")
        model = await session.get(
            LlmProviderModel,
            ("openai", "account/observed-chat"),
        )
        assert model is not None
        assert connection.discovery_overlay_json is not None
        retained_overlay = connection.discovery_overlay_json
        retained_capabilities = model.capability_hints

        await service.update_connection(
            "openai",
            ConnectionUpdate(base_url_override="https://api.openai.com/v1/"),
        )
        assert connection.base_url_override == "https://api.openai.com/v1/"
        assert connection.discovery_overlay_json == retained_overlay
        assert model.capability_hints == retained_capabilities

        await service.update_connection(
            "openai",
            ConnectionUpdate(base_url_override="https://other.example/v1"),
        )
        assert connection.discovery_overlay_json is None

        await service.refresh_models("openai")
        retained_overlay = connection.discovery_overlay_json
        assert retained_overlay is not None
        await service.update_connection(
            "openai",
            ConnectionUpdate(base_url_override="https://other.example/v1"),
        )
        assert connection.discovery_overlay_json == retained_overlay
        await service.put_connection(
            "openai",
            ConnectionUpsert(
                api_key=_API_KEY,
                base_url_override="https://other.example/v1",
            ),
        )
        assert connection.discovery_overlay_json is None
        await service.update_connection("openai", ConnectionUpdate(enabled=False))
        assert connection.discovery_overlay_json is None
        assert (await service.list_models("openai")).models == []

        await service.update_connection("openai", ConnectionUpdate(enabled=True))
        assert connection.discovery_overlay_json is None
        assert "account/observed-chat" not in [
            model.remote_model_id
            for model in (await service.list_models("openai")).models
        ]
        discovery_status["value"] = 503
        with pytest.raises(ServiceUnavailableError, match="catalog was retained"):
            await service.refresh_models("openai")
        assert connection.discovery_overlay_json is None

        discovery_status["value"] = 200
        await service.put_connection("openai", ConnectionUpsert(api_key="replacement"))
        assert connection.discovery_overlay_json is None

        await service.refresh_models("openai")
        await service.delete_connection("openai")
        assert connection.discovery_overlay_json is None


@pytest.mark.asyncio
async def test_discovery_publish_is_fenced_against_concurrent_key_replacement(
    session_factory,
) -> None:
    request_started = asyncio.Event()
    release_response = asyncio.Event()

    async def delayed_response(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path.endswith("/models"):
            request_started.set()
            await release_response.wait()
            return httpx.Response(
                200,
                json={"data": [{"id": "old/account-model"}]},
            )
        return _discovery_and_chat_validation_response(
            request,
            models=[{"id": "old/account-model"}],
        )

    async with session_factory() as setup_session:
        await LlmRegistryService(setup_session).put_connection(
            "openai", ConnectionUpsert(api_key="old-account-key")
        )

    async with (
        session_factory() as discovery_session,
        httpx.AsyncClient(transport=httpx.MockTransport(delayed_response)) as client,
    ):
        discovery = asyncio.create_task(
            LlmRegistryService(discovery_session, client=client).refresh_models(
                "openai"
            )
        )
        await request_started.wait()
        async with session_factory() as replacement_session:
            await LlmRegistryService(replacement_session).put_connection(
                "openai", ConnectionUpsert(api_key="new-account-key")
            )
        release_response.set()
        with pytest.raises(
            ConflictError, match="connection changed during model discovery"
        ):
            await discovery

    async with session_factory() as session:
        connection = await LlmRegistryService(session).get_connection("openai")
        assert connection.discovery_overlay_json is None


@pytest.mark.asyncio
async def test_discovery_publish_accepts_concurrent_trailing_slash_edit(
    session_factory,
) -> None:
    request_started = asyncio.Event()
    release_response = asyncio.Event()

    async def delayed_response(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path.endswith("/models"):
            request_started.set()
            await release_response.wait()
            return httpx.Response(200, json={"data": [{"id": "account/model"}]})
        return _discovery_and_chat_validation_response(
            request,
            models=[{"id": "account/model"}],
        )

    async with session_factory() as setup_session:
        await LlmRegistryService(setup_session).put_connection(
            "openai",
            ConnectionUpsert(
                api_key="account-key",
                base_url_override="https://provider.example/v1",
            ),
        )

    async with (
        session_factory() as discovery_session,
        httpx.AsyncClient(transport=httpx.MockTransport(delayed_response)) as client,
    ):
        discovery = asyncio.create_task(
            LlmRegistryService(discovery_session, client=client).refresh_models(
                "openai"
            )
        )
        await request_started.wait()
        async with session_factory() as update_session:
            await LlmRegistryService(update_session).update_connection(
                "openai",
                ConnectionUpdate(
                    base_url_override="https://provider.example/v1/",
                ),
            )
        release_response.set()
        refreshed = await discovery

    assert any(model.remote_model_id == "account/model" for model in refreshed.models)
    async with session_factory() as session:
        connection = await LlmRegistryService(session).get_connection("openai")
        assert connection.base_url_override == "https://provider.example/v1/"
        assert connection.discovery_overlay_json is not None


def test_catalog_openapi_is_closed_and_secret_free(openapi_schema: dict) -> None:
    schemas = openapi_schema["components"]["schemas"]
    assert set(schemas["CatalogRead"]["properties"]) == {
        "models",
        "total",
        "offset",
        "limit",
    }
    assert set(schemas["RouteOptionsRead"]["properties"]) == {"models"}
    assert set(schemas["RouteOptionRead"]["properties"]) == {
        "provider_slug",
        "provider_display_name",
        "remote_model_id",
        "model_display_name",
        "api_protocol",
        "supported_protocols",
        "preferred_protocol",
        "reasoning_control",
    }
    for schema_name in (
        "CatalogRead",
        "ModelRead",
        "ProviderSummaryRead",
        "RouteOptionRead",
        "RouteOptionsRead",
    ):
        assert "api_key" not in str(schemas[schema_name]).lower()
