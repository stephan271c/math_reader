from __future__ import annotations

import asyncio
from collections import Counter
from dataclasses import replace
from datetime import date
from typing import Any

import httpx
import pytest
from sqlalchemy import event, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.exceptions import ConflictError, UnprocessableEntityError
from app.llm_registry.litellm_catalog import build_litellm_catalog_snapshot
from app.llm_registry.models import (
    LlmModelContextPreference,
    LlmProvider,
    LlmProviderConnection,
    LlmProviderModel,
    LlmTaskSelection,
)
from app.llm_registry.provider_catalog import ProviderDescriptor, provider_descriptor
from app.llm_registry.schemas import (
    ConnectionUpdate,
    ConnectionUpsert,
    ManualModelCreate,
)
from app.llm_registry.service import LlmRegistryService


_API_KEY = "catalog-test-secret"
_OPENAI_MODEL = "catalog-alpha"
_RESPONSES_MODEL = "catalog-beta"
_DEPRECATED_MODEL = "catalog-deprecated"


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
        lambda _request: httpx.Response(
            200,
            json={"data": [{"id": discovered_id, "name": "Private chat"}]},
        )
    )
    async with (
        session_factory() as session,
        httpx.AsyncClient(transport=transport) as discovery_client,
    ):
        service = LlmRegistryService(session, client=discovery_client)
        await service.put_connection("openai", ConnectionUpsert(api_key=_API_KEY))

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
            _RESPONSES_MODEL,
            discovered_id,
        }
        assert model_count == 0
        assert context_count == 0
        assert summary.catalog_model_count == 3
        assert summary.enabled_model_count == 0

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
    assert enabled_summary.catalog_model_count == 3
    assert enabled_summary.enabled_model_count == 1


@pytest.mark.asyncio
async def test_descriptor_policy_ignores_legacy_provider_capability_columns(
    session_factory,
) -> None:
    transport = httpx.MockTransport(
        lambda _request: httpx.Response(200, json={"data": [{"id": "observed"}]})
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
                discovery_source="manual",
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
async def test_connection_identity_changes_clear_account_discovery_overlay(
    session_factory,
) -> None:
    transport = httpx.MockTransport(
        lambda _request: httpx.Response(
            200,
            json={"data": [{"id": "account/observed-chat"}]},
        )
    )
    async with (
        session_factory() as session,
        httpx.AsyncClient(transport=transport) as discovery_client,
    ):
        service = LlmRegistryService(session, client=discovery_client)
        await service.put_connection("openai", ConnectionUpsert(api_key=_API_KEY))
        await service.refresh_models("openai")
        connection = await service.get_connection("openai")
        assert connection.discovery_overlay_json is not None

        await service.update_connection(
            "openai",
            ConnectionUpdate(base_url_override="https://other.example/v1"),
        )
        assert connection.discovery_overlay_json is None

        await service.refresh_models("openai")
        await service.update_connection("openai", ConnectionUpdate(enabled=False))
        assert connection.discovery_overlay_json is None

        await service.update_connection("openai", ConnectionUpdate(enabled=True))
        await service.refresh_models("openai")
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

    async def delayed_response(_request: httpx.Request) -> httpx.Response:
        request_started.set()
        await release_response.wait()
        return httpx.Response(200, json={"data": [{"id": "old/account-model"}]})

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
