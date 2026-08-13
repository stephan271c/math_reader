from __future__ import annotations

import httpx
import pytest
from sqlalchemy import select
from sqlalchemy.orm import undefer

from app.llm_registry.models import LlmProviderConnection, LlmProviderModel
from app.llm_registry.schemas import (
    ConnectionUpsert,
    ManualModelCreate,
    ManualModelUpdate,
)
from app.llm_registry.service import LlmRegistryService


@pytest.mark.asyncio
async def test_registry_replaces_one_secret_safe_provider_connection(
    session_factory,
) -> None:
    responses = iter(
        [
            {"data": [{"id": "shared"}, {"id": "only-a"}]},
            {"data": [{"id": "shared"}]},
        ]
    )

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=next(responses))

    async with (
        session_factory() as session,
        httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client,
    ):
        service = LlmRegistryService(session, client=client)
        provider = next(
            row for row in await service.list_providers() if row.slug == "openai"
        )
        first = await service.put_connection(
            provider.id,
            ConnectionUpsert(secret_json={"api_key": "secret-a"}),
        )
        assert "secret" not in repr(first).lower()
        assert not hasattr(first, "secret_json")

        first_catalog = await service.refresh_models(provider.id)
        assert {model.remote_model_id for model in first_catalog.models} == {
            "shared",
            "only-a",
        }
        stable_id = next(
            model.id
            for model in first_catalog.models
            if model.remote_model_id == "shared"
        )

        second = await service.put_connection(
            provider.id,
            ConnectionUpsert(secret_json={"api_key": "secret-b"}),
        )
        assert second.provider_id == first.provider_id
        refreshed = await service.refresh_models(provider.id)
        by_id = {model.remote_model_id: model for model in refreshed.models}
        assert by_id["shared"].available is True
        assert by_id["shared"].id == stable_id
        assert by_id["only-a"].available is False

    async with session_factory() as session:
        stored = (
            await session.scalars(
                select(LlmProviderConnection).options(
                    undefer(LlmProviderConnection.secret_json)
                )
            )
        ).all()
        assert len(stored) == 1
        assert stored[0].secret_json == {"api_key": "secret-b"}


@pytest.mark.asyncio
async def test_failed_discovery_retains_cached_catalog(session_factory) -> None:
    calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(200, json={"data": [{"id": "stable"}]})
        return httpx.Response(502, text="upstream included a secret")

    async with (
        session_factory() as session,
        httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client,
    ):
        service = LlmRegistryService(session, client=client)
        provider = next(
            row for row in await service.list_providers() if row.slug == "openai"
        )
        await service.put_connection(
            provider.id,
            ConnectionUpsert(secret_json={"api_key": "do-not-log"}),
        )
        await service.refresh_models(provider.id)
        with pytest.raises(Exception, match="cached catalog was retained") as captured:
            await service.refresh_models(provider.id)
        assert "do-not-log" not in repr(captured.value)
        catalog = await service.list_models(provider.id)
        assert [
            (model.remote_model_id, model.available) for model in catalog.models
        ] == [("stable", True)]


@pytest.mark.asyncio
async def test_openai_compatible_explicit_refresh_uses_connection_base_url(
    session_factory,
) -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json={
                "data": [
                    {
                        "id": "vision-model",
                        "name": "Vision Model",
                        "capabilities": {"vision": True},
                        "context_window": 128_000,
                        "max_output_tokens": 8_192,
                        "supported_parameters": ["tools"],
                    }
                ]
            },
        )

    async with (
        session_factory() as session,
        httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client,
    ):
        service = LlmRegistryService(session, client=client)
        provider = next(
            row
            for row in await service.list_providers()
            if row.slug == "openai-compatible"
        )
        await service.put_connection(
            provider.id,
            ConnectionUpsert(
                base_url_override="https://models.example.test/v1/",
                secret_json={"api_key": "compatible-secret"},
            ),
        )

        catalog = await service.try_models(provider.id)

        assert [request.url for request in requests] == [
            httpx.URL("https://models.example.test/v1/models")
        ]
        assert requests[0].headers["authorization"] == "Bearer compatible-secret"
        assert len(catalog.models) == 1
        model = catalog.models[0]
        assert model.display_name == "Vision Model"
        assert model.capability_hints == {
            "vision": True,
            "supported_parameters": ["tools"],
        }
        assert model.context_limit == 128_000
        assert model.output_limit == 8_192


@pytest.mark.asyncio
async def test_manual_catalog_survives_unavailable_compatible_discovery(
    session_factory,
) -> None:
    calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(404, text="models endpoint is unsupported")

    async with (
        session_factory() as session,
        httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client,
    ):
        service = LlmRegistryService(session, client=client)
        provider = next(
            row
            for row in await service.list_providers()
            if row.slug == "openai-compatible"
        )
        await service.put_connection(
            provider.id,
            ConnectionUpsert(
                base_url_override="https://manual.example.test/v1",
                secret_json={"api_key": "secret"},
            ),
        )
        assert calls == 0
        created = await service.create_manual_model(
            provider.id,
            ManualModelCreate(
                remote_model_id="private-model", display_name="Private Model"
            ),
        )
        updated = await service.update_manual_model(
            provider.id,
            created.id,
            ManualModelUpdate(display_name="Friendly Private Model"),
        )
        assert updated.display_name == "Friendly Private Model"
        assert updated.discovery_source == "manual"

        with pytest.raises(Exception, match="discovery is unavailable"):
            await service.try_models(provider.id)

        catalog = await service.list_models(provider.id)
        assert calls == 1
        assert [
            (model.remote_model_id, model.available) for model in catalog.models
        ] == [("private-model", True)]


@pytest.mark.asyncio
async def test_compatible_discovery_preserves_matching_manual_model_ownership(
    session_factory,
) -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"data": [{"id": "private-model", "name": "Remote Name"}]},
        )

    async with (
        session_factory() as session,
        httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client,
    ):
        service = LlmRegistryService(session, client=client)
        provider = next(
            row
            for row in await service.list_providers()
            if row.slug == "openai-compatible"
        )
        await service.put_connection(
            provider.id,
            ConnectionUpsert(
                base_url_override="https://manual.example.test/v1",
                secret_json={"api_key": "secret"},
            ),
        )
        manual = await service.create_manual_model(
            provider.id,
            ManualModelCreate(
                remote_model_id="private-model",
                display_name="User Name",
            ),
        )

        catalog = await service.try_models(provider.id)
        retained = catalog.models[0]
        assert retained.id == manual.id
        assert retained.display_name == "User Name"
        assert retained.discovery_source == "manual"

        updated = await service.update_manual_model(
            provider.id,
            retained.id,
            ManualModelUpdate(display_name="Updated User Name"),
        )
        assert updated.display_name == "Updated User Name"


@pytest.mark.asyncio
async def test_malformed_multi_item_refresh_retains_complete_previous_catalog(
    session_factory,
) -> None:
    responses = iter(
        [
            {"data": [{"id": "stable", "name": "Stable"}]},
            {
                "data": [
                    {"id": "replacement"},
                    {"id": "invalid", "name": "x" * 513},
                ]
            },
        ]
    )

    async with (
        session_factory() as session,
        httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda _request: httpx.Response(200, json=next(responses))
            )
        ) as client,
    ):
        service = LlmRegistryService(session, client=client)
        provider = next(
            row for row in await service.list_providers() if row.slug == "openai"
        )
        await service.put_connection(
            provider.id,
            ConnectionUpsert(secret_json={"api_key": "secret"}),
        )
        await service.refresh_models(provider.id)

        with pytest.raises(Exception, match="cached catalog was retained"):
            await service.refresh_models(provider.id)

        catalog = await service.list_models(provider.id)
        assert [
            (model.remote_model_id, model.available) for model in catalog.models
        ] == [("stable", True)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "invalid_catalog",
    [
        {"data": [{"id": "replacement"}, {"id": "nul\x00model"}]},
        {"data": [{"id": "model"}, {"id": "mo\x00del"}]},
    ],
    ids=["nul-identity", "nul-induced-durable-collision"],
)
async def test_nul_remote_identity_retains_complete_previous_catalog(
    session_factory,
    invalid_catalog,
) -> None:
    responses = iter(
        [
            {"data": [{"id": "stable", "name": "Stable"}]},
            invalid_catalog,
        ]
    )

    async with (
        session_factory() as session,
        httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda _request: httpx.Response(200, json=next(responses))
            )
        ) as client,
    ):
        service = LlmRegistryService(session, client=client)
        provider = next(
            row for row in await service.list_providers() if row.slug == "openai"
        )
        await service.put_connection(
            provider.id,
            ConnectionUpsert(secret_json={"api_key": "secret"}),
        )
        await service.refresh_models(provider.id)

        with pytest.raises(Exception, match="cached catalog was retained"):
            await service.refresh_models(provider.id)

        catalog = await service.list_models(provider.id)
        assert [
            (model.remote_model_id, model.available) for model in catalog.models
        ] == [("stable", True)]
        stored_ids = await session.scalars(
            select(LlmProviderModel.remote_model_id).where(
                LlmProviderModel.provider_id == provider.id
            )
        )
        assert list(stored_ids) == ["stable"]
