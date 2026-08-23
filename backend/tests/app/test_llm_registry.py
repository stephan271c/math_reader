from __future__ import annotations

import asyncio
import httpx
import pytest
from sqlalchemy import event as sa_event, select
from sqlalchemy.ext.asyncio import AsyncEngine
from sqlalchemy.orm import undefer

from app.core.config import get_settings
from app.core.exceptions import ConflictError
from app.llm_registry.models import (
    LlmProvider,
    LlmProviderConnection,
    LlmProviderModel,
)
from app.llm_registry.schemas import (
    ConnectionUpdate,
    ConnectionUpsert,
    ManualModelCreate,
    ManualModelUpdate,
)
from app.llm_registry.service import LlmRegistryService
from app.llm_registry.secret_store import EncryptedApiKey, LlmApiKeySecretStore
from app.llm_registry.task_routing import LlmRouteRef, LlmTaskKind


@pytest.mark.asyncio
async def test_registry_replaces_one_secret_safe_provider_connection(
    session_factory,
) -> None:
    responses = iter(
        [
            {"data": [{"id": "shared"}, {"id": "only-a"}]},
            {"data": [{"id": "shared"}]},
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
            ConnectionUpsert(api_key="secret-a"),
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
            ConnectionUpsert(api_key="secret-b"),
        )
        assert second.provider_id == first.provider_id
        refreshed = await service.refresh_models(provider.id)
        by_id = {model.remote_model_id: model for model in refreshed.models}
        assert by_id["shared"].available is True
        assert by_id["shared"].id == stable_id
        assert by_id["only-a"].available is False

        await service.update_connection(
            provider.id,
            ConnectionUpdate(base_url_override="https://new-route.example.test/v1"),
        )
        retired = await service.list_models(provider.id)
        assert retired.models
        assert all(not model.available for model in retired.models)
        with pytest.raises(Exception, match="disabled or unavailable"):
            await service.resolve_route(
                LlmTaskKind.AGENT_CHAT,
                settings=get_settings(),
                route_ref=LlmRouteRef(model_id=stable_id),
            )
        admitted_before_refresh = await service.resolve_admitted_model(
            model_id=stable_id
        )
        assert admitted_before_refresh.base_url == "https://api.openai.com/v1"
        assert admitted_before_refresh.api_key == "secret-b"

        revised = await service.refresh_models(provider.id)
        current = next(
            model
            for model in revised.models
            if model.remote_model_id == "shared" and model.available
        )
        assert current.id != stable_id
        admitted = await service.resolve_admitted_model(model_id=stable_id)
        assert admitted.base_url == "https://api.openai.com/v1"
        assert admitted.api_key == "secret-b"

    async with session_factory() as session:
        stored = (
            await session.scalars(
                select(LlmProviderConnection).options(
                    undefer(LlmProviderConnection.api_key_ciphertext)
                )
            )
        ).all()
        assert len(stored) == 1
        ciphertext = stored[0].api_key_ciphertext
        assert ciphertext.startswith("fernet:v1:")
        assert "secret-a" not in ciphertext
        assert "secret-b" not in ciphertext
        decrypted = LlmApiKeySecretStore(get_settings().llm_secret_encryption_key).open(
            EncryptedApiKey(ciphertext)
        )
        assert decrypted.get_secret_value() == "secret-b"
        assert "secret-b" not in repr(decrypted)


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
            ConnectionUpsert(api_key="do-not-log"),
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
                api_key="compatible-secret",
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
        assert not hasattr(model, "capability_hints")
        stored_model = await session.get(LlmProviderModel, model.id)
        assert stored_model is not None
        assert stored_model.capability_hints == {
            "vision": True,
            "supported_parameters": ["tools"],
        }
        assert stored_model.context_limit == 128_000
        assert stored_model.output_limit == 8_192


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
                api_key="secret",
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
        assert updated.editable is True

        with pytest.raises(Exception, match="discovery is unavailable"):
            await service.try_models(provider.id)

        catalog = await service.list_models(provider.id)
        assert calls == 1
        assert [
            (model.remote_model_id, model.available) for model in catalog.models
        ] == [("private-model", True)]


@pytest.mark.asyncio
async def test_concurrent_manual_admission_has_one_durable_route_identity(
    session_factory,
) -> None:
    async with session_factory() as setup_session:
        setup_service = LlmRegistryService(setup_session)
        provider = next(
            row
            for row in await setup_service.list_providers()
            if row.slug == "openai-compatible"
        )
        await setup_service.put_connection(
            provider.id,
            ConnectionUpsert(
                base_url_override="https://race.example.test/v1",
                api_key="secret",
            ),
        )

    async def admit() -> object:
        async with session_factory() as session:
            return await LlmRegistryService(session).create_manual_model(
                provider.id,
                ManualModelCreate(remote_model_id="race-model"),
            )

    results = await asyncio.gather(admit(), admit(), return_exceptions=True)

    assert sum(not isinstance(result, BaseException) for result in results) == 1
    assert sum(isinstance(result, ConflictError) for result in results) == 1
    async with session_factory() as verification_session:
        rows = (
            await verification_session.scalars(
                select(LlmProviderModel).where(
                    LlmProviderModel.provider_id == provider.id,
                    LlmProviderModel.remote_model_id == "race-model",
                    LlmProviderModel.available.is_(True),
                )
            )
        ).all()
    assert len(rows) == 1
    assert len(rows[0].route_fingerprint) == 64


@pytest.mark.asyncio
async def test_endpoint_rotation_serializes_stale_manual_admission(
    session_factory,
) -> None:
    async with session_factory() as setup_session:
        setup_service = LlmRegistryService(setup_session)
        provider = next(
            row
            for row in await setup_service.list_providers()
            if row.slug == "openai-compatible"
        )
        await setup_service.put_connection(
            provider.id,
            ConnectionUpsert(
                base_url_override="https://old.example.test/v1",
                api_key="old-secret",
            ),
        )
        engine = setup_session.bind
    assert isinstance(engine, AsyncEngine)

    rotation_locked = asyncio.Event()
    release_rotation = asyncio.Event()
    admission_attempted = asyncio.Event()

    async with session_factory() as rotation_session:
        rotation_service = LlmRegistryService(rotation_session)
        original_provider = rotation_service._provider

        async def pause_after_provider_lock(provider_id):
            rotation_locked.set()
            await release_rotation.wait()
            return await original_provider(provider_id)

        rotation_service._provider = pause_after_provider_lock  # type: ignore[method-assign]
        rotation = asyncio.create_task(
            rotation_service.put_connection(
                provider.id,
                ConnectionUpsert(
                    base_url_override="https://new.example.test/v1",
                    api_key="new-secret",
                ),
            )
        )
        await asyncio.wait_for(rotation_locked.wait(), timeout=2)

        loop = asyncio.get_running_loop()

        def observe_admission(
            _connection,
            _cursor,
            statement,
            _parameters,
            _context,
            _executemany,
        ) -> None:
            if statement.lstrip().upper().startswith("UPDATE LLM_PROVIDERS"):
                loop.call_soon_threadsafe(admission_attempted.set)

        sa_event.listen(engine.sync_engine, "before_cursor_execute", observe_admission)

        async def admit() -> object:
            async with session_factory() as session:
                return await LlmRegistryService(session).create_manual_model(
                    provider.id,
                    ManualModelCreate(remote_model_id="serialized-model"),
                )

        admission = asyncio.create_task(admit())
        try:
            await asyncio.wait_for(admission_attempted.wait(), timeout=2)
            assert not admission.done()
            release_rotation.set()
            await rotation
            admitted = await admission
        finally:
            release_rotation.set()
            sa_event.remove(
                engine.sync_engine, "before_cursor_execute", observe_admission
            )
            if not rotation.done():
                rotation.cancel()
            if not admission.done():
                admission.cancel()

    async with session_factory() as verification_session:
        stored = await verification_session.get(LlmProviderModel, admitted.id)
        provider_row = await verification_session.get(LlmProvider, provider.id)
        assert stored is not None
        assert provider_row is not None
        assert stored.base_url == "https://new.example.test/v1"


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
                api_key="secret",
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
        assert retained.editable is True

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
            ConnectionUpsert(api_key="secret"),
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
            ConnectionUpsert(api_key="secret"),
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
