from __future__ import annotations

from datetime import date

import httpx
import pytest

from app.core.config import Settings
from app.core.exceptions import ConflictError, UnprocessableEntityError
from app.llm_registry.contracts import ApiProtocol, DiscoveredModel, ProviderModelRef
from app.llm_registry.discovery_overlay import (
    DiscoveryObservation,
    encode_discovery_overlay,
)
from app.llm_registry.litellm_catalog import build_litellm_catalog_snapshot
from app.llm_registry.models import (
    LlmModelContextPreference,
    LlmProviderModel,
    LlmTaskSelection,
)
from app.llm_registry.model_capabilities import (
    CapabilitySourceRef,
    connection_capability_identity,
    encode_model_capabilities,
    manual_capability_source_revision,
    protocol_capability_fact,
)
from app.llm_registry.opencode_catalog import project_opencode_catalog
from app.llm_registry.provider_catalog import durable_effective_base_url
from app.llm_registry.schemas import (
    ConnectionUpdate,
    ConnectionUpsert,
    ManualModelCreate,
    ModelContextUpdate,
    TaskSelectionUpdate,
)
from app.llm_registry.model_context import ResolvedModelContext
from app.llm_registry.route_authority import LlmTaskRouter
from app.llm_registry.service import LlmRegistryService
from app.llm_registry.task_routing import LlmTaskKind


@pytest.fixture(autouse=True)
def deterministic_manual_protocol(monkeypatch: pytest.MonkeyPatch) -> None:
    async def resolve_chat_protocol(**_kwargs: object) -> str:
        return "chat_completions"

    monkeypatch.setattr(
        "app.llm_registry.service.resolve_model_api_protocol",
        resolve_chat_protocol,
    )


def _chat_environment(**overrides) -> Settings:
    values = {
        "llm_model": "environment-model",
        "llm_api_key": "environment-secret",
        "llm_provider": "openai",
        "llm_base_url": "https://environment.example/v1",
    }
    values.update(overrides)
    return Settings(_env_file=None, **values)


def _extraction_environment(**overrides) -> Settings:
    values = {
        "app_extraction_llm_model": "environment-extraction-model",
        "app_extraction_llm_api_key": "environment-secret",
        "app_extraction_llm_provider": "openai-compatible",
        "app_extraction_llm_base_url": "https://environment.example/v1",
    }
    values.update(overrides)
    return Settings(_env_file=None, **values)


def _force_responses_capability(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "app.llm_registry.route_authority.bundled_capability_fact",
        lambda **_kwargs: protocol_capability_fact(
            protocol="responses",
            source=CapabilitySourceRef("litellm", "test-responses"),
        ),
    )


async def _manual_capability_hints(
    service: LlmRegistryService,
    model_ref: ProviderModelRef,
    *,
    protocol: ApiProtocol,
) -> dict[str, object]:
    connection = await service.get_connection(
        model_ref.provider_slug,
        with_secret=True,
    )
    effective_base_url = durable_effective_base_url(
        model_ref.provider_slug,
        connection.base_url_override,
    )
    assert effective_base_url is not None
    connection_identity = connection_capability_identity(
        provider_slug=model_ref.provider_slug,
        effective_base_url=effective_base_url,
        credential_ciphertext=connection.api_key_ciphertext,
    )
    return encode_model_capabilities(
        protocol_capability_fact(
            protocol=protocol,
            source=CapabilitySourceRef(
                "manual_validation",
                manual_capability_source_revision(
                    provider_slug=model_ref.provider_slug,
                    remote_model_id=model_ref.remote_model_id,
                    protocol=protocol,
                    connection_identity=connection_identity,
                ),
            ),
        )
    )


@pytest.mark.asyncio
async def test_environment_route_is_default_without_persisted_selection(
    session_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _force_responses_capability(monkeypatch)
    settings = _chat_environment(llm_reasoning_effort="high")
    async with session_factory() as session:
        router = LlmTaskRouter(session)
        selection = await router.get_task_selection(
            LlmTaskKind.AGENT_CHAT,
            settings=settings,
        )
        route = await router.resolve_route(
            LlmTaskKind.AGENT_CHAT,
            settings=settings,
        )

    assert selection.configured is True
    assert selection.available is True
    assert selection.provider_slug == "openai"
    assert selection.remote_model_id == "environment-model"
    assert route.provider_slug == "openai"
    assert route.adapter_family == "openai"
    assert route.remote_model_id == "environment-model"
    assert route.base_url == "https://environment.example/v1"
    assert route.api_key == "environment-secret"
    assert route.api_protocol == "responses"
    assert route.reasoning_effort == "high"
    assert route.model_context is None
    assert "environment-secret" not in repr(route)


@pytest.mark.asyncio
async def test_rowless_environment_route_obeys_saved_connection_membership(
    session_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _chat_environment(llm_model="absent-environment-model")
    async with session_factory() as session:
        service = LlmRegistryService(session)
        await service.put_connection(
            "openai", ConnectionUpsert(api_key="stored-secret")
        )
        connection = await service.get_connection("openai")
        connection.discovery_overlay_json = encode_discovery_overlay(
            DiscoveryObservation(
                membership=(DiscoveredModel("present-model", "Present"),),
                capabilities=(),
            )
        )
        await session.commit()
        router = LlmTaskRouter(session)

        selection = await router.get_task_selection(
            LlmTaskKind.AGENT_CHAT,
            settings=settings,
        )
        with pytest.raises(ConflictError, match="unavailable in the current catalog"):
            await router.resolve_route(LlmTaskKind.AGENT_CHAT, settings=settings)

    assert selection.configured is True
    assert selection.available is False


@pytest.mark.asyncio
async def test_saved_explicit_unsupported_rowless_route_survives_metadata_failure(
    session_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fail_metadata(**_kwargs: object):
        raise httpx.ConnectError("models.dev unavailable")

    monkeypatch.setattr(
        "app.llm_registry.route_authority.opencode_catalog_snapshot",
        fail_metadata,
    )
    settings = _chat_environment(
        llm_provider="opencode",
        llm_model="unsupported-model",
        llm_base_url="https://environment.example/v1",
    )
    async with session_factory() as session:
        service = LlmRegistryService(session)
        await service.put_connection(
            "opencode",
            ConnectionUpsert(
                api_key="stored-secret",
                base_url_override="https://stored.example/v1",
            ),
        )
        connection = await service.get_connection("opencode")
        member = DiscoveredModel("unsupported-model", "Unsupported")
        connection.discovery_overlay_json = encode_discovery_overlay(
            DiscoveryObservation(
                membership=(member,),
                capabilities=(),
                unsupported_model_ids=frozenset({member.remote_model_id}),
            )
        )
        await session.commit()
        router = LlmTaskRouter(session)

        selection = await router.get_task_selection(
            LlmTaskKind.AGENT_CHAT,
            settings=settings,
        )
        with pytest.raises(ConflictError, match="model API protocol is unknown"):
            await router.resolve_route(LlmTaskKind.AGENT_CHAT, settings=settings)

    assert selection.available is False


@pytest.mark.asyncio
async def test_environment_only_route_does_not_trust_orphaned_model_cache(
    session_factory,
) -> None:
    settings = _extraction_environment()
    async with session_factory() as session:
        session.add(
            LlmProviderModel(
                provider_slug="openai-compatible",
                remote_model_id="environment-extraction-model",
                display_name="Responses extraction model",
                api_protocol="responses",
                capability_hints={"schema_version": 1, "reasoning_control": None},
                discovery_source="manual",
                enabled=True,
            )
        )
        await session.commit()
        router = LlmTaskRouter(session)

        selection = await router.get_task_selection(
            LlmTaskKind.STATEMENT_EXTRACTION,
            settings=settings,
        )
        route = await router.resolve_route(
            LlmTaskKind.STATEMENT_EXTRACTION,
            settings=settings,
        )

    assert selection.configured is True
    assert selection.available is True
    assert route.api_protocol == "chat_completions"


@pytest.mark.asyncio
async def test_environment_extraction_selection_accepts_matching_chat_model(
    session_factory,
) -> None:
    settings = _extraction_environment()
    async with session_factory() as session:
        session.add(
            LlmProviderModel(
                provider_slug="openai-compatible",
                remote_model_id="environment-extraction-model",
                display_name="Chat extraction model",
                api_protocol="chat_completions",
                capability_hints={"schema_version": 1, "reasoning_control": None},
                discovery_source="manual",
                enabled=True,
            )
        )
        await session.commit()
        router = LlmTaskRouter(session)

        selection = await router.get_task_selection(
            LlmTaskKind.STATEMENT_EXTRACTION,
            settings=settings,
        )
        route = await router.resolve_route(
            LlmTaskKind.STATEMENT_EXTRACTION,
            settings=settings,
        )

    assert selection.available is True
    assert route.api_protocol == "chat_completions"


@pytest.mark.asyncio
async def test_rowless_environment_extraction_uses_published_responses_protocol(
    session_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _force_responses_capability(monkeypatch)
    settings = _extraction_environment()
    async with session_factory() as session:
        router = LlmTaskRouter(session)
        selection = await router.get_task_selection(
            LlmTaskKind.STATEMENT_EXTRACTION,
            settings=settings,
        )
        route = await router.resolve_route(
            LlmTaskKind.STATEMENT_EXTRACTION,
            settings=settings,
        )

    assert selection.configured is True
    assert selection.available is True
    assert route.api_protocol == "responses"


@pytest.mark.asyncio
async def test_rowless_environment_extraction_uses_explicit_chat_policy(
    session_factory,
) -> None:
    settings = _extraction_environment(
        app_extraction_llm_provider="openrouter",
        app_extraction_llm_model="unmapped-chat-model",
    )
    async with session_factory() as session:
        router = LlmTaskRouter(session)
        route = await router.resolve_route(
            LlmTaskKind.STATEMENT_EXTRACTION,
            settings=settings,
        )

    assert route.api_protocol == "chat_completions"


@pytest.mark.asyncio
async def test_unknown_rowless_environment_extraction_uses_bounded_fallback(
    session_factory,
) -> None:
    settings = _extraction_environment()
    async with session_factory() as session:
        router = LlmTaskRouter(session)
        selection = await router.get_task_selection(
            LlmTaskKind.STATEMENT_EXTRACTION,
            settings=settings,
        )
        route = await router.resolve_route(
            LlmTaskKind.STATEMENT_EXTRACTION,
            settings=settings,
        )

    assert selection.configured is True
    assert selection.available is True
    assert route.api_protocol == "chat_completions"


@pytest.mark.asyncio
async def test_disabled_manual_row_cannot_supply_stale_environment_protocol(
    session_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _force_responses_capability(monkeypatch)
    settings = _extraction_environment()
    async with session_factory() as session:
        service = LlmRegistryService(session)
        router = LlmTaskRouter(session)
        await service.put_connection(
            "openai-compatible",
            ConnectionUpsert(
                api_key="stored-secret",
                base_url_override="https://old.example/v1",
            ),
        )
        session.add(
            LlmProviderModel(
                provider_slug="openai-compatible",
                remote_model_id="environment-extraction-model",
                display_name="Disabled stale route",
                api_protocol="responses",
                capability_hints={"schema_version": 1, "reasoning_control": None},
                discovery_source="manual",
                enabled=False,
            )
        )
        await session.commit()
        await service.update_connection(
            "openai-compatible",
            ConnectionUpdate(base_url_override="https://new.example/v1"),
        )

        selection = await router.get_task_selection(
            LlmTaskKind.STATEMENT_EXTRACTION,
            settings=settings,
        )
        with pytest.raises(ConflictError, match="current catalog"):
            await router.resolve_route(
                LlmTaskKind.STATEMENT_EXTRACTION,
                settings=settings,
            )

    assert selection.available is False


@pytest.mark.asyncio
async def test_deprecated_environment_row_cannot_use_published_protocol(
    session_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _force_responses_capability(monkeypatch)
    monkeypatch.setattr(
        "app.llm_registry.route_authority.litellm_catalog_snapshot",
        lambda: build_litellm_catalog_snapshot(
            {
                "openai/deprecated-environment-model": {
                    "litellm_provider": "openai",
                    "mode": "responses",
                    "deprecation_date": "2025-01-01",
                }
            },
            revision="deprecated-test",
            as_of=date(2026, 1, 1),
        ),
    )
    settings = _extraction_environment(
        app_extraction_llm_provider="openai",
        app_extraction_llm_model="deprecated-environment-model",
    )
    async with session_factory() as session:
        session.add(
            LlmProviderModel(
                provider_slug="openai",
                remote_model_id="deprecated-environment-model",
                display_name="Deprecated route",
                api_protocol="chat_completions",
                capability_hints={"schema_version": 1, "reasoning_control": None},
                discovery_source="litellm",
                enabled=True,
            )
        )
        await session.commit()
        router = LlmTaskRouter(session)

        selection = await router.get_task_selection(
            LlmTaskKind.STATEMENT_EXTRACTION,
            settings=settings,
        )
        with pytest.raises(ConflictError, match="model API protocol is unknown"):
            await router.resolve_route(
                LlmTaskKind.STATEMENT_EXTRACTION,
                settings=settings,
            )

    assert selection.available is False


@pytest.mark.asyncio
async def test_disconnected_environment_row_cannot_use_published_protocol(
    session_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _force_responses_capability(monkeypatch)
    settings = _extraction_environment()
    async with session_factory() as session:
        service = LlmRegistryService(session)
        router = LlmTaskRouter(session)
        await service.put_connection(
            "openai-compatible",
            ConnectionUpsert(
                api_key="stored-secret",
                base_url_override="https://stored.example/v1",
                enabled=False,
            ),
        )
        session.add(
            LlmProviderModel(
                provider_slug="openai-compatible",
                remote_model_id="environment-extraction-model",
                display_name="Disconnected route",
                api_protocol="responses",
                capability_hints={"schema_version": 1, "reasoning_control": None},
                discovery_source="manual",
                enabled=True,
            )
        )
        await session.commit()

        selection = await router.get_task_selection(
            LlmTaskKind.STATEMENT_EXTRACTION,
            settings=settings,
        )
        with pytest.raises(ConflictError, match="current catalog"):
            await router.resolve_route(
                LlmTaskKind.STATEMENT_EXTRACTION,
                settings=settings,
            )

    assert selection.available is False


@pytest.mark.asyncio
async def test_externally_absent_environment_row_cannot_use_published_protocol(
    session_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _force_responses_capability(monkeypatch)
    settings = _extraction_environment(
        app_extraction_llm_provider="opencode",
        app_extraction_llm_model="absent-model",
        app_extraction_llm_base_url="https://gateway.example/v1",
    )
    async with session_factory() as session:
        service = LlmRegistryService(session)
        router = LlmTaskRouter(session)
        await service.put_connection(
            "opencode",
            ConnectionUpsert(
                api_key="stored-secret",
                base_url_override="https://gateway.example/v1",
            ),
        )
        session.add(
            LlmProviderModel(
                provider_slug="opencode",
                remote_model_id="absent-model",
                display_name="Absent external route",
                api_protocol="responses",
                capability_hints={"schema_version": 1, "reasoning_control": None},
                discovery_source="remote",
                enabled=True,
            )
        )
        await session.commit()

        selection = await router.get_task_selection(
            LlmTaskKind.STATEMENT_EXTRACTION,
            settings=settings,
        )
        with pytest.raises(ConflictError, match="current catalog"):
            await router.resolve_route(
                LlmTaskKind.STATEMENT_EXTRACTION,
                settings=settings,
            )

    assert selection.available is False


@pytest.mark.asyncio
async def test_rowless_opencode_environment_rejects_explicitly_unsupported_adapter(
    session_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    snapshot = project_opencode_catalog(
        {
            "opencode": {
                "id": "opencode",
                "npm": "@ai-sdk/openai-compatible",
                "models": {
                    "unsupported-model": {
                        "id": "unsupported-model",
                        "provider": {"npm": "@ai-sdk/anthropic"},
                    }
                },
            }
        }
    )

    async def catalog_snapshot(**_kwargs: object):
        return snapshot

    monkeypatch.setattr(
        "app.llm_registry.route_authority.opencode_catalog_snapshot",
        catalog_snapshot,
    )
    settings = _extraction_environment(
        app_extraction_llm_provider="opencode",
        app_extraction_llm_model="unsupported-model",
        app_extraction_llm_base_url="https://gateway.example/v1",
    )
    async with session_factory() as session:
        router = LlmTaskRouter(session)
        selection = await router.get_task_selection(
            LlmTaskKind.STATEMENT_EXTRACTION,
            settings=settings,
        )
        with pytest.raises(ConflictError, match="API protocol is unknown"):
            await router.resolve_route(
                LlmTaskKind.STATEMENT_EXTRACTION,
                settings=settings,
            )

    assert selection.configured is True
    assert selection.available is False


@pytest.mark.asyncio
async def test_live_litellm_membership_blocks_absent_selection_but_not_captured_work(
    session_factory,
) -> None:
    settings = Settings(_env_file=None)
    ref = ProviderModelRef("openai", "absent-account-model")

    def discovery_response(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "present-model"}]})
        if request.method == "POST" and request.url.path.endswith("/chat/completions"):
            return httpx.Response(200, json={"choices": []})
        raise AssertionError(f"Unexpected provider request: {request.method}")

    async with (
        session_factory() as session,
        httpx.AsyncClient(
            transport=httpx.MockTransport(discovery_response)
        ) as discovery_client,
    ):
        service = LlmRegistryService(session, client=discovery_client)
        router = LlmTaskRouter(session)
        await service.put_connection("openai", ConnectionUpsert(api_key="stored"))
        session.add(
            LlmProviderModel(
                provider_slug=ref.provider_slug,
                remote_model_id=ref.remote_model_id,
                display_name="Durable absent model",
                api_protocol="chat_completions",
                capability_hints={"schema_version": 1, "reasoning_control": None},
                discovery_source="litellm",
                enabled=True,
            )
        )
        session.add(
            LlmTaskSelection(
                task_kind=LlmTaskKind.AGENT_CHAT.value,
                provider_slug=ref.provider_slug,
                remote_model_id=ref.remote_model_id,
            )
        )
        await session.commit()
        await service.refresh_models("openai")

        selection = await router.get_task_selection(
            LlmTaskKind.AGENT_CHAT,
            settings=settings,
        )
        with pytest.raises(ConflictError, match="current catalog"):
            await router.resolve_route(LlmTaskKind.AGENT_CHAT, settings=settings)
        captured = await router.resolve_captured_reference(
            ref,
            task_kind=LlmTaskKind.STATEMENT_EXTRACTION,
            settings=settings,
            captured_api_protocol="chat_completions",
            captured_reasoning_control_kind=None,
        )
        retained = await session.get(
            LlmProviderModel, (ref.provider_slug, ref.remote_model_id)
        )

    assert selection.configured is True
    assert selection.available is False
    assert retained is not None and retained.enabled is True
    assert captured.model_ref == ref
    assert captured.api_protocol == "chat_completions"


@pytest.mark.asyncio
async def test_task_default_captures_concrete_model_context_preference(
    session_factory,
) -> None:
    settings = _chat_environment()
    async with session_factory() as session:
        service = LlmRegistryService(session)
        router = LlmTaskRouter(session)
        await service.update_model_context(
            "openai",
            "environment-model",
            ModelContextUpdate(
                context_limit_tokens=100_000,
                compaction_threshold_tokens_override=88_000,
            ),
        )
        route = await router.resolve_route(
            LlmTaskKind.AGENT_CHAT,
            settings=settings,
        )

    assert route.model_ref == ProviderModelRef("openai", "environment-model")
    assert route.model_context == ResolvedModelContext(100_000, 88_000, "override")


@pytest.mark.asyncio
async def test_stored_connection_values_override_environment_for_symbolic_selection(
    session_factory,
) -> None:
    async with (
        session_factory() as session,
        httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda _request: httpx.Response(
                    200,
                    json={"data": [{"id": "selected-model", "name": "Selected"}]},
                )
            )
        ) as discovery_client,
    ):
        service = LlmRegistryService(session, client=discovery_client)
        router = LlmTaskRouter(session)
        await service.put_connection(
            "openai",
            ConnectionUpsert(
                api_key="stored-secret",
                base_url_override="https://stored.example/v1",
            ),
        )
        await service.refresh_models("openai")
        await service.enable_model("openai", "selected-model")
        selected = await router.update_task_selection(
            LlmTaskKind.AGENT_CHAT,
            TaskSelectionUpdate(
                providerSlug="openai",
                remoteModelId="selected-model",
                reasoningEffort=None,
            ),
            settings=_chat_environment(),
        )
        route = await router.resolve_route(
            LlmTaskKind.AGENT_CHAT,
            settings=_chat_environment(),
        )

    assert selected.provider_slug == "openai"
    assert selected.remote_model_id == "selected-model"
    assert route.base_url == "https://stored.example/v1"
    assert route.api_key == "stored-secret"


@pytest.mark.asyncio
async def test_manual_connection_rejects_clearing_url_with_enabled_routes(
    session_factory,
) -> None:
    settings = _chat_environment(
        llm_model=None,
        llm_api_key="environment-secret",
        llm_provider="openai-compatible",
    )
    async with session_factory() as session:
        service = LlmRegistryService(session)
        router = LlmTaskRouter(session)
        await service.put_connection(
            "openai-compatible",
            ConnectionUpsert(
                api_key="stored-secret",
                base_url_override="https://initial.example/v1",
            ),
        )
        await service.create_manual_model(
            "openai-compatible",
            ManualModelCreate(remote_model_id="private/model"),
        )
        await router.update_task_selection(
            LlmTaskKind.AGENT_CHAT,
            TaskSelectionUpdate(
                providerSlug="openai-compatible",
                remoteModelId="private/model",
            ),
            settings=settings,
        )

        with pytest.raises(
            UnprocessableEntityError,
            match="Enabled manual models require a stored base API URL",
        ):
            await service.update_connection(
                "openai-compatible",
                ConnectionUpdate(base_url_override=None),
            )
        selection = await router.get_task_selection(
            LlmTaskKind.AGENT_CHAT,
            settings=settings,
        )
        route = await router.resolve_route(
            LlmTaskKind.AGENT_CHAT,
            settings=settings,
        )

    assert selection.available is True
    assert route.model_ref == ProviderModelRef("openai-compatible", "private/model")
    assert route.base_url == "https://initial.example/v1"
    assert route.api_key == "stored-secret"


@pytest.mark.asyncio
async def test_broken_persisted_selection_does_not_fall_back_to_environment(
    session_factory,
) -> None:
    async with (
        session_factory() as session,
        httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda _request: httpx.Response(
                    200, json={"data": [{"id": "selected-model"}]}
                )
            )
        ) as discovery_client,
    ):
        service = LlmRegistryService(session, client=discovery_client)
        router = LlmTaskRouter(session)
        await service.put_connection("openai", ConnectionUpsert(api_key="stored"))
        await service.refresh_models("openai")
        await service.enable_model("openai", "selected-model")
        await router.update_task_selection(
            LlmTaskKind.AGENT_CHAT,
            TaskSelectionUpdate(
                providerSlug="openai",
                remoteModelId="selected-model",
            ),
            settings=_chat_environment(),
        )

        # Every explicit connection mutation invalidates replaceable remote cache.
        await service.update_connection(
            "openai",
            ConnectionUpdate(base_url_override="https://changed.example/v1"),
        )
        selection = await router.get_task_selection(
            LlmTaskKind.AGENT_CHAT,
            settings=_chat_environment(),
        )
        with pytest.raises(ConflictError, match="current catalog"):
            await router.resolve_route(
                LlmTaskKind.AGENT_CHAT,
                settings=_chat_environment(),
            )

    assert selection.configured is True
    assert selection.available is False
    assert selection.remote_model_id == "selected-model"


@pytest.mark.asyncio
async def test_explicit_symbolic_ref_resolves_against_current_connection(
    session_factory,
) -> None:
    async with session_factory() as session:
        service = LlmRegistryService(session)
        router = LlmTaskRouter(session)
        await service.put_connection(
            "openai-compatible",
            ConnectionUpsert(
                api_key="first-secret",
                base_url_override="https://first.example/v1/",
            ),
        )
        ref = ProviderModelRef("openai-compatible", "private/model")
        first = await router.resolve_captured_reference(
            ref,
            task_kind=LlmTaskKind.STATEMENT_EXTRACTION,
            settings=Settings(_env_file=None),
            captured_api_protocol="chat_completions",
            captured_reasoning_control_kind=None,
        )
        await service.put_connection(
            "openai-compatible",
            ConnectionUpsert(
                api_key="second-secret",
                base_url_override="https://second.example/v1",
            ),
        )
        second = await router.resolve_captured_reference(
            ref,
            task_kind=LlmTaskKind.STATEMENT_EXTRACTION,
            settings=Settings(_env_file=None),
            captured_api_protocol="chat_completions",
            captured_reasoning_control_kind=None,
        )

    assert first.model_ref == ref
    assert first.base_url == "https://first.example/v1"
    assert first.api_key == "first-secret"
    assert second.base_url == "https://second.example/v1"
    assert second.api_key == "second-secret"


@pytest.mark.asyncio
async def test_request_override_requires_current_catalog_but_worker_ref_does_not(
    session_factory,
) -> None:
    settings = Settings(_env_file=None)
    ref = ProviderModelRef("openai-compatible", "captured/model")
    async with session_factory() as session:
        service = LlmRegistryService(session)
        router = LlmTaskRouter(session)
        await service.put_connection(
            "openai-compatible",
            ConnectionUpsert(
                api_key="secret",
                base_url_override="https://compatible.example/v1",
            ),
        )
        worker_route = await router.resolve_captured_reference(
            ref,
            task_kind=LlmTaskKind.STATEMENT_EXTRACTION,
            settings=settings,
            captured_api_protocol="chat_completions",
            captured_reasoning_control_kind=None,
        )
        with pytest.raises(ConflictError, match="current catalog"):
            await router.resolve_route(
                LlmTaskKind.AGENT_CHAT,
                settings=settings,
                route_ref=ref,
            )

    assert worker_route.model_ref == ref


@pytest.mark.asyncio
async def test_responses_model_is_available_for_chat_and_extraction(
    session_factory,
) -> None:
    settings = Settings(_env_file=None)
    async with session_factory() as session:
        service = LlmRegistryService(session)
        router = LlmTaskRouter(session)
        await service.put_connection(
            "openai-compatible",
            ConnectionUpsert(
                api_key="secret",
                base_url_override="https://compatible.example/v1",
            ),
        )
        model_ref = ProviderModelRef("openai-compatible", "responses/model")
        session.add(
            LlmProviderModel(
                provider_slug=model_ref.provider_slug,
                remote_model_id=model_ref.remote_model_id,
                display_name=model_ref.remote_model_id,
                api_protocol="responses",
                capability_hints=await _manual_capability_hints(
                    service,
                    model_ref,
                    protocol="responses",
                ),
                discovery_source="manual",
                enabled=True,
            )
        )
        await session.commit()
        payload = TaskSelectionUpdate(
            providerSlug="openai-compatible",
            remoteModelId="responses/model",
        )

        extraction_selection = await router.update_task_selection(
            LlmTaskKind.STATEMENT_EXTRACTION,
            payload,
            settings=settings,
        )

        chat_selection = await router.update_task_selection(
            LlmTaskKind.AGENT_CHAT,
            payload,
            settings=settings,
        )
        chat_route = await router.resolve_route(
            LlmTaskKind.AGENT_CHAT,
            settings=settings,
        )

        extraction_route = await router.resolve_route(
            LlmTaskKind.STATEMENT_EXTRACTION,
            settings=settings,
        )

    assert extraction_selection.available is True
    assert extraction_route.api_protocol == "responses"
    assert chat_selection.available is True
    assert chat_route.api_protocol == "responses"


@pytest.mark.asyncio
async def test_context_resolution_observes_disabled_row_without_persisting_preference(
    session_factory,
) -> None:
    ref = ProviderModelRef("openai-compatible", "disabled/context-model")
    settings = _chat_environment(
        llm_provider=ref.provider_slug,
        llm_model=ref.remote_model_id,
        llm_api_key="environment-secret",
        llm_base_url="https://environment.example/v1",
    )
    async with session_factory() as session:
        service = LlmRegistryService(session)
        await service.put_connection(
            ref.provider_slug,
            ConnectionUpsert(
                api_key="stored-secret",
                base_url_override="https://stored.example/v1",
            ),
        )
        session.add(
            LlmProviderModel(
                provider_slug=ref.provider_slug,
                remote_model_id=ref.remote_model_id,
                display_name="Disabled context model",
                api_protocol="responses",
                capability_hints=await _manual_capability_hints(
                    service,
                    ref,
                    protocol="responses",
                ),
                discovery_source="manual",
                enabled=False,
            )
        )
        await session.commit()
        route = await LlmTaskRouter(session).resolve_context_model_ref(
            ref,
            task_kind=LlmTaskKind.AGENT_CHAT,
            settings=settings,
        )
        assert (
            await session.get(
                LlmModelContextPreference,
                (ref.provider_slug, ref.remote_model_id),
            )
            is None
        )

    async with session_factory() as verification_session:
        assert (
            await verification_session.get(
                LlmModelContextPreference,
                (ref.provider_slug, ref.remote_model_id),
            )
            is None
        )

    assert route.api_protocol == "responses"
    assert route.base_url == "https://stored.example/v1"
    assert route.api_key == "stored-secret"


@pytest.mark.asyncio
async def test_read_only_optional_route_does_not_write_or_settle_session(
    session_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings(_env_file=None)
    ref = ProviderModelRef("openai-compatible", "title/model")
    async with session_factory() as session:
        service = LlmRegistryService(session)
        await service.put_connection(
            ref.provider_slug,
            ConnectionUpsert(
                api_key="stored-secret",
                base_url_override="https://title.example/v1",
            ),
        )
        session.add(
            LlmProviderModel(
                provider_slug=ref.provider_slug,
                remote_model_id=ref.remote_model_id,
                display_name="Title model",
                api_protocol="chat_completions",
                capability_hints=await _manual_capability_hints(
                    service,
                    ref,
                    protocol="chat_completions",
                ),
                discovery_source="manual",
                enabled=True,
            )
        )
        session.add(
            LlmTaskSelection(
                task_kind=LlmTaskKind.TITLE_GENERATION.value,
                provider_slug=ref.provider_slug,
                remote_model_id=ref.remote_model_id,
            )
        )
        await session.commit()

        commits = 0
        rollbacks = 0
        original_commit = session.commit
        original_rollback = session.rollback

        async def track_commit() -> None:
            nonlocal commits
            commits += 1
            await original_commit()

        async def track_rollback() -> None:
            nonlocal rollbacks
            rollbacks += 1
            await original_rollback()

        monkeypatch.setattr(session, "commit", track_commit)
        monkeypatch.setattr(session, "rollback", track_rollback)

        route = await LlmTaskRouter(session).resolve_optional_selection_route(
            LlmTaskKind.TITLE_GENERATION,
            settings=settings,
        )

        assert route is not None
        assert route.model_ref == ref
        assert commits == 0
        assert rollbacks == 0
        assert (
            await session.get(
                LlmModelContextPreference,
                (ref.provider_slug, ref.remote_model_id),
            )
            is None
        )


@pytest.mark.asyncio
async def test_task_selection_api_has_closed_task_kinds(
    client,
) -> None:
    response = await client.get("/api/v1/llm/task-selections")
    assert response.status_code == 200
    assert {row["taskKind"] for row in response.json()} == {
        "agent_chat",
        "statement_extraction",
        "subagent_default",
        "title_generation",
    }


@pytest.mark.asyncio
async def test_task_selection_api_marks_environment_default_unavailable_when_disabled(
    client,
) -> None:
    created = await client.put(
        "/api/v1/llm/providers/openai/connection",
        json={"api_key": "stored-secret", "enabled": False},
    )
    assert created.status_code == 200

    response = await client.get("/api/v1/llm/task-selections")

    assert response.status_code == 200
    selection = next(row for row in response.json() if row["taskKind"] == "agent_chat")
    assert selection["configured"] is True
    assert selection["available"] is False
    assert selection["providerSlug"] == "openai"
    assert selection["remoteModelId"] == "test-chat-model"
