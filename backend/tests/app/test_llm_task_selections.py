from __future__ import annotations

import httpx
import pytest

from app.core.config import Settings
from app.llm_registry.models import LlmTaskAuthority, LlmTaskSelection
from app.llm_registry.schemas import (
    ConnectionUpdate,
    ConnectionUpsert,
    ManualModelCreate,
    TaskSelectionUpdate,
)
from app.llm_registry.service import LlmRegistryService
from app.llm_registry.task_routing import LlmRouteRef, LlmTaskKind


@pytest.mark.asyncio
async def test_task_selections_validate_complete_available_routes(
    session_factory,
    client,
) -> None:
    async with (
        session_factory() as session,
        httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda _request: httpx.Response(
                    200, json={"data": [{"id": "chat-model", "name": "Chat Model"}]}
                )
            )
        ) as discovery_client,
    ):
        service = LlmRegistryService(session, client=discovery_client)
        provider = next(
            row for row in await service.list_providers() if row.slug == "openai"
        )
        await service.put_connection(
            provider.id,
            ConnectionUpsert(api_key="secret"),
        )
        catalog = await service.refresh_models(provider.id)
        model = catalog.models[0]
        selected = await service.update_task_selection(
            LlmTaskKind.AGENT_CHAT,
            TaskSelectionUpdate(
                modelId=model.id,
                reasoningEffort="high",
            ),
            settings=Settings(_env_file=None),
        )
        assert selected.available is True
        assert selected.model_id == model.id
        assert selected.reasoning_effort == "high"

        environment_selection = await service.update_task_authority(
            LlmTaskKind.AGENT_CHAT,
            mode="environment",
            settings=Settings(
                _env_file=None,
                llm_model="emergency-model",
                llm_api_key="emergency-secret",
                llm_provider="openai",
                llm_base_url="https://emergency.example/v1",
            ),
        )
        assert environment_selection.source == "environment"
        assert environment_selection.registry_selection_present is True
        await service.update_task_authority(
            LlmTaskKind.AGENT_CHAT,
            mode="registry",
            settings=Settings(_env_file=None),
        )

        resolved = await service.resolve_route(
            LlmTaskKind.AGENT_CHAT, settings=Settings(_env_file=None)
        )
        assert resolved.remote_model_id == "chat-model"
        assert resolved.api_key == "secret"
        assert "secret" not in repr(resolved)

        invalid_response = await client.put(
            "/api/v1/llm/task-selections/agent_chat",
            json={
                "modelId": str(model.id),
                "reasoningEffort": "extreme",
            },
        )
        assert invalid_response.status_code == 422
        assert "Unsupported reasoning effort" in invalid_response.text

        async with session_factory() as verification_session:
            verification_service = LlmRegistryService(verification_session)
            unchanged = await verification_service.get_task_selection(
                LlmTaskKind.AGENT_CHAT,
                settings=Settings(_env_file=None),
            )
        assert unchanged.model_id == selected.model_id
        assert unchanged.reasoning_effort == "high"

        await service.update_connection(
            provider.id,
            ConnectionUpdate(enabled=False),
        )
        emergency_settings = Settings(
            _env_file=None,
            llm_model="emergency-model",
            llm_api_key="emergency-secret",
            llm_provider="openai",
            llm_base_url="https://emergency.example/v1",
        )
        with pytest.raises(Exception, match="disabled or unavailable"):
            await service.resolve_route(
                LlmTaskKind.AGENT_CHAT, settings=emergency_settings
            )
        emergency = service.resolve_environment_route(
            LlmTaskKind.AGENT_CHAT,
            settings=emergency_settings,
        )
        assert emergency.remote_model_id == "emergency-model"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("task_kind", "settings", "expected"),
    (
        (
            LlmTaskKind.AGENT_CHAT,
            Settings(
                _env_file=None,
                llm_model="agent-model",
                llm_api_key="agent-secret",
                llm_provider="openrouter",
                llm_base_url="https://openrouter.example.test/v1",
                llm_reasoning_effort="high",
            ),
            {
                "provider_slug": "openrouter",
                "remote_model_id": "agent-model",
                "base_url": "https://openrouter.example.test/v1",
                "api_key": "agent-secret",
                "reasoning_effort": "high",
            },
        ),
        (
            LlmTaskKind.STATEMENT_EXTRACTION,
            Settings(
                _env_file=None,
                app_extraction_llm_model="extraction-model",
                app_extraction_llm_api_key="extraction-secret",
                app_extraction_llm_provider="openai",
                app_extraction_llm_base_url="https://extraction.example.test/v1",
                app_extraction_llm_reasoning_effort="low",
            ),
            {
                "provider_slug": "openai",
                "remote_model_id": "extraction-model",
                "base_url": "https://extraction.example.test/v1",
                "api_key": "extraction-secret",
                "reasoning_effort": "low",
            },
        ),
    ),
    ids=("agent-chat", "statement-extraction"),
)
async def test_explicit_environment_mode_normalizes_configuration(
    session_factory,
    task_kind: LlmTaskKind,
    settings: Settings,
    expected: dict[str, str],
) -> None:
    async with session_factory() as session:
        route = LlmRegistryService(session).resolve_environment_route(
            task_kind,
            settings=settings,
        )

    assert route.source == "environment"
    assert route.model_id is None
    assert route.adapter_family == expected["provider_slug"]
    assert route.provider_slug == expected["provider_slug"]
    assert route.remote_model_id == expected["remote_model_id"]
    assert route.base_url == expected["base_url"]
    assert route.api_key == expected["api_key"]
    assert route.reasoning_effort == expected["reasoning_effort"]
    assert route.reasoning_control_kind is None
    assert expected["api_key"] not in repr(route)


@pytest.mark.asyncio
async def test_task_selection_api_exposes_reserved_subagent_kind(client) -> None:
    response = await client.get("/api/v1/llm/task-selections")
    assert response.status_code == 200
    assert {row["taskKind"] for row in response.json()} == {
        "agent_chat",
        "statement_extraction",
        "subagent_default",
    }


@pytest.mark.asyncio
async def test_missing_authority_never_implies_environment_mode(
    session_factory,
) -> None:
    settings = Settings(
        _env_file=None,
        llm_model="configured-emergency-model",
        llm_api_key="configured-emergency-secret",
        llm_provider="openai",
        llm_base_url="https://emergency.example.test/v1",
    )
    async with session_factory() as session:
        authority = await session.get(
            LlmTaskAuthority, LlmTaskKind.SUBAGENT_DEFAULT.value
        )
        if authority is not None:
            await session.delete(authority)
        await session.commit()
        selection = await LlmRegistryService(session).get_task_selection(
            LlmTaskKind.SUBAGENT_DEFAULT,
            settings=settings,
        )

    assert selection.source == "unconfigured"
    assert selection.configured is False
    assert selection.available is False


@pytest.mark.asyncio
async def test_task_authority_api_explicitly_selects_environment_mode(client) -> None:
    response = await client.put(
        "/api/v1/llm/task-authorities/subagent_default",
        json={"mode": "environment"},
    )

    assert response.status_code == 200
    assert response.json() == {
        "taskKind": "subagent_default",
        "source": "environment",
        "configured": True,
        "available": True,
        "registrySelectionPresent": False,
        "modelId": None,
        "providerDisplayName": "openai",
        "modelDisplayName": "test-chat-model",
        "remoteModelId": "test-chat-model",
        "reasoningEffort": None,
    }


@pytest.mark.asyncio
async def test_task_authority_api_rejects_registry_mode_without_selection(
    client,
) -> None:
    response = await client.put(
        "/api/v1/llm/task-authorities/subagent_default",
        json={"mode": "registry"},
    )

    assert response.status_code == 409
    assert "No registry model is selected" in response.text


@pytest.mark.asyncio
async def test_manual_model_admission_rejects_connection_without_base_url(
    session_factory,
) -> None:
    async with session_factory() as session:
        service = LlmRegistryService(session)
        provider = next(
            row
            for row in await service.list_providers()
            if row.slug == "openai-compatible"
        )
        await service.put_connection(
            provider.id,
            ConnectionUpsert(api_key="secret"),
        )
        with pytest.raises(Exception, match="does not have a base URL"):
            await service.create_manual_model(
                provider.id,
                ManualModelCreate(remote_model_id="manual-model"),
            )


@pytest.mark.asyncio
async def test_task_selection_enforces_known_model_reasoning_capability(
    session_factory,
) -> None:
    async with (
        session_factory() as session,
        httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda _request: httpx.Response(
                    200,
                    json={"data": [{"id": "glm-5.3"}, {"id": "glm-5-turbo"}]},
                )
            )
        ) as discovery_client,
    ):
        service = LlmRegistryService(session, client=discovery_client)
        provider = next(
            row for row in await service.list_providers() if row.slug == "zai"
        )
        await service.put_connection(
            provider.id,
            ConnectionUpsert(api_key="secret"),
        )
        models = (await service.refresh_models(provider.id)).models
        model = next(model for model in models if model.remote_model_id == "glm-5.3")
        assert model.reasoning_control is not None
        assert model.reasoning_control.options == ["low", "high", "max"]

        selected = await service.update_task_selection(
            LlmTaskKind.AGENT_CHAT,
            TaskSelectionUpdate(
                modelId=model.id,
                reasoningEffort="high",
            ),
            settings=Settings(_env_file=None),
        )
        assert selected.reasoning_effort == "high"

        defaulted = await service.resolve_route(
            LlmTaskKind.AGENT_CHAT,
            settings=Settings(_env_file=None),
            route_ref=LlmRouteRef(model_id=model.id),
        )
        assert defaulted.reasoning_effort == "max"
        assert defaulted.reasoning_control_kind == "effort"

        resolved = await service.resolve_route(
            LlmTaskKind.AGENT_CHAT,
            settings=Settings(_env_file=None),
            route_ref=LlmRouteRef(model_id=model.id),
            reasoning_effort="max",
        )
        assert resolved.reasoning_effort == "max"
        assert resolved.reasoning_control_kind == "effort"

        stored_selection = await session.get(
            LlmTaskSelection,
            LlmTaskKind.AGENT_CHAT.value,
        )
        assert stored_selection is not None
        stored_selection.reasoning_effort = "default"
        await session.commit()

        migrated = await service.resolve_route(
            LlmTaskKind.AGENT_CHAT,
            settings=Settings(_env_file=None),
        )
        assert migrated.reasoning_effort == "max"

        with pytest.raises(Exception, match="not supported by this model"):
            await service.resolve_route(
                LlmTaskKind.AGENT_CHAT,
                settings=Settings(_env_file=None),
                route_ref=LlmRouteRef(model_id=model.id),
                reasoning_effort="none",
            )

        with pytest.raises(Exception, match="not supported by this model"):
            await service.update_task_selection(
                LlmTaskKind.AGENT_CHAT,
                TaskSelectionUpdate(
                    modelId=model.id,
                    reasoningEffort="none",
                ),
                settings=Settings(_env_file=None),
            )

        toggle_model = next(
            model for model in models if model.remote_model_id == "glm-5-turbo"
        )
        toggle_defaulted = await service.resolve_route(
            LlmTaskKind.AGENT_CHAT,
            settings=Settings(_env_file=None),
            route_ref=LlmRouteRef(
                model_id=toggle_model.id,
            ),
        )
        assert toggle_defaulted.reasoning_control_kind == "toggle"
        assert toggle_defaulted.reasoning_effort == "default"

        toggle_disabled = await service.resolve_route(
            LlmTaskKind.AGENT_CHAT,
            settings=Settings(_env_file=None),
            route_ref=LlmRouteRef(
                model_id=toggle_model.id,
            ),
            reasoning_effort="none",
        )
        assert toggle_disabled.reasoning_control_kind == "toggle"
        assert toggle_disabled.reasoning_effort == "none"
