from __future__ import annotations

import httpx
import pytest

from app.core.config import Settings
from app.core.exceptions import ConflictError, UnprocessableEntityError
from app.llm_registry.contracts import ProviderModelRef
from app.llm_registry.models import LlmProviderModel, LlmTaskSelection
from app.llm_registry.schemas import (
    ConnectionUpdate,
    ConnectionUpsert,
    ManualModelCreate,
    ModelContextUpdate,
    TaskSelectionUpdate,
)
from app.llm_registry.model_context import ResolvedModelContext
from app.llm_registry.service import LlmRegistryService
from app.llm_registry.task_routing import LlmTaskKind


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


@pytest.mark.asyncio
async def test_environment_route_is_default_without_persisted_selection(
    session_factory,
) -> None:
    settings = _chat_environment(llm_reasoning_effort="high")
    async with session_factory() as session:
        service = LlmRegistryService(session)
        selection = await service.get_task_selection(
            LlmTaskKind.AGENT_CHAT,
            settings=settings,
        )
        route = await service.resolve_route(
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
    assert route.reasoning_effort == "high"
    assert route.model_context is None
    assert "environment-secret" not in repr(route)


@pytest.mark.asyncio
async def test_environment_extraction_selection_rejects_matching_responses_model(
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
        service = LlmRegistryService(session)

        selection = await service.get_task_selection(
            LlmTaskKind.STATEMENT_EXTRACTION,
            settings=settings,
        )
        with pytest.raises(
            UnprocessableEntityError,
            match="supports only Chat Completions models",
        ):
            await service.resolve_route(
                LlmTaskKind.STATEMENT_EXTRACTION,
                settings=settings,
            )

    assert selection.configured is True
    assert selection.available is False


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
        service = LlmRegistryService(session)

        selection = await service.get_task_selection(
            LlmTaskKind.STATEMENT_EXTRACTION,
            settings=settings,
        )
        route = await service.resolve_route(
            LlmTaskKind.STATEMENT_EXTRACTION,
            settings=settings,
        )

    assert selection.available is True
    assert route.api_protocol == "chat_completions"


@pytest.mark.asyncio
async def test_task_default_captures_concrete_model_context_preference(
    session_factory,
) -> None:
    settings = _chat_environment()
    async with session_factory() as session:
        service = LlmRegistryService(session)
        await service.update_model_context(
            "openai",
            "environment-model",
            ModelContextUpdate(
                context_limit_tokens=100_000,
                compaction_threshold_tokens_override=88_000,
            ),
        )
        route = await service.resolve_route(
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
        await service.put_connection(
            "openai",
            ConnectionUpsert(
                api_key="stored-secret",
                base_url_override="https://stored.example/v1",
            ),
        )
        await service.refresh_models("openai")
        selected = await service.update_task_selection(
            LlmTaskKind.AGENT_CHAT,
            TaskSelectionUpdate(
                providerSlug="openai",
                remoteModelId="selected-model",
                reasoningEffort=None,
            ),
            settings=_chat_environment(),
        )
        route = await service.resolve_route(
            LlmTaskKind.AGENT_CHAT,
            settings=_chat_environment(),
        )

    assert selected.provider_slug == "openai"
    assert selected.remote_model_id == "selected-model"
    assert route.base_url == "https://stored.example/v1"
    assert route.api_key == "stored-secret"


@pytest.mark.asyncio
async def test_persisted_selection_uses_partial_environment_provider_state(
    session_factory,
) -> None:
    settings = _chat_environment(
        llm_model=None,
        llm_api_key="environment-secret",
        llm_provider="openai-compatible",
    )
    async with session_factory() as session:
        service = LlmRegistryService(session)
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
        await service.update_task_selection(
            LlmTaskKind.AGENT_CHAT,
            TaskSelectionUpdate(
                providerSlug="openai-compatible",
                remoteModelId="private/model",
            ),
            settings=settings,
        )

        await service.update_connection(
            "openai-compatible",
            ConnectionUpdate(base_url_override=None),
        )
        selection = await service.get_task_selection(
            LlmTaskKind.AGENT_CHAT,
            settings=settings,
        )
        route = await service.resolve_route(
            LlmTaskKind.AGENT_CHAT,
            settings=settings,
        )

    assert selection.available is True
    assert route.model_ref == ProviderModelRef("openai-compatible", "private/model")
    assert route.base_url == "https://environment.example/v1"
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
        await service.put_connection("openai", ConnectionUpsert(api_key="stored"))
        await service.refresh_models("openai")
        await service.update_task_selection(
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
        selection = await service.get_task_selection(
            LlmTaskKind.AGENT_CHAT,
            settings=_chat_environment(),
        )
        with pytest.raises(ConflictError, match="current catalog"):
            await service.resolve_route(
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
        await service.put_connection(
            "openai-compatible",
            ConnectionUpsert(
                api_key="first-secret",
                base_url_override="https://first.example/v1",
            ),
        )
        ref = ProviderModelRef("openai-compatible", "private/model")
        first = await service.resolve_model_ref(
            ref,
            task_kind=LlmTaskKind.STATEMENT_EXTRACTION,
            settings=Settings(_env_file=None),
            captured_api_protocol="chat_completions",
        )
        await service.put_connection(
            "openai-compatible",
            ConnectionUpsert(
                api_key="second-secret",
                base_url_override="https://second.example/v1",
            ),
        )
        second = await service.resolve_model_ref(
            ref,
            task_kind=LlmTaskKind.STATEMENT_EXTRACTION,
            settings=Settings(_env_file=None),
            captured_api_protocol="chat_completions",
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
        await service.put_connection(
            "openai-compatible",
            ConnectionUpsert(
                api_key="secret",
                base_url_override="https://compatible.example/v1",
            ),
        )
        worker_route = await service.resolve_model_ref(
            ref,
            task_kind=LlmTaskKind.STATEMENT_EXTRACTION,
            settings=settings,
            captured_api_protocol="chat_completions",
        )
        with pytest.raises(ConflictError, match="current catalog"):
            await service.resolve_route(
                LlmTaskKind.AGENT_CHAT,
                settings=settings,
                route_ref=ref,
            )

    assert worker_route.model_ref == ref


@pytest.mark.asyncio
async def test_responses_model_is_chat_only_and_rejected_for_extraction(
    session_factory,
) -> None:
    settings = Settings(_env_file=None)
    async with session_factory() as session:
        service = LlmRegistryService(session)
        await service.put_connection(
            "openai-compatible",
            ConnectionUpsert(
                api_key="secret",
                base_url_override="https://compatible.example/v1",
            ),
        )
        await service.create_manual_model(
            "openai-compatible",
            ManualModelCreate(
                remote_model_id="responses/model",
                api_protocol="responses",
            ),
        )
        payload = TaskSelectionUpdate(
            providerSlug="openai-compatible",
            remoteModelId="responses/model",
        )

        with pytest.raises(
            UnprocessableEntityError,
            match="supports only Chat Completions models",
        ):
            await service.update_task_selection(
                LlmTaskKind.STATEMENT_EXTRACTION,
                payload,
                settings=settings,
            )

        chat_selection = await service.update_task_selection(
            LlmTaskKind.AGENT_CHAT,
            payload,
            settings=settings,
        )
        chat_route = await service.resolve_route(
            LlmTaskKind.AGENT_CHAT,
            settings=settings,
        )

        session.add(
            LlmTaskSelection(
                task_kind=LlmTaskKind.STATEMENT_EXTRACTION.value,
                provider_slug="openai-compatible",
                remote_model_id="responses/model",
            )
        )
        await session.commit()
        stale_selection = await service.get_task_selection(
            LlmTaskKind.STATEMENT_EXTRACTION,
            settings=settings,
        )
        with pytest.raises(
            UnprocessableEntityError,
            match="supports only Chat Completions models",
        ):
            await service.resolve_route(
                LlmTaskKind.STATEMENT_EXTRACTION,
                settings=settings,
            )

    assert chat_selection.available is True
    assert chat_route.api_protocol == "responses"
    assert stale_selection.configured is True
    assert stale_selection.available is False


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
