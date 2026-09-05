from __future__ import annotations

import asyncio
from dataclasses import dataclass
from uuid import UUID, uuid4

import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.chat.enums import ChatMessageRole
from app.chat.exceptions import ChatRunActiveError
from app.chat.models import ChatMessage
from app.chat.repository import ChatRepository
from app.core.config import get_settings
from app.core.exceptions import ConflictError
from app.llm_registry.contracts import ApiKeySecret, DiscoveredModel, ProviderModelRef
from app.llm_registry.discovery_overlay import (
    DiscoveredModelAdmission,
    DiscoveryObservation,
    encode_discovery_overlay,
)
from app.llm_registry.model_capabilities import (
    CapabilitySourceRef,
    build_model_capabilities,
)
from app.llm_registry.models import (
    LlmProvider,
    LlmProviderConnection,
    LlmProviderModel,
)
from app.llm_registry.secret_store import LlmApiKeySecretStore
from tests.app.chat_message_test_support import (
    chat_message_text_parts,
    list_persisted_chat_messages,
)
from tests.app.chat_streaming_helpers import (
    _GatedStreamingChatModel,
    _direct_stream_response,
    _install_test_pdf_chat_agent,
    _submit_body,
)
from tests.app.factories import AppTestFactory


@dataclass(frozen=True, slots=True)
class _RegistryRoutes:
    primary: ProviderModelRef
    other_provider: ProviderModelRef


async def _seed_registry_routes(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    include_primary_model: bool = True,
) -> _RegistryRoutes:
    async with session_factory() as session:
        primary_provider_slug = "openai"
        other_provider_slug = "openrouter"
        for provider in (
            LlmProvider(
                slug=primary_provider_slug,
                display_name="Admission Primary",
                adapter_family="openai",
                default_base_url="https://primary.test/v1",
                discovery_capability="remote",
            ),
            LlmProvider(
                slug=other_provider_slug,
                display_name="Admission Other",
                adapter_family="openrouter",
                default_base_url="https://other.test/v1",
                discovery_capability="remote",
            ),
        ):
            await session.merge(provider)
        secrets = LlmApiKeySecretStore(get_settings().llm_secret_encryption_key)
        for connection, model_id in (
            (
                LlmProviderConnection(
                    provider_slug=primary_provider_slug,
                    api_key_ciphertext=secrets.seal(
                        ApiKeySecret("primary-secret")
                    ).storage_value(),
                    enabled=True,
                ),
                "chat-primary-model",
            ),
            (
                LlmProviderConnection(
                    provider_slug=other_provider_slug,
                    api_key_ciphertext=secrets.seal(
                        ApiKeySecret("other-secret")
                    ).storage_value(),
                    enabled=True,
                ),
                "chat-other-model",
            ),
        ):
            discovered = DiscoveredModel(model_id, model_id)
            connection.discovery_overlay_json = encode_discovery_overlay(
                DiscoveryObservation(
                    membership=(discovered,),
                    capabilities=(
                        DiscoveredModelAdmission(
                            model=discovered,
                            capabilities=build_model_capabilities(
                                supported_protocols=("chat_completions",),
                                preferred_protocol="chat_completions",
                                reasoning_control=None,
                                sources=(
                                    CapabilitySourceRef("litellm", "test-admission"),
                                ),
                            ),
                        ),
                    ),
                )
            )
            await session.merge(connection)
        models = [
            LlmProviderModel(
                provider_slug=other_provider_slug,
                remote_model_id="chat-other-model",
                display_name="Chat Other Model",
                capability_hints={
                    "schema_version": 1,
                    "reasoning_control": None,
                },
                discovery_source="remote",
                enabled=True,
            )
        ]
        if include_primary_model:
            models.append(
                LlmProviderModel(
                    provider_slug=primary_provider_slug,
                    remote_model_id="chat-primary-model",
                    display_name="Chat Primary Model",
                    capability_hints={
                        "schema_version": 1,
                        "reasoning_control": None,
                    },
                    discovery_source="remote",
                    enabled=True,
                )
            )
        session.add_all(models)
        await session.commit()

    return _RegistryRoutes(
        primary=ProviderModelRef(primary_provider_slug, "chat-primary-model"),
        other_provider=ProviderModelRef(other_provider_slug, "chat-other-model"),
    )


def _model_route_payload(route: ProviderModelRef) -> dict[str, str]:
    return {
        "providerSlug": route.provider_slug,
        "remoteModelId": route.remote_model_id,
    }


async def _thread_state(
    session_factory: async_sessionmaker[AsyncSession],
    thread_id: UUID,
) -> tuple[int, tuple[ChatMessage, ...]]:
    async with session_factory() as session:
        revision = await ChatRepository(session).get_canonical_revision(thread_id)
        messages = await list_persisted_chat_messages(session, thread_id)
    assert revision is not None
    return revision, tuple(messages)


async def _cancel_and_close(app, thread_id: UUID, response) -> None:
    await app.state.retained_chat_run_manager.cancel_active(thread_id=thread_id)
    await response.body_iterator.aclose()


async def test_valid_idle_model_route_is_resolved_with_canonical_action_admission(
    app,
    app_factory: AppTestFactory,
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    routes = await _seed_registry_routes(session_factory)
    _, thread_id = await app_factory.create_thread()
    model = _GatedStreamingChatModel()
    _install_test_pdf_chat_agent(app, model=model)

    response = await _direct_stream_response(
        app,
        thread_id,
        _submit_body(
            "Admit this route",
            modelRoute=_model_route_payload(routes.primary),
        ),
    )
    try:
        revision, messages = await _thread_state(session_factory, thread_id)
        assert revision == 1
        assert [
            (message.role, chat_message_text_parts(message)) for message in messages
        ] == [(ChatMessageRole.human, ("Admit this route",))]

        [human] = messages
        assert human.metadata_json is None
    finally:
        await _cancel_and_close(app, thread_id, response)


@pytest.mark.parametrize(
    ("route_case", "expected_error"),
    [
        ("deleted", ConflictError),
        ("missing", ConflictError),
    ],
)
async def test_invalid_model_route_is_rejected_before_canonical_mutation(
    app,
    app_factory: AppTestFactory,
    session_factory: async_sessionmaker[AsyncSession],
    route_case: str,
    expected_error: type[Exception],
) -> None:
    routes = await _seed_registry_routes(
        session_factory,
        include_primary_model=route_case != "deleted",
    )
    project_id, document_id = await app_factory.create_project_with_document()
    _, thread_id = await app_factory.create_thread(project_id=project_id)
    async with session_factory() as session:
        repository = ChatRepository(session)
        await repository.update_thread_workspace_state(
            thread_id,
            open_document_ids=[document_id],
            active_document_id=document_id,
            page_by_document_id={document_id: 4},
        )
        await session.commit()

    if route_case == "missing":
        rejected_route = ProviderModelRef(
            routes.primary.provider_slug,
            f"missing-{uuid4()}",
        )
    else:
        rejected_route = routes.primary

    with pytest.raises(expected_error):
        await _direct_stream_response(
            app,
            thread_id,
            _submit_body(
                "Must not mutate",
                modelRoute=_model_route_payload(rejected_route),
            ),
        )

    revision, messages = await _thread_state(session_factory, thread_id)
    assert revision == 0
    assert messages == ()
    assert not await app.state.retained_chat_run_manager.is_thread_active(thread_id)
    async with session_factory() as session:
        repository = ChatRepository(session)
        thread = await repository.get_thread_basic(thread_id)
        assert thread is not None
        workspace = await repository.read_thread_workspace_state(thread)
    assert workspace.open_document_ids == (document_id,)
    assert workspace.active_document_id == document_id
    assert workspace.page_by_document_id == {document_id: 4}


async def test_active_retained_thread_rejects_route_change_before_canonical_mutation(
    app,
    app_factory: AppTestFactory,
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    routes = await _seed_registry_routes(session_factory)
    _, thread_id = await app_factory.create_thread()
    model = _GatedStreamingChatModel()
    _install_test_pdf_chat_agent(app, model=model)

    first_response = await _direct_stream_response(
        app,
        thread_id,
        _submit_body(
            "First admitted route",
            modelRoute=_model_route_payload(routes.primary),
        ),
    )
    try:
        await asyncio.wait_for(
            model.started[("First admitted route", 1)].wait(),
            timeout=1,
        )

        with pytest.raises(ChatRunActiveError):
            await _direct_stream_response(
                app,
                thread_id,
                _submit_body(
                    "Rejected route change",
                    modelRoute=_model_route_payload(routes.other_provider),
                ),
            )

        revision, messages = await _thread_state(session_factory, thread_id)
        assert revision == 1
        assert [
            (message.role, chat_message_text_parts(message)) for message in messages
        ] == [(ChatMessageRole.human, ("First admitted route",))]
        assert model.calls["Rejected route change"] == 0

        [human] = messages
        assert human.metadata_json is None
    finally:
        await _cancel_and_close(app, thread_id, first_response)
