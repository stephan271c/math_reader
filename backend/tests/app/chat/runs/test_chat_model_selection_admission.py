from __future__ import annotations

import asyncio
from dataclasses import dataclass
from uuid import UUID, uuid4

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.chat.context.turn_context_snapshot import TurnContextSnapshot
from app.chat.enums import ChatMessageRole
from app.chat.exceptions import ChatRunActiveError
from app.chat.models import ChatMessage
from app.chat.repository import ChatRepository
from app.core.exceptions import ConflictError, NotFoundError
from app.llm_registry.models import (
    LlmCredentialModelAvailability,
    LlmProvider,
    LlmProviderModel,
)
from app.llm_registry.schemas import CredentialCreate
from app.llm_registry.service import LlmRegistryService
from app.llm_registry.task_routing import LlmRouteRef
from tests.app.chat_message_test_support import list_persisted_chat_messages
from tests.app.chat_streaming_helpers import (
    _GatedStreamingChatModel,
    _direct_stream_response,
    _install_test_pdf_chat_agent,
    _submit_body,
)
from tests.app.factories import AppTestFactory


@dataclass(frozen=True, slots=True)
class _RegistryRoutes:
    primary: LlmRouteRef
    other_provider: LlmRouteRef


async def _seed_registry_routes(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    primary_available: bool = True,
) -> _RegistryRoutes:
    async with session_factory() as session:
        primary_provider_id = uuid4()
        other_provider_id = uuid4()
        session.add_all(
            [
                LlmProvider(
                    id=primary_provider_id,
                    slug=f"admission-primary-{primary_provider_id}",
                    display_name="Admission Primary",
                    adapter_family="openai",
                    default_base_url="https://primary.test/v1",
                    discovery_capability="remote",
                    enabled=True,
                ),
                LlmProvider(
                    id=other_provider_id,
                    slug=f"admission-other-{other_provider_id}",
                    display_name="Admission Other",
                    adapter_family="openrouter",
                    default_base_url="https://other.test/v1",
                    discovery_capability="remote",
                    enabled=True,
                ),
            ]
        )
        await session.commit()

        registry = LlmRegistryService(session)
        primary_credential = await registry.create_credential(
            primary_provider_id,
            CredentialCreate(
                label="chat-primary",
                secret_json={"api_key": "primary-secret"},
            ),
        )
        other_credential = await registry.create_credential(
            other_provider_id,
            CredentialCreate(
                label="chat-other-provider",
                secret_json={"api_key": "other-secret"},
            ),
        )
        primary_model_id = uuid4()
        other_model_id = uuid4()
        session.add_all(
            [
                LlmProviderModel(
                    id=primary_model_id,
                    provider_id=primary_provider_id,
                    remote_model_id="chat-primary-model",
                    display_name="Chat Primary Model",
                    capability_hints={},
                    discovery_source="remote",
                    enabled=True,
                ),
                LlmProviderModel(
                    id=other_model_id,
                    provider_id=other_provider_id,
                    remote_model_id="chat-other-model",
                    display_name="Chat Other Model",
                    capability_hints={},
                    discovery_source="remote",
                    enabled=True,
                ),
            ]
        )
        await session.flush()
        session.add_all(
            [
                LlmCredentialModelAvailability(
                    provider_id=primary_provider_id,
                    credential_id=primary_credential.id,
                    model_id=primary_model_id,
                    available=primary_available,
                    source="remote",
                ),
                LlmCredentialModelAvailability(
                    provider_id=other_provider_id,
                    credential_id=other_credential.id,
                    model_id=other_model_id,
                    available=True,
                    source="remote",
                ),
            ]
        )
        await session.commit()

    return _RegistryRoutes(
        primary=LlmRouteRef(
            provider_id=primary_provider_id,
            credential_id=primary_credential.id,
            model_id=primary_model_id,
        ),
        other_provider=LlmRouteRef(
            provider_id=other_provider_id,
            credential_id=other_credential.id,
            model_id=other_model_id,
        ),
    )


def _model_route_payload(route: LlmRouteRef) -> dict[str, str]:
    return {
        "providerId": str(route.provider_id),
        "credentialId": str(route.credential_id),
        "modelId": str(route.model_id),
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
        assert [(message.role, message.content) for message in messages] == [
            (ChatMessageRole.human, "Admit this route")
        ]

        [human] = messages
        async with session_factory() as session:
            stored_context = await session.scalar(
                select(ChatMessage.turn_context_json).where(ChatMessage.id == human.id)
            )
        admitted_route = TurnContextSnapshot.from_metadata(
            stored_context
        ).requested_model_route
        assert admitted_route is not None
        assert (
            admitted_route.provider_id,
            admitted_route.credential_id,
            admitted_route.model_id,
            admitted_route.remote_model_id,
        ) == (
            routes.primary.provider_id,
            routes.primary.credential_id,
            routes.primary.model_id,
            "chat-primary-model",
        )
    finally:
        await _cancel_and_close(app, thread_id, response)


@pytest.mark.parametrize(
    ("route_case", "expected_error"),
    [
        ("disabled", ConflictError),
        ("missing", NotFoundError),
        ("cross_provider", NotFoundError),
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
        primary_available=route_case != "disabled",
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
        rejected_route = LlmRouteRef(
            provider_id=routes.primary.provider_id,
            credential_id=routes.primary.credential_id,
            model_id=uuid4(),
        )
    elif route_case == "cross_provider":
        rejected_route = LlmRouteRef(
            provider_id=routes.primary.provider_id,
            credential_id=routes.primary.credential_id,
            model_id=routes.other_provider.model_id,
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
        assert [(message.role, message.content) for message in messages] == [
            (ChatMessageRole.human, "First admitted route")
        ]
        assert model.calls["Rejected route change"] == 0

        [human] = messages
        async with session_factory() as session:
            stored_context = await session.scalar(
                select(ChatMessage.turn_context_json).where(ChatMessage.id == human.id)
            )
        admitted_route = TurnContextSnapshot.from_metadata(
            stored_context
        ).requested_model_route
        assert admitted_route is not None
        assert admitted_route.model_id == routes.primary.model_id
        assert admitted_route.model_id != routes.other_provider.model_id
    finally:
        await _cancel_and_close(app, thread_id, first_response)
