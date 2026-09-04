from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from time import perf_counter
from typing import Any
from uuid import UUID, uuid4

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from app.chat.initial_title import (
    INITIAL_TITLE_INPUT_MAX_CHARS,
    INITIAL_TITLE_MAX_OUTPUT_TOKENS,
    INITIAL_TITLE_TIMEOUT_SECONDS,
    InitialChatTitleService,
    InitialTitleGenerationRequest,
    initial_title_prompt,
    normalize_generated_title,
)
from app.chat.repository import (
    CHAT_TITLE_SOURCE_FALLBACK,
    CHAT_TITLE_SOURCE_GENERATED,
    CHAT_TITLE_SOURCE_MANUAL,
    CHAT_TITLE_SOURCE_METADATA_KEY,
    ChatRepository,
)
from app.core.config import Settings
from app.llm_registry.contracts import ApiKeySecret
from app.llm_registry.route_authority import LlmTaskRouter
from app.llm_registry.task_routing import ResolvedLlmRoute


def _route(model: str) -> ResolvedLlmRoute:
    return ResolvedLlmRoute(
        provider_slug=f"provider-{model}",
        adapter_family="openai",
        remote_model_id=model,
        base_url="https://example.test/v1",
        api_key_secret=ApiKeySecret("test-secret"),
    )


class _NoopMutationAuthority:
    @asynccontextmanager
    async def local_chat_mutation(self) -> AsyncIterator[None]:
        yield


type _ModelOutcome = AIMessage | Exception | Callable[[], Awaitable[AIMessage]]


@dataclass
class _ScriptedModelFactory:
    outcomes: dict[str, _ModelOutcome]
    requested_models: list[str] = field(default_factory=list)
    streaming_values: list[bool] = field(default_factory=list)
    bind_values: list[dict[str, Any]] = field(default_factory=list)
    messages: list[list[HumanMessage]] = field(default_factory=list)

    def __call__(
        self,
        *,
        route: ResolvedLlmRoute,
        settings: Settings,
        streaming: bool,
    ) -> _ScriptedModel:
        del settings
        self.requested_models.append(route.remote_model_id)
        self.streaming_values.append(streaming)
        return _ScriptedModel(self, route.remote_model_id)


class _ScriptedModel:
    def __init__(self, owner: _ScriptedModelFactory, model: str) -> None:
        self._owner = owner
        self._model = model

    def bind(self, **kwargs: Any) -> _ScriptedModel:
        self._owner.bind_values.append(kwargs)
        return self

    async def ainvoke(self, messages: list[HumanMessage]) -> AIMessage:
        self._owner.messages.append(messages)
        outcome = self._owner.outcomes[self._model]
        if isinstance(outcome, Exception):
            raise outcome
        if callable(outcome):
            return await outcome()
        return outcome


def _service(
    session_factory,
    model_factory: _ScriptedModelFactory,
    *,
    mutation_authority: Any | None = None,
    timeout_seconds: float = 1,
) -> InitialChatTitleService:
    return InitialChatTitleService(
        session_factory,
        mutation_authority or _NoopMutationAuthority(),
        settings=Settings(_env_file=None),
        model_factory=model_factory,
        timeout_seconds=timeout_seconds,
    )


def test_initial_title_prompt_uses_only_trimmed_first_5000_characters() -> None:
    seed = "α\n" + "x" * (INITIAL_TITLE_INPUT_MAX_CHARS - 2)
    omitted_tail = "DO_NOT_SEND_THIS_SUFFIX"
    prompt = initial_title_prompt(f" \n{seed}{omitted_tail}\n ")

    delimited = prompt.split("<user_message>\n", 1)[1].split("\n</user_message>", 1)[0]

    assert delimited == seed
    assert len(delimited) == INITIAL_TITLE_INPUT_MAX_CHARS
    assert omitted_tail not in prompt
    assert "α\n" in delimited


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (
            "<think>private chain</think>\n\nTitle: `Linear   Algebra`\nExplanation",
            "Linear Algebra",
        ),
        (
            "<analysis>first</analysis>\n<thinking>second</thinking>\n\n"
            '  "Title: Spectral sequences"  \nignored second line',
            "Spectral sequences",
        ),
        (
            "\n\n   ‘Compactness and Tychonoff’\nMore detail",
            "Compactness and Tychonoff",
        ),
        ("TITLE:   'Euler–Lagrange equations'", "Euler–Lagrange equations"),
    ],
)
def test_normalize_generated_title_applies_closed_one_line_policy(
    raw: str,
    expected: str,
) -> None:
    assert normalize_generated_title(raw) == expected


def test_normalize_generated_title_accepts_51_but_rejects_database_overflow() -> None:
    assert normalize_generated_title("x" * 51) == "x" * 51
    assert normalize_generated_title("x" * 255) == "x" * 255
    assert normalize_generated_title("x" * 256) is None
    assert normalize_generated_title(" \n\t ") is None


def test_production_title_operation_budget_is_sixty_seconds(session_factory) -> None:
    service = InitialChatTitleService(
        session_factory,
        _NoopMutationAuthority(),
        settings=Settings(_env_file=None, llm_timeout_seconds=120),
        model_factory=_ScriptedModelFactory({}),
    )

    assert INITIAL_TITLE_TIMEOUT_SECONDS == 60.0
    assert service._timeout_seconds == 60.0
    assert service._model_settings.llm_timeout_seconds == 60.0


async def test_title_route_discovery_uses_a_title_owned_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    title_session = object()
    opened = 0

    @asynccontextmanager
    async def title_session_factory():
        nonlocal opened
        opened += 1
        yield title_session

    configured = _route("configured")
    fallback = _route("chat")

    async def resolve_configured(router, task_kind, **_kwargs):
        assert router.session is title_session
        assert task_kind.value == "title_generation"
        return configured

    monkeypatch.setattr(
        LlmTaskRouter,
        "resolve_optional_selection_route",
        resolve_configured,
    )
    service = _service(
        title_session_factory,
        _ScriptedModelFactory({}),
    )

    routes = await service._resolve_routes(
        InitialTitleGenerationRequest(
            thread_id=uuid4(),
            message="Admitted message",
            fallback_route=fallback,
        )
    )

    assert opened == 1
    assert routes == (configured, fallback)


async def test_configured_route_lookup_failure_uses_exact_admitted_chat_route(
    session_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fallback = _route("admitted-chat")

    async def fail_configured_lookup(*_args, **_kwargs):
        raise RuntimeError("configured route lookup failed")

    monkeypatch.setattr(
        LlmTaskRouter,
        "resolve_optional_selection_route",
        fail_configured_lookup,
    )
    service = _service(session_factory, _ScriptedModelFactory({}))

    routes = await service._resolve_routes(
        InitialTitleGenerationRequest(
            thread_id=uuid4(),
            message="Use the already admitted route",
            fallback_route=fallback,
        )
    )

    assert routes == (fallback,)
    assert routes[0] is fallback


async def test_configured_failure_falls_through_to_chat_route_in_order(
    session_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    factory = _ScriptedModelFactory(
        {
            "configured": RuntimeError("configured provider failed"),
            "chat": AIMessage(content='Title: "Derived categories"\nExplanation'),
        }
    )
    service = _service(session_factory, factory)
    persisted: list[tuple[UUID, str]] = []

    async def persist(thread_id: UUID, title: str) -> bool:
        persisted.append((thread_id, title))
        return True

    monkeypatch.setattr(service, "_persist_title", persist)

    async def resolve_configured(_router, _task_kind, **_kwargs):
        return _route("configured")

    monkeypatch.setattr(
        LlmTaskRouter,
        "resolve_optional_selection_route",
        resolve_configured,
    )
    thread_id = uuid4()

    await service.generate(
        InitialTitleGenerationRequest(
            thread_id=thread_id,
            message="Explain the Zeta widget lemma",
            fallback_route=_route("chat"),
        )
    )

    assert factory.requested_models == ["configured", "chat"]
    assert factory.streaming_values == [False, False]
    assert factory.bind_values == [
        {"max_tokens": INITIAL_TITLE_MAX_OUTPUT_TOKENS},
        {"max_tokens": INITIAL_TITLE_MAX_OUTPUT_TOKENS},
    ]
    assert persisted == [(thread_id, "Derived categories")]
    assert all(len(messages) == 1 for messages in factory.messages)
    assert all(isinstance(messages[0], HumanMessage) for messages in factory.messages)


async def test_one_route_request_invokes_only_one_model(
    session_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    factory = _ScriptedModelFactory({"shared": AIMessage(content="One title")})
    service = _service(session_factory, factory)

    async def persist(_thread_id: UUID, _title: str) -> bool:
        return True

    monkeypatch.setattr(service, "_persist_title", persist)

    async def resolve_shared(_router, _task_kind, **_kwargs):
        return _route("shared")

    monkeypatch.setattr(
        LlmTaskRouter,
        "resolve_optional_selection_route",
        resolve_shared,
    )

    await service.generate(
        InitialTitleGenerationRequest(
            thread_id=uuid4(),
            message="One model route",
            fallback_route=_route("shared"),
        )
    )

    assert factory.requested_models == ["shared"]


async def test_timeout_is_shared_across_fallback_routes_and_retains_fallback(
    session_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def slow_unusable() -> AIMessage:
        await asyncio.sleep(0.025)
        return AIMessage(content="   ")

    async def never_finishes() -> AIMessage:
        await asyncio.Event().wait()
        raise AssertionError("unreachable")

    factory = _ScriptedModelFactory(
        {
            "configured": slow_unusable,
            "chat": never_finishes,
        }
    )
    service = _service(session_factory, factory, timeout_seconds=0.05)

    async def unexpected_persist(_thread_id: UUID, _title: str) -> bool:
        raise AssertionError("A timed-out title must not be persisted.")

    monkeypatch.setattr(service, "_persist_title", unexpected_persist)

    async def resolve_configured(_router, _task_kind, **_kwargs):
        return _route("configured")

    monkeypatch.setattr(
        LlmTaskRouter,
        "resolve_optional_selection_route",
        resolve_configured,
    )
    started_at = perf_counter()

    await asyncio.wait_for(
        service.generate(
            InitialTitleGenerationRequest(
                thread_id=uuid4(),
                message="Keep the provisional title",
                fallback_route=_route("chat"),
            )
        ),
        timeout=0.5,
    )

    assert factory.requested_models == ["configured", "chat"]
    assert perf_counter() - started_at < 0.2


async def test_provider_that_swallows_cancellation_cannot_persist_late_title(
    session_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider_started = asyncio.Event()
    cancellation_caught = asyncio.Event()

    async def cancellation_resistant_provider() -> AIMessage:
        provider_started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancellation_caught.set()
            return AIMessage(content="Late title")

    factory = _ScriptedModelFactory({"chat": cancellation_resistant_provider})
    service = _service(session_factory, factory)

    async def unexpected_persist(_thread_id: UUID, _title: str) -> bool:
        raise AssertionError("A cancelling title task must not persist.")

    monkeypatch.setattr(service, "_persist_title", unexpected_persist)

    async def resolve_none(_router, _task_kind, **_kwargs):
        return None

    monkeypatch.setattr(
        LlmTaskRouter,
        "resolve_optional_selection_route",
        resolve_none,
    )
    task = asyncio.create_task(
        service.generate(
            InitialTitleGenerationRequest(
                thread_id=uuid4(),
                message="Keep the provisional title",
                fallback_route=_route("chat"),
            )
        )
    )
    await asyncio.wait_for(provider_started.wait(), timeout=1)

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=1)

    assert cancellation_caught.is_set()


async def _create_fallback_thread(
    session_factory,
    app_factory,
    *,
    title: str = "Provisional title",
) -> tuple[UUID, int]:
    project_id = await app_factory.create_project()
    async with session_factory() as session:
        created = await ChatRepository(session).create_thread_idempotently(
            project_id=project_id,
            idempotency_key=f"initial-title-{uuid4()}",
            title=title,
        )
        metadata = dict(created.thread.metadata_json or {})
        assert metadata[CHAT_TITLE_SOURCE_METADATA_KEY] == CHAT_TITLE_SOURCE_FALLBACK
        metadata["unrelated"] = {"preserved": True}
        created.thread.metadata_json = metadata
        thread_id = created.thread.id
        canonical_revision = created.thread.canonical_revision
        await session.commit()
        return thread_id, canonical_revision


async def test_generated_title_conditionally_persists_without_revision_or_metadata_loss(
    session_factory,
    app_factory,
) -> None:
    thread_id, canonical_revision = await _create_fallback_thread(
        session_factory, app_factory
    )
    factory = _ScriptedModelFactory(
        {"chat": AIMessage(content="Generated conversation title")}
    )
    service = _service(session_factory, factory)

    await service.generate(
        InitialTitleGenerationRequest(
            thread_id=thread_id,
            message="A submitted first message",
            fallback_route=_route("chat"),
        )
    )

    async with session_factory() as session:
        thread = await ChatRepository(session).get_thread_basic(thread_id)

    assert thread is not None
    assert thread.title == "Generated conversation title"
    assert thread.canonical_revision == canonical_revision
    assert thread.metadata_json == {
        CHAT_TITLE_SOURCE_METADATA_KEY: CHAT_TITLE_SOURCE_GENERATED,
        "unrelated": {"preserved": True},
    }


async def test_delayed_title_before_injected_budget_is_persisted(
    session_factory,
    app_factory,
) -> None:
    thread_id, canonical_revision = await _create_fallback_thread(
        session_factory, app_factory
    )
    provider_started = asyncio.Event()
    release_provider = asyncio.Event()

    async def delayed_title() -> AIMessage:
        provider_started.set()
        await release_provider.wait()
        return AIMessage(content="Delayed generated title")

    service = _service(
        session_factory,
        _ScriptedModelFactory({"chat": delayed_title}),
        timeout_seconds=0.2,
    )
    generation = asyncio.create_task(
        service.generate(
            InitialTitleGenerationRequest(
                thread_id=thread_id,
                message="A submitted first message",
                fallback_route=_route("chat"),
            )
        )
    )
    await asyncio.wait_for(provider_started.wait(), timeout=1)
    await asyncio.sleep(0.025)
    assert not generation.done()
    release_provider.set()

    assert await asyncio.wait_for(generation, timeout=1) is True
    async with session_factory() as session:
        thread = await ChatRepository(session).get_thread_basic(thread_id)

    assert thread is not None
    assert thread.title == "Delayed generated title"
    assert thread.canonical_revision == canonical_revision


class _ManualRenameBeforeTitleAuthority:
    def __init__(self, session_factory, thread_id: UUID) -> None:
        self._session_factory = session_factory
        self._thread_id = thread_id

    @asynccontextmanager
    async def local_chat_mutation(self) -> AsyncIterator[None]:
        async with self._session_factory() as session:
            await ChatRepository(session).update_thread(
                self._thread_id,
                title="Manual title wins",
            )
            await session.commit()
        yield


async def test_manual_rename_wins_before_conditional_generated_write(
    session_factory,
    app_factory,
) -> None:
    thread_id, canonical_revision = await _create_fallback_thread(
        session_factory, app_factory
    )
    factory = _ScriptedModelFactory({"chat": AIMessage(content="Late generated title")})
    service = _service(
        session_factory,
        factory,
        mutation_authority=_ManualRenameBeforeTitleAuthority(
            session_factory, thread_id
        ),
    )

    await service.generate(
        InitialTitleGenerationRequest(
            thread_id=thread_id,
            message="A submitted first message",
            fallback_route=_route("chat"),
        )
    )

    async with session_factory() as session:
        thread = await ChatRepository(session).get_thread_basic(thread_id)

    assert thread is not None
    assert thread.title == "Manual title wins"
    assert thread.canonical_revision == canonical_revision
    assert thread.metadata_json is not None
    assert thread.metadata_json[CHAT_TITLE_SOURCE_METADATA_KEY] == (
        CHAT_TITLE_SOURCE_MANUAL
    )
    assert thread.metadata_json["unrelated"] == {"preserved": True}
