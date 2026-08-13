from __future__ import annotations

import asyncio
from types import SimpleNamespace

import litellm
import pytest
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_litellm import ChatLiteLLM

from app.chat.agent.chat_model import (
    OpenRouterChatLiteLLM,
    ProviderRetryChatLiteLLM,
    create_chat_model as create_resolved_chat_model,
)
from app.chat.agent.provider_retry import PROVIDER_MODEL_CALL_MAX_ATTEMPTS
from app.chat.agent.zai_chat_model import ZaiChatModel
from app.core.config import Settings
from app.llm_registry.task_routing import ResolvedLlmRoute
from tests.app.chat_agent_helpers import _pdf_chat_context


def _chat_model_context(**overrides):
    return _pdf_chat_context(
        project_id="9db6430f-139d-4c7d-a5ea-1659c16fe3d4",
        **overrides,
    )


def _resolved_route(
    *,
    model: str = "test-model",
    api_key: str | None = "key",
    provider: str = "openai",
    base_url: str = "https://api.openai.com/v1",
    reasoning_effort: str | None = None,
    adapter_family: str | None = None,
) -> ResolvedLlmRoute:
    return ResolvedLlmRoute(
        provider_id=None,
        credential_id=None,
        model_id=None,
        provider_slug=provider,
        adapter_family=adapter_family or provider,
        remote_model_id=model,
        base_url=base_url,
        authentication_kind="api_key",
        secret_json={} if api_key is None else {"api_key": api_key},
        reasoning_effort=reasoning_effort,
        source="environment",
    )


def create_chat_model(
    *,
    settings: Settings,
    context=None,
    model_name: str | None = None,
    **kwargs,
):
    """Adapt historical factory cases to the canonical resolved-route input."""

    if kwargs:
        return create_resolved_chat_model(settings=settings, **kwargs)
    route = None
    if context is not None:
        route = context["agentRuntimeOverride"].resolved_route
    if route is None:
        route = _resolved_route(
            model=model_name or settings.llm_model or "",
            api_key=settings.llm_api_key,
            provider=settings.llm_provider or "",
            base_url=settings.llm_base_url or "",
            reasoning_effort=settings.llm_reasoning_effort,
        )
    return create_resolved_chat_model(route=route, settings=settings)


def _assert_credential_not_rendered(value: object, credential: str) -> None:
    for rendered in (repr(value), str(value)):
        if credential in rendered:
            raise AssertionError("Credential appeared in an object representation.")


def _assert_raw_credential(actual: object, expected: str) -> None:
    if actual != expected:
        raise AssertionError("Provider received an incorrect credential.")


def test_pdf_chat_test_controls_are_not_product_settings() -> None:
    assert {"pdf_chat_test_mode", "stub_assistant_message"}.isdisjoint(
        Settings.model_fields
    )


@pytest.mark.parametrize(
    "model",
    (
        ProviderRetryChatLiteLLM(
            model="openai/test-model",
            api_key="provider-repr-credential-sentinel",
            openai_api_key="provider-repr-credential-sentinel",
            azure_api_key="provider-repr-credential-sentinel",
            anthropic_api_key="provider-repr-credential-sentinel",
            replicate_api_key="provider-repr-credential-sentinel",
            cohere_api_key="provider-repr-credential-sentinel",
            openrouter_api_key="provider-repr-credential-sentinel",
        ),
        OpenRouterChatLiteLLM(
            model="openrouter/test-model",
            api_key="openrouter-repr-credential-sentinel",
            openai_api_key="openrouter-repr-credential-sentinel",
            azure_api_key="openrouter-repr-credential-sentinel",
            anthropic_api_key="openrouter-repr-credential-sentinel",
            replicate_api_key="openrouter-repr-credential-sentinel",
            cohere_api_key="openrouter-repr-credential-sentinel",
            openrouter_api_key="openrouter-repr-credential-sentinel",
        ),
        ZaiChatModel(
            model="glm-test",
            api_key="zai-repr-credential-sentinel",
            base_url="https://api.z.ai/api/paas/v4/",
            request_timeout=10,
        ),
    ),
    ids=("litellm", "openrouter", "zai"),
)
def test_chat_model_credentials_are_representation_safe(model) -> None:
    credential = model.api_key
    assert credential is not None

    _assert_credential_not_rendered(model, credential)
    if model.model not in repr(model):
        raise AssertionError("Non-secret model configuration was hidden.")


def test_litellm_provider_boundary_receives_raw_credential() -> None:
    credential = "litellm-provider-boundary-credential-sentinel"
    model = ProviderRetryChatLiteLLM(
        model="openai/test-model",
        api_key=credential,
    )
    provider_client = SimpleNamespace()
    model.client = provider_client

    model._create_message_dicts([HumanMessage(content="test")], stop=None)

    _assert_raw_credential(provider_client.api_key, credential)
    _assert_credential_not_rendered(model, credential)


@pytest.mark.parametrize(
    ("model_type", "model_name", "provider", "api_base"),
    (
        (
            ProviderRetryChatLiteLLM,
            "openai/test-model",
            "openai",
            "https://openai.example.test/v1",
        ),
        (
            OpenRouterChatLiteLLM,
            "openrouter/test-model",
            "openrouter",
            "https://openrouter.example.test/v1",
        ),
    ),
    ids=("litellm", "openrouter"),
)
async def test_litellm_dispatch_modes_receive_model_owned_credential(
    model_type,
    model_name: str,
    provider: str,
    api_base: str,
) -> None:
    credential = f"{provider}-all-dispatch-modes-credential-sentinel"
    calls: list[tuple[str, bool, object, dict[str, object]]] = []

    def response() -> dict[str, object]:
        return {
            "choices": [
                {
                    "message": {"role": "assistant", "content": "done"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {},
        }

    class ProviderClient:
        def completion(self, **kwargs):
            calls.append(("sync", kwargs["stream"], kwargs["api_key"], kwargs))
            if kwargs["stream"]:
                return iter(({"choices": []},))
            return response()

        async def acompletion(self, **kwargs):
            calls.append(("async", kwargs["stream"], kwargs["api_key"], kwargs))
            if kwargs["stream"]:

                async def stream():
                    yield {"choices": []}

                return stream()
            return response()

    model = model_type(
        model=model_name,
        api_key=credential,
        api_base=api_base,
        custom_llm_provider=provider,
        request_timeout=31,
        streaming=False,
        stream_options={"include_usage": True},
        extra_headers={"X-Test-Route": provider},
        model_kwargs={"drop_params": True, "reasoning_effort": "low"},
    )
    model.client = ProviderClient()

    sync_result = model._generate([HumanMessage(content="sync")], stream=False)
    list(model._stream([HumanMessage(content="sync stream")]))
    async_result = await model._agenerate(
        [HumanMessage(content="async")],
        stream=False,
    )
    [chunk async for chunk in model._astream([HumanMessage(content="async stream")])]

    assert sync_result.generations[0].message.content == "done"
    assert async_result.generations[0].message.content == "done"
    assert [(kind, streaming) for kind, streaming, _, _ in calls] == [
        ("sync", False),
        ("sync", True),
        ("async", False),
        ("async", True),
    ]
    for _, _, actual_credential, options in calls:
        _assert_raw_credential(actual_credential, credential)
        assert options["model"] == model_name
        assert options["api_base"] == api_base
        assert options["custom_llm_provider"] == provider
        assert options["timeout"] == 31
        assert options["max_retries"] == 0
        assert options["drop_params"] is True
        assert options["reasoning_effort"] == "low"
        assert options["extra_headers"] == {"X-Test-Route": provider}
    _assert_credential_not_rendered(model, credential)


async def test_concurrent_litellm_streams_dispatch_each_run_owned_credential(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    credentials = {
        "openai/run-a": "concurrent-run-a-credential-sentinel",
        "anthropic/run-b": "concurrent-run-b-credential-sentinel",
    }
    first_provider_entered = asyncio.Event()
    second_provider_entered = asyncio.Event()
    calls: dict[str, dict[str, object]] = {}

    async def capture_acompletion(**kwargs):
        route = kwargs["model"]
        if route == "openai/run-a":
            first_provider_entered.set()
            await asyncio.wait_for(second_provider_entered.wait(), timeout=2)
        elif route == "anthropic/run-b":
            if not first_provider_entered.is_set():
                raise AssertionError("Second provider call entered before the first.")
            second_provider_entered.set()
        else:
            raise AssertionError("Unexpected provider route reached the boundary.")
        calls[route] = {
            "api_key": kwargs["api_key"],
            "shared_api_key": litellm.api_key,
            "api_base": kwargs["api_base"],
            "custom_llm_provider": kwargs["custom_llm_provider"],
            "timeout": kwargs["timeout"],
            "stream": kwargs["stream"],
            "stream_options": kwargs["stream_options"],
            "max_retries": kwargs["max_retries"],
            "drop_params": kwargs["drop_params"],
        }

        async def stream():
            yield {"choices": []}

        return stream()

    for attribute in (
        "api_base",
        "api_key",
        "organization",
        "extra_headers",
        "openai_key",
        "azure_key",
        "anthropic_key",
        "replicate_key",
        "cohere_key",
        "openrouter_key",
    ):
        monkeypatch.setattr(
            litellm,
            attribute,
            getattr(litellm, attribute, None),
            raising=False,
        )
    monkeypatch.setattr(litellm, "acompletion", capture_acompletion)
    first = ProviderRetryChatLiteLLM(
        model="openai/run-a",
        api_key=credentials["openai/run-a"],
        api_base="https://run-a.example.test/v1",
        custom_llm_provider="openai",
        request_timeout=11,
        streaming=True,
        stream_options={"include_usage": True},
        model_kwargs={"drop_params": True},
    )
    second = ProviderRetryChatLiteLLM(
        model="anthropic/run-b",
        api_key=credentials["anthropic/run-b"],
        api_base="https://run-b.example.test/v1",
        custom_llm_provider="anthropic",
        request_timeout=22,
        streaming=True,
        stream_options={"include_usage": True},
        model_kwargs={"drop_params": True},
    )
    if first.client is not litellm or second.client is not litellm:
        raise AssertionError("Models did not retain the shared LiteLLM client.")

    async def consume(model: ProviderRetryChatLiteLLM) -> None:
        [chunk async for chunk in model._astream([HumanMessage(content="test")])]

    await asyncio.gather(consume(first), consume(second))

    if set(calls) != set(credentials):
        raise AssertionError("Provider calls did not reach both configured routes.")
    for route, expected_credential in credentials.items():
        _assert_raw_credential(calls[route]["api_key"], expected_credential)
    _assert_raw_credential(
        calls["openai/run-a"]["shared_api_key"],
        credentials["anthropic/run-b"],
    )
    assert calls["openai/run-a"] | {"api_key": None, "shared_api_key": None} == {
        "api_key": None,
        "shared_api_key": None,
        "api_base": "https://run-a.example.test/v1",
        "custom_llm_provider": "openai",
        "timeout": 11,
        "stream": True,
        "stream_options": {"include_usage": True},
        "max_retries": 0,
        "drop_params": True,
    }
    assert calls["anthropic/run-b"] | {
        "api_key": None,
        "shared_api_key": None,
    } == {
        "api_key": None,
        "shared_api_key": None,
        "api_base": "https://run-b.example.test/v1",
        "custom_llm_provider": "anthropic",
        "timeout": 22,
        "stream": True,
        "stream_options": {"include_usage": True},
        "max_retries": 0,
        "drop_params": True,
    }


def test_zai_provider_boundary_receives_raw_credential() -> None:
    credential = "zai-provider-boundary-credential-sentinel"
    model = ZaiChatModel(
        model="glm-test",
        api_key=credential,
        base_url="https://api.z.ai/api/paas/v4/",
        request_timeout=10,
    )

    payload = model._request_payload(
        [HumanMessage(content="test")],
        stop=None,
        stream=False,
    )

    _assert_raw_credential(payload["api_key"], credential)


def test_create_chat_model_requires_llm_configuration() -> None:
    with pytest.raises(ValueError, match="API key"):
        create_resolved_chat_model(
            route=_resolved_route(api_key=None),
            settings=Settings(
                _env_file=None,
            ),
        )

    with pytest.raises(TypeError, match="route"):
        create_resolved_chat_model(settings=Settings(_env_file=None))  # type: ignore[call-arg]


def test_create_chat_model_rejects_legacy_model_keyword() -> None:
    with pytest.raises(TypeError, match="unexpected keyword argument 'model'"):
        create_chat_model(  # type: ignore[call-arg]
            model="model",
            settings=Settings(
                llm_api_key="key",
                llm_provider="openai",
                llm_base_url="http://litellm.local/v1",
            ),
        )


def test_create_chat_model_builds_openai_chat_model() -> None:
    model = create_chat_model(
        context=_chat_model_context(
            agent_model="zai-org/GLM-5.5",
            agent_api_key="key",
            agent_provider="openai",
            agent_base_url="http://litellm.local/v1",
        ),
        settings=Settings(
            llm_model="zai-org/GLM-5.5",
            llm_api_key="key",
            llm_provider="openai",
            llm_base_url="http://litellm.local/v1",
        ),
    )

    assert isinstance(model, ChatLiteLLM)
    assert model.model == "zai-org/GLM-5.5"
    assert model.api_key == "key"
    assert model.api_base == "http://litellm.local/v1"
    assert model.custom_llm_provider == "openai"
    assert model.request_timeout == 1200.0
    assert model.temperature is None
    assert isinstance(model, ProviderRetryChatLiteLLM)
    assert model.max_retries == 0
    assert model.maximum_attempts == PROVIDER_MODEL_CALL_MAX_ATTEMPTS
    assert model.streaming is True
    assert model.extra_headers is None
    assert model.model_kwargs == {"drop_params": True}


@pytest.mark.parametrize(
    "case",
    [
        pytest.param(
            {
                "context": {
                    "agent_model": "glm-5.1",
                    "agent_api_key": "key",
                    "agent_provider": "zai",
                    "agent_base_url": "https://api.z.ai/api/paas/v4/",
                },
                "settings": {
                    "llm_model": "fallback",
                    "llm_api_key": "fallback",
                    "llm_provider": "openai",
                    "llm_base_url": "http://fallback.local/v1",
                },
                "expected_class": ZaiChatModel,
                "expected_model": "glm-5.1",
                "expected_base_url": "https://api.z.ai/api/paas/v4/",
                "expected_extra_body": {
                    "thinking": {"type": "enabled", "clear_thinking": False}
                },
            },
            id="zai-provider",
        ),
        pytest.param(
            {
                "context": {
                    "agent_model": "glm-5.1",
                    "agent_api_key": "key",
                    "agent_provider": "openai",
                    "agent_base_url": "https://api.z.ai/api/paas/v4/",
                    "agent_reasoning_effort": "none",
                },
                "settings": {
                    "llm_model": "fallback",
                    "llm_api_key": "fallback",
                    "llm_provider": "openai",
                    "llm_base_url": "http://fallback.local/v1",
                },
                "expected_class": ZaiChatModel,
                "expected_model": "glm-5.1",
                "expected_base_url": "https://api.z.ai/api/paas/v4/",
                "expected_extra_body": {"thinking": {"type": "disabled"}},
            },
            id="zai-base-url",
        ),
        pytest.param(
            {
                "context": {
                    "agent_model": "moonshotai/kimi-k2",
                    "agent_api_key": "key",
                    "agent_provider": "moonshot",
                    "agent_base_url": "https://api.moonshot.ai/v1",
                },
                "settings": {
                    "llm_model": "fallback",
                    "llm_api_key": "fallback",
                    "llm_provider": "openai",
                    "llm_base_url": "http://fallback.local/v1",
                },
                "expected_class": ChatLiteLLM,
                "expected_provider": "moonshot",
                "expected_model": "moonshotai/kimi-k2",
                "expected_base_url": "https://api.moonshot.ai/v1",
                "expected_model_kwargs": {"drop_params": True},
            },
            id="explicit-frontend-provider",
        ),
        pytest.param(
            {
                "context": {
                    "agent_model": "google/gemma-4-26b-a4b-it:free",
                    "agent_api_key": "key",
                    "agent_provider": "openrouter",
                    "agent_base_url": "https://openrouter.ai/api/v1",
                    "agent_reasoning_effort": "high",
                },
                "settings": {"llm_model": "fallback", "llm_api_key": "fallback"},
                "expected_class": OpenRouterChatLiteLLM,
                "expected_provider": "openrouter",
                "expected_model": "google/gemma-4-26b-a4b-it:free",
                "expected_base_url": "https://openrouter.ai/api/v1",
                "expected_model_kwargs": {
                    "reasoning_effort": "high",
                    "drop_params": True,
                },
            },
            id="openrouter-explicit-reasoning",
        ),
        pytest.param(
            {
                "context": {
                    "agent_model": "openrouter/google/gemma-4-26b-a4b-it:free",
                    "agent_api_key": "key",
                    "agent_provider": "openrouter",
                    "agent_base_url": "https://openrouter.ai/api/v1",
                },
                "settings": {
                    "llm_model": "fallback",
                    "llm_api_key": "fallback",
                    "llm_provider": "openai",
                    "llm_base_url": "http://fallback.local/v1",
                },
                "expected_class": OpenRouterChatLiteLLM,
                "expected_provider": "openrouter",
                "expected_model": "openrouter/google/gemma-4-26b-a4b-it:free",
                "expected_base_url": "https://openrouter.ai/api/v1",
                "expected_model_kwargs": {"drop_params": True},
            },
            id="openrouter-prefixed-model",
        ),
        pytest.param(
            {
                "context": {
                    "agent_model": "openrouter/elephant-alpha",
                    "agent_api_key": "key",
                    "agent_provider": "openrouter",
                    "agent_base_url": "https://openrouter.ai/api/v1",
                },
                "settings": {
                    "llm_model": "fallback",
                    "llm_api_key": "fallback",
                    "llm_provider": "openai",
                    "llm_base_url": "http://fallback.local/v1",
                },
                "expected_class": OpenRouterChatLiteLLM,
                "expected_provider": "openrouter",
                "expected_model": "openrouter/elephant-alpha",
                "expected_base_url": "https://openrouter.ai/api/v1",
                "expected_model_kwargs": {"drop_params": True},
            },
            id="openrouter-native-model-id",
        ),
        pytest.param(
            {
                "context": {
                    "agent_model": "google/gemma-4-26b-a4b-it:free",
                    "agent_api_key": "key",
                    "agent_provider": "openrouter",
                    "agent_base_url": "https://openrouter.ai/api/v1",
                },
                "settings": {
                    "llm_model": "fallback",
                    "llm_api_key": "fallback",
                    "llm_provider": "openai",
                    "llm_base_url": "http://fallback.local/v1",
                },
                "expected_class": OpenRouterChatLiteLLM,
                "expected_provider": "openrouter",
                "expected_model": "google/gemma-4-26b-a4b-it:free",
                "expected_base_url": "https://openrouter.ai/api/v1",
                "expected_model_kwargs": {"drop_params": True},
            },
            id="openrouter-default-no-reasoning",
        ),
        pytest.param(
            {
                "context": {
                    "agent_model": "google/gemma-4-26b-a4b-it:free",
                    "agent_api_key": "key",
                    "agent_provider": "openai",
                    "agent_base_url": "https://openrouter.ai/api/v1",
                },
                "settings": {
                    "llm_model": "fallback",
                    "llm_api_key": "fallback",
                    "llm_provider": "openai",
                    "llm_base_url": "http://fallback.local/v1",
                },
                "expected_class": OpenRouterChatLiteLLM,
                "expected_provider": "openai",
                "expected_model": "google/gemma-4-26b-a4b-it:free",
                "expected_base_url": "https://openrouter.ai/api/v1",
                "expected_model_kwargs": {"drop_params": True},
            },
            id="openrouter-base-url-detection",
        ),
    ],
)
def test_create_chat_model_routes_configured_provider(case: dict[str, object]) -> None:
    model = create_chat_model(
        context=_chat_model_context(**case["context"]),
        settings=Settings(**case["settings"]),
    )

    assert isinstance(model, case["expected_class"])
    assert model.model == case["expected_model"]
    if isinstance(model, ZaiChatModel):
        assert model.api_key == "key"
        assert model.base_url == case["expected_base_url"]
        assert model.request_timeout == 1200.0
        assert model.maximum_attempts == PROVIDER_MODEL_CALL_MAX_ATTEMPTS
        assert model.extra_body == case["expected_extra_body"]
    else:
        assert isinstance(model, ProviderRetryChatLiteLLM)
        assert model.max_retries == 0
        assert model.maximum_attempts == PROVIDER_MODEL_CALL_MAX_ATTEMPTS
        assert model.custom_llm_provider == case["expected_provider"]
        assert model.api_base == case["expected_base_url"]
        assert model.model_kwargs == case["expected_model_kwargs"]


def test_create_chat_model_merges_raw_zai_extra_body() -> None:
    model = create_chat_model(
        settings=Settings(
            llm_model="glm-5.1",
            llm_api_key="key",
            llm_provider="zai",
            llm_base_url="https://api.z.ai/api/paas/v4/",
            llm_model_kwargs_json='{"top_p": 0.9}',
        )
    )

    assert isinstance(model, ZaiChatModel)
    assert model.extra_body == {
        "thinking": {"type": "enabled", "clear_thinking": False},
        "top_p": 0.9,
    }


def test_explicit_model_name_overrides_only_the_backend_model() -> None:
    model = create_chat_model(
        model_name="explicit-model",
        settings=Settings(
            llm_model="backend-model",
            llm_api_key="backend-key",
            llm_provider="openai",
            llm_base_url="http://backend.local/v1",
        ),
    )

    assert isinstance(model, ProviderRetryChatLiteLLM)
    assert model.model == "explicit-model"
    assert model.api_key == "backend-key"
    assert model.custom_llm_provider == "openai"
    assert model.api_base == "http://backend.local/v1"


def test_complete_frontend_route_precedes_explicit_model_name() -> None:
    model = create_chat_model(
        model_name="explicit-model",
        context=_chat_model_context(
            agent_model="frontend-model",
            agent_provider="openai",
            agent_base_url="https://frontend.example.test/v1",
        ),
        settings=Settings(
            llm_model="backend-model",
            llm_api_key="backend-key",
            llm_provider="openrouter",
            llm_base_url="https://openrouter.ai/api/v1",
        ),
    )

    assert isinstance(model, ProviderRetryChatLiteLLM)
    assert model.model == "frontend-model"
    assert model.custom_llm_provider == "openai"
    assert model.api_base == "https://frontend.example.test/v1"


def test_api_key_only_override_keeps_backend_route() -> None:
    model = create_chat_model(
        context=_chat_model_context(agent_api_key="frontend-key"),
        settings=Settings(
            llm_model="backend-model",
            llm_api_key="backend-key",
            llm_provider="openai",
            llm_base_url="http://backend.local/v1",
        ),
    )

    assert isinstance(model, ProviderRetryChatLiteLLM)
    assert model.model == "backend-model"
    assert model.api_key == "backend-key"
    assert model.custom_llm_provider == "openai"
    assert model.api_base == "http://backend.local/v1"


def test_reasoning_only_override_keeps_backend_route() -> None:
    model = create_chat_model(
        context=_chat_model_context(agent_reasoning_effort="high"),
        settings=Settings(
            llm_model="backend-model",
            llm_api_key="backend-key",
            llm_provider="openai",
            llm_base_url="http://backend.local/v1",
            llm_reasoning_effort="low",
        ),
    )

    assert isinstance(model, ProviderRetryChatLiteLLM)
    assert model.model == "backend-model"
    assert model.custom_llm_provider == "openai"
    assert model.api_base == "http://backend.local/v1"
    assert model.model_kwargs == {
        "reasoning_effort": "low",
        "drop_params": True,
    }


def test_create_chat_model_rejects_auto_provider() -> None:
    with pytest.raises(ValueError, match="Provider must be explicit"):
        create_chat_model(
            context=_chat_model_context(
                agent_model="openrouter/google/gemma-4-26b-a4b-it:free",
                agent_api_key="key",
                agent_provider="auto",
                agent_base_url="https://openrouter.ai/api/v1",
            ),
            settings=Settings(
                llm_model="fallback",
                llm_api_key="fallback",
                llm_provider="openai",
                llm_base_url="http://fallback.local/v1",
            ),
        )


@pytest.mark.parametrize("provider", ["openai_compatible"])
def test_create_chat_model_rejects_legacy_frontend_provider_names(
    provider: str,
) -> None:
    with pytest.raises(ValueError, match="Unsupported LLM provider"):
        create_chat_model(
            context=_chat_model_context(
                agent_model="gpt-5-mini",
                agent_api_key="key",
                agent_provider=provider,
                agent_base_url="https://api.openai.com/v1",
            ),
            settings=Settings(
                llm_model="fallback",
                llm_api_key="fallback",
                llm_provider="openai",
                llm_base_url="http://fallback.local/v1",
            ),
        )


@pytest.mark.parametrize("provider", ["openai_compatible"])
def test_create_chat_model_rejects_legacy_backend_provider_names(
    provider: str,
) -> None:
    with pytest.raises(ValueError, match="Unsupported LLM provider"):
        create_chat_model(
            settings=Settings(
                llm_model="gpt-5-mini",
                llm_api_key="key",
                llm_provider=provider,
                llm_base_url="https://api.openai.com/v1",
            ),
        )


def test_create_chat_model_supports_litellm_native_reasoning_settings() -> None:
    model = create_chat_model(
        context=_chat_model_context(
            agent_model="gpt-5-mini",
            agent_api_key="key",
            agent_provider="openai",
            agent_base_url="https://api.openai.com/v1",
            agent_reasoning_effort="low",
        ),
        settings=Settings(
            llm_model="fallback",
            llm_api_key="fallback",
            llm_provider="openai",
            llm_base_url="http://fallback.local/v1",
        ),
    )

    assert isinstance(model, ChatLiteLLM)
    assert model.model_kwargs == {
        "reasoning_effort": "low",
        "drop_params": True,
    }


def test_openrouter_chat_model_preserves_text_messages_and_nulls_tool_calls() -> None:
    model = create_chat_model(
        context=_chat_model_context(
            agent_model="google/gemma-4-26b-a4b-it:free",
            agent_api_key="key",
            agent_provider="openrouter",
            agent_base_url="https://openrouter.ai/api/v1",
        ),
        settings=Settings(
            llm_model="fallback",
            llm_api_key="fallback",
            llm_provider="openai",
            llm_base_url="http://fallback.local/v1",
        ),
    )

    assert isinstance(model, OpenRouterChatLiteLLM)
    messages, _ = model._create_message_dicts(
        [
            SystemMessage(content="system"),
            HumanMessage(content="question"),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call-read",
                        "name": "read_file",
                        "args": {"document_id": "doc-1"},
                    }
                ],
            ),
            ToolMessage(content='{"ok": true}', tool_call_id="call-read"),
            AIMessage(content=""),
            HumanMessage(content=["hello", {"type": "text", "text": "world"}]),
        ],
        stop=None,
    )

    assert messages[0]["content"] == "system"
    assert messages[1]["content"] == "question"
    assert messages[2]["content"] is None
    assert messages[3]["content"] == '{"ok": true}'
    assert messages[4]["content"] == ""
    assert messages[5]["content"] == [
        {"type": "text", "text": "hello"},
        {"type": "text", "text": "world"},
    ]


def test_create_chat_model_can_enable_explicit_thinking() -> None:
    model = create_chat_model(
        settings=Settings(
            llm_model="gpt-5-mini",
            llm_api_key="key",
            llm_provider="openai",
            llm_base_url="https://api.openai.com/v1",
            llm_reasoning_effort="high",
            llm_thinking_enabled=True,
        )
    )

    assert isinstance(model, ChatLiteLLM)
    assert model.model_kwargs == {
        "reasoning_effort": "high",
        "thinking": {"type": "enabled"},
        "drop_params": True,
    }


@pytest.mark.parametrize(
    "raw_kwargs",
    [
        '{"reasoning_effort": "high"}',
        '{"thinking": {"type": "enabled"}}',
    ],
)
def test_create_chat_model_rejects_raw_continuation_overrides(
    raw_kwargs: str,
) -> None:
    with pytest.raises(ValueError, match="continuation-sensitive"):
        create_chat_model(
            settings=Settings(
                llm_model="openrouter/google/gemma-4-26b-a4b-it:free",
                llm_api_key="key",
                llm_provider="openrouter",
                llm_base_url="https://openrouter.ai/api/v1",
                llm_reasoning_effort="low",
                llm_model_kwargs_json=raw_kwargs,
            )
        )


def test_create_chat_model_rejects_unknown_reasoning_values() -> None:
    with pytest.raises(ValueError, match="Unsupported reasoning effort"):
        create_chat_model(
            settings=Settings(
                llm_model="gpt-5-mini",
                llm_api_key="key",
                llm_provider="openai",
                llm_base_url="https://api.openai.com/v1",
                llm_reasoning_effort="extreme",
            )
        )
