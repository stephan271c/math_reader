from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import httpx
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
    ProviderRetryChatOpenAI,
    ProviderRetryChatLiteLLM,
    create_chat_model,
)
from app.chat.agent.zai_chat_model import ZaiChatModel
from app.core.config import Settings
from app.llm_registry.contracts import ApiKeySecret
from app.llm_registry.task_routing import ResolvedLlmRoute
from doc_processing.llm_io.reasoning import ReasoningControlKind

RETRIES_AFTER_INITIAL = 2


def _resolved_route(
    *,
    model: str = "test-model",
    api_key: str | None = "key",
    provider: str = "openai",
    base_url: str = "https://api.openai.com/v1",
    reasoning_effort: str | None = None,
    reasoning_control_kind: ReasoningControlKind | None = None,
    adapter_family: str | None = None,
    api_protocol: str = "chat_completions",
) -> ResolvedLlmRoute:
    return ResolvedLlmRoute(
        provider_slug=provider,
        adapter_family=adapter_family or provider,
        remote_model_id=model,
        base_url=base_url,
        api_key_secret=ApiKeySecret(api_key or ""),
        api_protocol=api_protocol,
        reasoning_effort=reasoning_effort,
        reasoning_control_kind=reasoning_control_kind,
    )


def _assert_credential_not_rendered(value: object, credential: str) -> None:
    for rendered in (repr(value), str(value)):
        if credential in rendered:
            raise AssertionError("Credential appeared in an object representation.")


def _assert_raw_credential(actual: object, expected: str) -> None:
    if actual != expected:
        raise AssertionError("Provider received an incorrect credential.")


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

    assert not hasattr(provider_client, "api_key")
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
        retries_after_initial=RETRIES_AFTER_INITIAL,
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
    for _, streaming, actual_credential, options in calls:
        _assert_raw_credential(actual_credential, credential)
        assert options["model"] == model_name
        assert options["api_base"] == api_base
        assert options["custom_llm_provider"] == provider
        assert options["timeout"] == 31
        expected_retries = (
            {"max_retries": 0, "num_retries": 0}
            if streaming
            else (
                {"max_retries": RETRIES_AFTER_INITIAL}
                if provider == "openai"
                else {
                    "max_retries": 0,
                    "num_retries": RETRIES_AFTER_INITIAL,
                }
            )
        )
        assert {
            key: options[key]
            for key in ("max_retries", "num_retries")
            if key in options
        } == expected_retries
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
            "num_retries": kwargs["num_retries"],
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
    assert calls["openai/run-a"]["shared_api_key"] is None
    assert calls["openai/run-a"] | {"api_key": None, "shared_api_key": None} == {
        "api_key": None,
        "shared_api_key": None,
        "api_base": "https://run-a.example.test/v1",
        "custom_llm_provider": "openai",
        "timeout": 11,
        "stream": True,
        "stream_options": {"include_usage": True},
        "max_retries": 0,
        "num_retries": 0,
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
        "num_retries": 0,
        "drop_params": True,
    }


def test_responses_route_constructs_openai_adapter_with_protocol_options() -> None:
    model = create_chat_model(
        route=_resolved_route(
            model="muse-spark-1.2-contributor-free",
            provider="opencode",
            adapter_family="openai_compatible",
            base_url="https://opencode.ai/zen/v1",
            api_protocol="responses",
        ),
        settings=Settings(
            _env_file=None,
            llm_timeout_seconds=37,
            llm_retries_after_initial=7,
        ),
    )

    assert isinstance(model, ProviderRetryChatOpenAI)
    assert model.model_name == "muse-spark-1.2-contributor-free"
    assert model.openai_api_base == "https://opencode.ai/zen/v1"
    assert model.use_responses_api is True
    assert model.streaming is True
    assert model.max_retries == 0
    assert model.retries_after_initial == 7
    assert model.request_timeout == 37
    assert model.model_kwargs == {}


@pytest.mark.parametrize(
    ("api_protocol", "expected_type"),
    [
        ("chat_completions", ProviderRetryChatLiteLLM),
        ("responses", ProviderRetryChatOpenAI),
    ],
)
def test_title_mode_constructs_non_streaming_model(
    api_protocol: str,
    expected_type: type,
) -> None:
    model = create_chat_model(
        route=_resolved_route(
            provider="openai",
            adapter_family="openai",
            api_protocol=api_protocol,
        ),
        settings=Settings(_env_file=None),
        streaming=False,
    )

    assert isinstance(model, expected_type)
    assert model.streaming is False
    assert getattr(model, "stream_options", None) is None


@pytest.mark.parametrize("adapter_family", ["zai", "openrouter"])
def test_explicit_mismatch_can_construct_responses_on_compatible_provider_route(
    adapter_family: str,
) -> None:
    model = create_chat_model(
        route=_resolved_route(
            provider=adapter_family,
            adapter_family=adapter_family,
            base_url="https://provider.example/v1",
            api_protocol="responses",
        ),
        settings=Settings(_env_file=None),
    )

    assert isinstance(model, ProviderRetryChatOpenAI)
    assert model.use_responses_api is True
    assert model.openai_api_base == "https://provider.example/v1"


def test_opencode_chat_route_uses_compatible_litellm_adapter() -> None:
    model = create_chat_model(
        route=_resolved_route(
            model="zen-chat",
            provider="opencode",
            adapter_family="openai_compatible",
            base_url="https://opencode.ai/zen/v1",
            api_protocol="chat_completions",
        ),
        settings=Settings(_env_file=None),
    )

    assert isinstance(model, ProviderRetryChatLiteLLM)
    assert model.model == "zen-chat"
    assert model.custom_llm_provider == "custom_openai"
    assert model.api_base == "https://opencode.ai/zen/v1"


@pytest.mark.parametrize(
    ("provider", "base_url"),
    (
        ("deepseek", "https://api.deepseek.com"),
        ("xai", "https://api.x.ai/v1"),
        ("groq", "https://api.groq.com/openai/v1"),
        ("mistral", "https://api.mistral.ai/v1"),
        ("together_ai", "https://api.together.xyz/v1"),
        ("cerebras", "https://api.cerebras.ai/v1"),
    ),
)
async def test_key_based_catalog_provider_reaches_lazy_chat_completions_boundary(
    provider: str, base_url: str
) -> None:
    calls: list[dict[str, object]] = []

    class ProviderClient:
        async def acompletion(self, **kwargs):
            calls.append(kwargs)

            async def stream():
                yield {"choices": []}

            return stream()

    model = create_chat_model(
        route=_resolved_route(
            provider=provider,
            adapter_family="openai_compatible",
            base_url=base_url,
            api_protocol="chat_completions",
        ),
        settings=Settings(_env_file=None),
    )

    assert isinstance(model, ProviderRetryChatLiteLLM)
    assert model.custom_llm_provider == provider
    assert model.api_base == base_url
    assert model.streaming is True
    assert model.max_retries == 0
    assert model.retries_after_initial == RETRIES_AFTER_INITIAL
    model.client = ProviderClient()

    [chunk async for chunk in model._astream([HumanMessage(content="test")])]

    assert len(calls) == 1
    assert calls[0]["model"] == "test-model"
    assert calls[0]["api_base"] == base_url
    assert calls[0]["custom_llm_provider"] == provider
    assert calls[0]["stream"] is True
    assert calls[0]["max_retries"] == 0
    assert calls[0]["num_retries"] == 0


def test_responses_route_rejects_non_openai_adapter_before_request() -> None:
    with pytest.raises(ValueError, match="OpenAI-compatible provider route"):
        create_chat_model(
            route=_resolved_route(
                provider="anthropic",
                adapter_family="anthropic",
                api_protocol="responses",
            ),
            settings=Settings(_env_file=None),
        )


def test_responses_adapter_posts_to_responses_and_returns_langchain_chunks() -> None:
    requests: list[httpx.Request] = []
    response_base = {
        "id": "resp_test",
        "object": "response",
        "created_at": 0,
        "status": "completed",
        "error": None,
        "incomplete_details": None,
        "instructions": None,
        "max_output_tokens": None,
        "model": "muse-spark-1.2-contributor-free",
        "parallel_tool_calls": True,
        "previous_response_id": None,
        "reasoning": None,
        "store": False,
        "temperature": 1.0,
        "text": {"format": {"type": "text"}},
        "tool_choice": "auto",
        "tools": [],
        "top_p": 1.0,
        "truncation": "disabled",
        "user": None,
        "metadata": {},
    }
    item = {
        "id": "msg_test",
        "type": "message",
        "role": "assistant",
        "status": "completed",
        "content": [
            {"type": "output_text", "text": "hello", "annotations": [], "logprobs": []}
        ],
    }
    events = [
        {
            "type": "response.output_text.delta",
            "item_id": "msg_test",
            "output_index": 0,
            "content_index": 0,
            "delta": "hello",
            "logprobs": [],
        },
        {
            "type": "response.completed",
            "response": response_base
            | {
                "output": [item],
                "usage": {
                    "input_tokens": 1,
                    "output_tokens": 1,
                    "total_tokens": 2,
                    "input_tokens_details": {"cached_tokens": 0},
                    "output_tokens_details": {"reasoning_tokens": 0},
                },
            },
        },
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        body = "".join(
            f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events
        )
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=body + "data: [DONE]\n\n",
        )

    credential = "responses-transport-credential-sentinel"
    model = ProviderRetryChatOpenAI(
        model="muse-spark-1.2-contributor-free",
        api_key=credential,
        base_url="https://opencode.ai/zen/v1",
        use_responses_api=True,
        output_version="responses/v1",
        streaming=True,
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )

    chunks = list(model.stream([HumanMessage(content="hi")]))

    assert [request.url.path for request in requests] == ["/zen/v1/responses"]
    assert all("/chat/completions" not in request.url.path for request in requests)
    assert any(chunk.text == "hello" for chunk in chunks)
    assert chunks[-1].usage_metadata == {
        "input_tokens": 1,
        "output_tokens": 1,
        "total_tokens": 2,
        "input_token_details": {"cache_read": 0},
        "output_token_details": {"reasoning": 0},
    }
    _assert_credential_not_rendered(model, credential)


def test_opencode_responses_adapter_sends_function_tools() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json={
                "id": "resp_tool_test",
                "object": "response",
                "created_at": 0,
                "status": "completed",
                "error": None,
                "incomplete_details": None,
                "instructions": None,
                "max_output_tokens": None,
                "model": "muse-spark-1.2-contributor-free",
                "output": [
                    {
                        "id": "msg_tool_test",
                        "type": "message",
                        "role": "assistant",
                        "status": "completed",
                        "content": [
                            {
                                "type": "output_text",
                                "text": "done",
                                "annotations": [],
                                "logprobs": [],
                            }
                        ],
                    }
                ],
                "parallel_tool_calls": True,
                "previous_response_id": None,
                "reasoning": None,
                "store": False,
                "temperature": 1.0,
                "text": {"format": {"type": "text"}},
                "tool_choice": "auto",
                "tools": [],
                "top_p": 1.0,
                "truncation": "disabled",
                "usage": {
                    "input_tokens": 1,
                    "output_tokens": 1,
                    "total_tokens": 2,
                    "input_tokens_details": {"cached_tokens": 0},
                    "output_tokens_details": {"reasoning_tokens": 0},
                },
                "user": None,
                "metadata": {},
            },
        )

    model = ProviderRetryChatOpenAI(
        model="muse-spark-1.2-contributor-free",
        api_key="tool-test-key",
        base_url="https://opencode.ai/zen/v1",
        use_responses_api=True,
        output_version="responses/v1",
        streaming=False,
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    bound = model.bind_tools(
        [
            {
                "type": "function",
                "function": {
                    "name": "lookup",
                    "description": "Look up a value.",
                    "parameters": {
                        "type": "object",
                        "properties": {"query": {"type": "string"}},
                        "required": ["query"],
                    },
                },
            }
        ]
    )

    result = bound.invoke([HumanMessage(content="Use lookup.")])

    assert result.text == "done"
    assert [request.url.path for request in requests] == ["/zen/v1/responses"]
    payload = json.loads(requests[0].content)
    assert payload["tools"] == [
        {
            "type": "function",
            "name": "lookup",
            "description": "Look up a value.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        }
    ]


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


def test_resolved_route_requires_api_key() -> None:
    with pytest.raises(ValueError, match="API key"):
        _resolved_route(api_key=None)


def test_create_chat_model_requires_resolved_route() -> None:
    with pytest.raises(TypeError, match="route"):
        create_chat_model(settings=Settings(_env_file=None))  # type: ignore[call-arg]


def test_create_chat_model_builds_openai_chat_model() -> None:
    model = create_chat_model(
        route=_resolved_route(
            model="zai-org/GLM-5.5",
            provider="openai",
            base_url="http://litellm.local/v1",
        ),
        settings=Settings(_env_file=None),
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
    assert model.retries_after_initial == RETRIES_AFTER_INITIAL
    assert model.streaming is True
    assert model.extra_headers is None
    assert model.model_kwargs == {"drop_params": True}


@pytest.mark.parametrize(
    "case",
    [
        pytest.param(
            {
                "route": {
                    "model": "glm-5.3",
                    "provider": "zai",
                    "base_url": "https://api.z.ai/api/paas/v4/",
                    "reasoning_effort": "max",
                    "reasoning_control_kind": "effort",
                },
                "expected_class": ZaiChatModel,
                "expected_model": "glm-5.3",
                "expected_base_url": "https://api.z.ai/api/paas/v4/",
                "expected_extra_body": {
                    "thinking": {"type": "enabled", "clear_thinking": False},
                    "reasoning_effort": "max",
                },
            },
            id="zai-provider",
        ),
        pytest.param(
            {
                "route": {
                    "model": "glm-5.1",
                    "provider": "openai",
                    "base_url": "https://api.z.ai/api/paas/v4/",
                    "reasoning_effort": "none",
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
                "route": {
                    "model": "moonshotai/kimi-k2",
                    "provider": "moonshot",
                    "base_url": "https://api.moonshot.ai/v1",
                },
                "expected_class": ChatLiteLLM,
                "expected_provider": "moonshot",
                "expected_model": "moonshotai/kimi-k2",
                "expected_base_url": "https://api.moonshot.ai/v1",
                "expected_model_kwargs": {"drop_params": True},
            },
            id="moonshot-provider",
        ),
        pytest.param(
            {
                "route": {
                    "model": "google/gemma-4-26b-a4b-it:free",
                    "provider": "openrouter",
                    "base_url": "https://openrouter.ai/api/v1",
                    "reasoning_effort": "high",
                },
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
                "route": {
                    "model": "openrouter/google/gemma-4-26b-a4b-it:free",
                    "provider": "openrouter",
                    "base_url": "https://openrouter.ai/api/v1",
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
                "route": {
                    "model": "openrouter/elephant-alpha",
                    "provider": "openrouter",
                    "base_url": "https://openrouter.ai/api/v1",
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
                "route": {
                    "model": "google/gemma-4-26b-a4b-it:free",
                    "provider": "openrouter",
                    "base_url": "https://openrouter.ai/api/v1",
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
                "route": {
                    "model": "google/gemma-4-26b-a4b-it:free",
                    "provider": "openai",
                    "base_url": "https://openrouter.ai/api/v1",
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
        route=_resolved_route(**case["route"]),
        settings=Settings(_env_file=None),
    )

    assert isinstance(model, case["expected_class"])
    assert model.model == case["expected_model"]
    if isinstance(model, ZaiChatModel):
        assert model.api_key == "key"
        assert model.base_url == case["expected_base_url"]
        assert model.request_timeout == 1200.0
        assert model.retries_after_initial == RETRIES_AFTER_INITIAL
        assert model.extra_body == case["expected_extra_body"]
    else:
        assert isinstance(model, ProviderRetryChatLiteLLM)
        assert model.max_retries == 0
        assert model.retries_after_initial == RETRIES_AFTER_INITIAL
        assert model.custom_llm_provider == case["expected_provider"]
        assert model.api_base == case["expected_base_url"]
        assert model.model_kwargs == case["expected_model_kwargs"]


def test_zai_execution_uses_only_typed_normalized_options() -> None:
    model = create_chat_model(
        route=_resolved_route(
            model="glm-5.1",
            provider="zai",
            base_url="https://api.z.ai/api/paas/v4/",
        ),
        settings=Settings(_env_file=None),
    )

    assert isinstance(model, ZaiChatModel)
    assert model.extra_body == {
        "thinking": {"type": "enabled", "clear_thinking": False},
    }


def test_create_chat_model_rejects_auto_provider() -> None:
    with pytest.raises(ValueError, match="Provider must be explicit"):
        create_chat_model(
            route=_resolved_route(
                model="openrouter/google/gemma-4-26b-a4b-it:free",
                provider="auto",
                base_url="https://openrouter.ai/api/v1",
            ),
            settings=Settings(_env_file=None),
        )


def test_create_chat_model_supports_litellm_native_reasoning_settings() -> None:
    model = create_chat_model(
        route=_resolved_route(
            model="gpt-5-mini",
            provider="openai",
            base_url="https://api.openai.com/v1",
            reasoning_effort="low",
        ),
        settings=Settings(_env_file=None),
    )

    assert isinstance(model, ChatLiteLLM)
    assert model.model_kwargs == {
        "reasoning_effort": "low",
        "drop_params": True,
    }


def test_create_chat_model_preserves_explicit_none_reasoning_effort() -> None:
    model = create_chat_model(
        route=_resolved_route(
            model="gpt-5.2",
            provider="openai",
            base_url="https://api.openai.com/v1",
            reasoning_effort="none",
            reasoning_control_kind="effort",
        ),
        settings=Settings(_env_file=None),
    )

    assert isinstance(model, ChatLiteLLM)
    assert model.model_kwargs == {
        "reasoning_effort": "none",
        "drop_params": True,
    }


def test_explicit_none_reasoning_overrides_environment_thinking_flag() -> None:
    model = create_chat_model(
        route=_resolved_route(
            model="environment-model",
            provider="openai",
            reasoning_effort="none",
        ),
        settings=Settings(_env_file=None, llm_thinking_enabled=True),
    )

    assert isinstance(model, ChatLiteLLM)
    assert model.model_kwargs == {
        "reasoning_effort": "none",
        "drop_params": True,
    }


def test_create_chat_model_maps_thinking_toggle_on_to_litellm() -> None:
    model = create_chat_model(
        route=_resolved_route(
            model="thinking-model",
            provider="openrouter",
            base_url="https://openrouter.ai/api/v1",
            reasoning_effort="default",
            reasoning_control_kind="toggle",
        ),
        settings=Settings(_env_file=None),
    )

    assert isinstance(model, OpenRouterChatLiteLLM)
    assert model.model_kwargs == {
        "thinking": {"type": "enabled"},
        "drop_params": True,
    }


def test_create_chat_model_maps_thinking_toggle_off_to_litellm() -> None:
    model = create_chat_model(
        route=_resolved_route(
            model="thinking-model",
            provider="openrouter",
            base_url="https://openrouter.ai/api/v1",
            reasoning_effort="none",
            reasoning_control_kind="toggle",
        ),
        settings=Settings(_env_file=None),
    )

    assert isinstance(model, OpenRouterChatLiteLLM)
    assert model.model_kwargs == {
        "thinking": {"type": "disabled"},
        "drop_params": True,
    }


@pytest.mark.parametrize(
    ("reasoning_effort", "expected_body"),
    [
        ("none", {"thinking": {"type": "disabled"}}),
        (
            "default",
            {"thinking": {"type": "enabled", "clear_thinking": False}},
        ),
    ],
    ids=("off", "on"),
)
def test_create_zai_chat_model_maps_thinking_toggle(
    reasoning_effort: str,
    expected_body: dict[str, object],
) -> None:
    model = create_chat_model(
        route=_resolved_route(
            model="glm-thinking-model",
            provider="zai",
            base_url="https://api.z.ai/api/paas/v4",
            reasoning_effort=reasoning_effort,
            reasoning_control_kind="toggle",
        ),
        settings=Settings(_env_file=None),
    )

    assert isinstance(model, ZaiChatModel)
    assert model.extra_body == expected_body


def test_create_zai_chat_model_preserves_graded_none_reasoning() -> None:
    model = create_chat_model(
        route=_resolved_route(
            model="glm-graded-model",
            provider="zai",
            base_url="https://api.z.ai/api/paas/v4",
            reasoning_effort="none",
            reasoning_control_kind="effort",
        ),
        settings=Settings(_env_file=None),
    )

    assert isinstance(model, ZaiChatModel)
    assert model.extra_body == {
        "thinking": {"type": "enabled", "clear_thinking": False},
        "reasoning_effort": "none",
    }


def test_openrouter_chat_model_preserves_text_messages_and_nulls_tool_calls() -> None:
    model = create_chat_model(
        route=_resolved_route(
            model="google/gemma-4-26b-a4b-it:free",
            provider="openrouter",
            base_url="https://openrouter.ai/api/v1",
        ),
        settings=Settings(_env_file=None),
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
                        "name": "read_source",
                        "args": {"source": "project", "reference": "paper.pdf"},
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
        route=_resolved_route(
            model="gpt-5-mini",
            provider="openai",
            base_url="https://api.openai.com/v1",
            reasoning_effort="high",
        ),
        settings=Settings(
            _env_file=None,
            llm_thinking_enabled=True,
        ),
    )

    assert isinstance(model, ChatLiteLLM)
    assert model.model_kwargs == {
        "reasoning_effort": "high",
        "thinking": {"type": "enabled"},
        "drop_params": True,
    }


def test_typed_route_facts_are_the_only_continuation_authority() -> None:
    model = create_chat_model(
        route=_resolved_route(
            model="openrouter/google/gemma-4-26b-a4b-it:free",
            provider="openrouter",
            base_url="https://openrouter.ai/api/v1",
            reasoning_effort="low",
        ),
        settings=Settings(_env_file=None),
    )

    assert isinstance(model, ChatLiteLLM)
    assert model.model_kwargs == {
        "reasoning_effort": "low",
        "drop_params": True,
    }


def test_create_chat_model_rejects_unknown_reasoning_values() -> None:
    with pytest.raises(ValueError, match="Unsupported reasoning effort"):
        create_chat_model(
            route=_resolved_route(
                model="gpt-5-mini",
                provider="openai",
                base_url="https://api.openai.com/v1",
                reasoning_effort="extreme",
            ),
            settings=Settings(_env_file=None),
        )
