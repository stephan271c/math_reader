from __future__ import annotations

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
    create_chat_model,
)
from app.chat.agent.provider_retry import PROVIDER_MODEL_CALL_MAX_ATTEMPTS
from app.chat.agent.zai_chat_model import ZaiChatModel
from app.core.config import Settings
from tests.app.chat_agent_helpers import _pdf_chat_context


def _chat_model_context(**overrides):
    return _pdf_chat_context(
        project_id="9db6430f-139d-4c7d-a5ea-1659c16fe3d4",
        **overrides,
    )


def test_create_chat_model_requires_llm_configuration() -> None:
    with pytest.raises(ValueError, match="model name"):
        create_chat_model(
            settings=Settings(
                llm_model=None,
                llm_api_key="key",
                llm_provider="openai",
                llm_base_url="http://litellm.local/v1",
            )
        )

    with pytest.raises(ValueError, match="API key"):
        create_chat_model(
            model_name="model",
            settings=Settings(
                llm_api_key=None,
                llm_provider="openai",
                llm_base_url="http://litellm.local/v1",
            ),
        )

    with pytest.raises(ValueError, match="base URL"):
        create_chat_model(
            settings=Settings(
                llm_model="model",
                llm_api_key="key",
                llm_provider="openai",
                llm_base_url=None,
            )
        )

    with pytest.raises(ValueError, match="provider"):
        create_chat_model(
            settings=Settings(
                llm_model="model",
                llm_api_key="key",
                llm_provider=None,
                llm_base_url="http://litellm.local/v1",
            )
        )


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
                "expected_provider": "openrouter",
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
            llm_model_kwargs_json='{"thinking": {"type": "enabled"}, "top_p": 0.9}',
        )
    )

    assert isinstance(model, ZaiChatModel)
    assert model.extra_body == {
        "thinking": {"type": "enabled"},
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
    assert model.api_key == "frontend-key"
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
        "reasoning_effort": "high",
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


@pytest.mark.parametrize("provider", ["openai-compatible", "openai_compatible"])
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


@pytest.mark.parametrize("provider", ["openai-compatible", "openai_compatible"])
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


def test_create_chat_model_merges_raw_litellm_model_kwargs() -> None:
    model = create_chat_model(
        settings=Settings(
            llm_model="openrouter/google/gemma-4-26b-a4b-it:free",
            llm_api_key="key",
            llm_provider="openrouter",
            llm_base_url="https://openrouter.ai/api/v1",
            llm_reasoning_effort="low",
            llm_model_kwargs_json='{"reasoning_effort": "high"}',
        )
    )

    assert isinstance(model, ChatLiteLLM)
    assert model.model_kwargs == {
        "reasoning_effort": "high",
        "drop_params": True,
    }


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
