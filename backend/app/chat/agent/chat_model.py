"""Model routing for the PDF chat agent.

Per-turn frontend model settings override backend defaults, while provider
adapters normalize the small API differences the agent relies on.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Sequence
from typing import Any
from urllib.parse import urlparse

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_litellm import ChatLiteLLM
from litellm.constants import LITELLM_CHAT_PROVIDERS
from pydantic import Field

from app.chat.agent.zai_chat_model import ZaiChatModel
from app.chat.agent.provider_retry import (
    PROVIDER_MODEL_CALL_MAX_ATTEMPTS,
    aretry_provider_call,
    astream_provider_call,
    retry_provider_call,
    stream_provider_call,
)
from app.chat.context.types import PdfChatContext
from app.chat.runs.agent_runtime import AgentRouteOverride, AgentRuntimeOverride
from app.core.config import Settings, get_settings


_REASONING_EFFORTS = {"default", "none", "minimal", "low", "medium", "high", "xhigh"}
_DISABLED_REASONING_EFFORTS = {"default", "none"}
_CUSTOM_CHAT_PROVIDERS = {"zai"}
_LITELLM_CHAT_PROVIDER_SET = set(LITELLM_CHAT_PROVIDERS)


class EchoChatModel(BaseChatModel):
    """Deterministic test model for subprocess-based server smoke tests."""

    @property
    def _llm_type(self) -> str:
        return "pdf-chat-echo-model"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        del stop, run_manager, kwargs
        content = _last_user_message_text(messages)
        generation = ChatGeneration(message=AIMessage(content=f"Echo: {content}"))
        return ChatResult(generations=[generation])

    def bind_tools(
        self,
        tools: Sequence[Any],
        *,
        tool_choice: str | None = None,
        **kwargs: Any,
    ):
        del tools, tool_choice, kwargs
        return self


class ProviderRetryChatLiteLLM(ChatLiteLLM):
    """ChatLiteLLM with one explicit total-attempt policy per model call."""

    client: Any = Field(default=None, repr=False)
    # ChatLiteLLM can populate provider-specific keys from the environment, and
    # upstream declares every credential as a representation-visible string.
    openai_api_key: str | None = Field(default=None, repr=False)
    azure_api_key: str | None = Field(default=None, repr=False)
    anthropic_api_key: str | None = Field(default=None, repr=False)
    replicate_api_key: str | None = Field(default=None, repr=False)
    cohere_api_key: str | None = Field(default=None, repr=False)
    openrouter_api_key: str | None = Field(default=None, repr=False)
    api_key: str | None = Field(default=None, repr=False)
    maximum_attempts: int = PROVIDER_MODEL_CALL_MAX_ATTEMPTS

    def completion_with_retry(self, run_manager=None, **kwargs: Any) -> Any:
        del run_manager
        kwargs["api_key"] = self.api_key
        kwargs["max_retries"] = 0
        if kwargs.get("stream") is True:
            return stream_provider_call(
                lambda: self.client.completion(**kwargs),
                maximum_attempts=self.maximum_attempts,
            )
        return retry_provider_call(
            lambda: self.client.completion(**kwargs),
            maximum_attempts=self.maximum_attempts,
        )

    async def acompletion_with_retry(self, run_manager=None, **kwargs: Any) -> Any:
        del run_manager
        kwargs["api_key"] = self.api_key
        kwargs["max_retries"] = 0
        if kwargs.get("stream") is True:

            async def create_stream() -> AsyncIterator[Any]:
                return await self.client.acompletion(**kwargs)

            return astream_provider_call(
                create_stream,
                maximum_attempts=self.maximum_attempts,
            )
        return await aretry_provider_call(
            lambda: self.client.acompletion(**kwargs),
            maximum_attempts=self.maximum_attempts,
        )


class OpenRouterChatLiteLLM(ProviderRetryChatLiteLLM):
    """ChatLiteLLM variant for OpenRouter providers with strict content parsing."""

    def _create_message_dicts(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        message_dicts, params = super()._create_message_dicts(messages, stop)
        return [_openrouter_message_dict(message) for message in message_dicts], params


def create_chat_model(
    *,
    settings: Settings | None = None,
    model_name: str | None = None,
    context: PdfChatContext | None = None,
) -> BaseChatModel:
    """Resolve the chat model for a turn from context or backend settings."""
    settings = settings or get_settings()
    if settings.pdf_chat_test_mode == "echo":
        return EchoChatModel()

    runtime_override = (
        AgentRuntimeOverride() if context is None else context["agentRuntimeOverride"]
    )
    reasoning_effort = (
        runtime_override.reasoning_effort or settings.llm_reasoning_effort
    )

    resolved_model_name, base_url, custom_llm_provider = _resolve_llm_route(
        route_override=runtime_override.route,
        explicit_model_name=model_name,
        settings=settings,
    )

    api_key = runtime_override.api_key or settings.llm_api_key
    if not api_key:
        raise ValueError("An API key must be provided from the frontend configuration.")

    if _is_zai_route(custom_llm_provider, base_url):
        return ZaiChatModel(
            model=resolved_model_name,
            api_key=str(api_key),
            base_url=base_url,
            request_timeout=settings.llm_timeout_seconds,
            maximum_attempts=PROVIDER_MODEL_CALL_MAX_ATTEMPTS,
            extra_body=_zai_extra_body(
                reasoning_effort=reasoning_effort,
                raw_model_kwargs_json=settings.llm_model_kwargs_json,
            ),
        )

    model_class = (
        OpenRouterChatLiteLLM
        if _is_openrouter_route(custom_llm_provider, base_url, resolved_model_name)
        else ProviderRetryChatLiteLLM
    )
    return model_class(
        model=resolved_model_name,
        api_key=str(api_key),
        api_base=base_url,
        request_timeout=settings.llm_timeout_seconds,
        # ProviderRetryChatLiteLLM owns the explicit total-attempt policy.
        max_retries=0,
        maximum_attempts=PROVIDER_MODEL_CALL_MAX_ATTEMPTS,
        streaming=True,
        stream_options={"include_usage": True},
        custom_llm_provider=custom_llm_provider,
        model_kwargs=_model_kwargs(
            reasoning_effort=reasoning_effort,
            thinking_enabled=settings.llm_thinking_enabled,
            raw_model_kwargs_json=settings.llm_model_kwargs_json,
        ),
    )


def _openrouter_message_dict(message: dict[str, Any]) -> dict[str, Any]:
    role = message.get("role")
    content = message.get("content")
    if role == "assistant" and message.get("tool_calls") and content == "":
        normalized = dict(message)
        normalized["content"] = None
        return normalized
    if role == "user" and isinstance(content, list):
        normalized = dict(message)
        normalized["content"] = _openrouter_user_content_parts(content)
        return normalized
    return message


def _openrouter_user_content_parts(content: list[Any]) -> list[Any]:
    return [
        {"type": "text", "text": item} if isinstance(item, str) else item
        for item in content
    ]


def _last_user_message_text(messages: Sequence[BaseMessage]) -> str:
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            content = message.content
            return content if isinstance(content, str) else str(content)
        if getattr(message, "type", None) == "human":
            content = getattr(message, "content", "")
            return content if isinstance(content, str) else str(content)
    return ""


def _model_kwargs(
    *,
    reasoning_effort: str | None,
    thinking_enabled: bool,
    raw_model_kwargs_json: str | None,
) -> dict[str, Any]:
    _validate_choice("reasoning effort", reasoning_effort, _REASONING_EFFORTS)

    kwargs = _reasoning_kwargs(
        reasoning_effort=reasoning_effort,
        thinking_enabled=thinking_enabled,
    )
    kwargs.update(_raw_model_kwargs(raw_model_kwargs_json))
    kwargs["drop_params"] = True
    return kwargs


def _reasoning_kwargs(
    *,
    reasoning_effort: str | None,
    thinking_enabled: bool,
) -> dict[str, Any]:
    kwargs: dict[str, Any] = {}

    if reasoning_effort and reasoning_effort not in _DISABLED_REASONING_EFFORTS:
        kwargs["reasoning_effort"] = reasoning_effort

    if thinking_enabled:
        kwargs["thinking"] = {"type": "enabled"}

    return kwargs


def _resolve_llm_route(
    *,
    route_override: AgentRouteOverride | None,
    explicit_model_name: str | None,
    settings: Settings,
) -> tuple[str, str, str]:
    if route_override is not None:
        model_name = route_override.model
        base_url = route_override.base_url
        provider = route_override.provider
        source = "frontend agent settings"
    else:
        model_name = _blank_to_none(explicit_model_name) or _blank_to_none(
            settings.llm_model
        )
        base_url = _blank_to_none(settings.llm_base_url)
        provider = _blank_to_none(settings.llm_provider)
        source = "backend LLM settings"

    if model_name is None:
        raise ValueError(f"An LLM model name must be provided via {source}.")
    if base_url is None:
        raise ValueError(f"An LLM base URL must be provided via {source}.")
    if provider is None:
        raise ValueError(f"An LLM provider must be provided via {source}.")

    normalized_provider = _normalize_provider(provider)
    if _is_openrouter_route(normalized_provider, base_url, model_name):
        normalized_provider = "openrouter"
    return model_name, base_url, normalized_provider


def _blank_to_none(value: object | None) -> str | None:
    if value is None:
        return None
    normalized = str(value).strip()
    return normalized or None


def _normalize_provider(provider: str) -> str:
    normalized = str(provider).strip().lower()
    if normalized == "auto":
        raise ValueError("Unsupported LLM provider: 'auto'. Provider must be explicit.")
    if normalized not in _LITELLM_CHAT_PROVIDER_SET | _CUSTOM_CHAT_PROVIDERS:
        allowed = ", ".join(sorted(_LITELLM_CHAT_PROVIDER_SET | _CUSTOM_CHAT_PROVIDERS))
        raise ValueError(
            f"Unsupported LLM provider: {provider!r}. Expected one of: {allowed}."
        )
    return normalized


def _raw_model_kwargs(raw_model_kwargs_json: str | None) -> dict[str, Any]:
    if not raw_model_kwargs_json:
        return {}
    try:
        parsed = json.loads(raw_model_kwargs_json)
    except json.JSONDecodeError as exc:
        raise ValueError("LLM_MODEL_KWARGS_JSON must be valid JSON.") from exc
    if not isinstance(parsed, dict):
        raise ValueError("LLM_MODEL_KWARGS_JSON must decode to a JSON object.")
    return parsed


def _validate_choice(name: str, value: str | None, allowed_values: set[str]) -> None:
    if value is not None and value not in allowed_values:
        allowed = ", ".join(sorted(allowed_values))
        raise ValueError(f"Unsupported {name}: {value!r}. Expected one of: {allowed}.")


def _is_zai_route(provider: str, base_url: str) -> bool:
    if provider == "zai":
        return True
    if provider not in {"openai", "openai_like", "custom_openai"}:
        return False
    hostname = urlparse(base_url).hostname or ""
    return hostname == "z.ai" or hostname.endswith(".z.ai")


def _is_openrouter_route(provider: str, base_url: str, model: str) -> bool:
    if provider == "openrouter":
        return True
    if model.startswith("openrouter/"):
        return True
    hostname = urlparse(base_url).hostname or ""
    return hostname == "openrouter.ai" or hostname.endswith(".openrouter.ai")


def _zai_extra_body(
    *,
    reasoning_effort: str | None,
    raw_model_kwargs_json: str | None,
) -> dict[str, Any]:
    raw_kwargs = _raw_model_kwargs(raw_model_kwargs_json)
    # Z.ai uses a provider-specific `thinking` object instead of LiteLLM/OpenAI
    # `reasoning_effort`; `clear_thinking: False` enables preserved thinking for
    # tool/agent flows. See:
    # https://docs.z.ai/guides/overview/concept-param#thinking
    # https://docs.z.ai/guides/capabilities/thinking-mode#preserved-thinking
    thinking = (
        {"type": "disabled"}
        if reasoning_effort == "none"
        else {"type": "enabled", "clear_thinking": False}
    )
    extra_body: dict[str, Any] = {"thinking": thinking}
    extra_body.update(raw_kwargs)
    return extra_body
