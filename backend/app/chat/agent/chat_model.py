"""Model routing for the PDF chat agent.

Per-turn frontend model settings override backend defaults, while provider
adapters normalize the small API differences the agent relies on.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_litellm import ChatLiteLLM
from langchain_openai import ChatOpenAI
from litellm.constants import LITELLM_CHAT_PROVIDERS
from pydantic import Field, SecretStr

from app.chat.agent.zai_chat_model import ZaiChatModel
from app.chat.agent.provider_retry import (
    PROVIDER_MODEL_CALL_MAX_ATTEMPTS,
    aretry_provider_call,
    astream_provider_call,
    langchain_chunk_has_usable_output,
    retry_provider_call,
    stream_provider_call,
)
from app.core.config import Settings
from app.llm_registry.adapter_compatibility import (
    effective_adapter_family,
    normalize_model_adapter_request,
)
from app.llm_registry.task_routing import ResolvedLlmRoute


_CUSTOM_CHAT_PROVIDERS = {"zai"}
_LITELLM_CHAT_PROVIDER_SET = set(LITELLM_CHAT_PROVIDERS)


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


class ProviderRetryChatOpenAI(ChatOpenAI):
    """ChatOpenAI Responses adapter with Math Reader's total-attempt policy."""

    maximum_attempts: int = PROVIDER_MODEL_CALL_MAX_ATTEMPTS

    def _generate(self, *args: Any, **kwargs: Any) -> Any:
        parent = super()
        if self.streaming or kwargs.get("stream") is True:
            return parent._generate(*args, **kwargs)
        return retry_provider_call(
            lambda: parent._generate(*args, **kwargs),
            maximum_attempts=self.maximum_attempts,
        )

    async def _agenerate(self, *args: Any, **kwargs: Any) -> Any:
        parent = super()
        if self.streaming or kwargs.get("stream") is True:
            return await parent._agenerate(*args, **kwargs)
        return await aretry_provider_call(
            lambda: parent._agenerate(*args, **kwargs),
            maximum_attempts=self.maximum_attempts,
        )

    def _stream(self, *args: Any, **kwargs: Any) -> Any:
        parent = super()
        yield from stream_provider_call(
            lambda: parent._stream(*args, **kwargs),
            maximum_attempts=self.maximum_attempts,
            has_usable_output=langchain_chunk_has_usable_output,
        )

    async def _astream(self, *args: Any, **kwargs: Any) -> Any:
        parent = super()

        async def create_stream() -> AsyncIterator[Any]:
            return parent._astream(*args, **kwargs)

        async for chunk in astream_provider_call(
            create_stream,
            maximum_attempts=self.maximum_attempts,
            has_usable_output=langchain_chunk_has_usable_output,
        ):
            yield chunk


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
    route: ResolvedLlmRoute,
    settings: Settings,
) -> BaseChatModel:
    """Construct a chat model from one backend-admitted route snapshot."""

    resolved_model_name = route.remote_model_id
    base_url = route.base_url
    route_provider = (
        "custom_openai"
        if route.provider_slug == "openai-compatible"
        else route.provider_slug
    )
    custom_llm_provider = _normalize_provider(route_provider)
    api_key = route.api_key
    reasoning_effort = route.reasoning_effort
    configured_adapter_family = route.adapter_family
    adapter_family = effective_adapter_family(
        adapter_family=configured_adapter_family,
        provider=custom_llm_provider,
        base_url=base_url,
        model=resolved_model_name,
    )
    normalized_request = normalize_model_adapter_request(
        adapter_family=adapter_family,
        reasoning_effort=reasoning_effort,
        reasoning_control_kind=route.reasoning_control_kind,
        thinking_enabled=settings.llm_thinking_enabled,
    )
    if route.api_protocol == "responses":
        normalized_configured_family = (
            configured_adapter_family.strip().lower().replace("-", "_")
        )
        if normalized_configured_family not in {"openai", "openai_compatible"}:
            raise ValueError(
                "Responses API requires an OpenAI or OpenAI-compatible adapter."
            )
        responses_options: dict[str, Any] = {}
        if normalized_request.compatibility.reasoning_effort is not None:
            responses_options["reasoning_effort"] = (
                normalized_request.compatibility.reasoning_effort
            )
        return ProviderRetryChatOpenAI(
            model=resolved_model_name,
            api_key=SecretStr(api_key),
            base_url=base_url,
            timeout=settings.llm_timeout_seconds,
            streaming=True,
            stream_usage=True,
            use_responses_api=True,
            output_version="responses/v1",
            max_retries=0,
            maximum_attempts=PROVIDER_MODEL_CALL_MAX_ATTEMPTS,
            **responses_options,
        )
    if route.api_protocol != "chat_completions":
        raise ValueError(f"Unsupported LLM API protocol: {route.api_protocol!r}.")
    if adapter_family == "zai":
        extra_body = normalized_request.zai_extra_body()
        return ZaiChatModel(
            model=resolved_model_name,
            api_key=str(api_key),
            base_url=base_url,
            request_timeout=settings.llm_timeout_seconds,
            maximum_attempts=PROVIDER_MODEL_CALL_MAX_ATTEMPTS,
            extra_body=extra_body,
        )

    model_class = (
        OpenRouterChatLiteLLM
        if adapter_family == "openrouter"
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
        model_kwargs={
            **normalized_request.litellm_model_kwargs(),
            "drop_params": True,
        },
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


def _is_zai_route(provider: str, base_url: str) -> bool:
    return (
        effective_adapter_family(
            adapter_family=provider,
            provider=provider,
            base_url=base_url,
        )
        == "zai"
    )


def _is_openrouter_route(provider: str, base_url: str, model: str) -> bool:
    return (
        effective_adapter_family(
            adapter_family=provider,
            provider=provider,
            base_url=base_url,
            model=model,
        )
        == "openrouter"
    )
