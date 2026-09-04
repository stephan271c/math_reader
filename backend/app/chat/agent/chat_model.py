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
from pydantic import Field

from app.chat.agent.zai_chat_model import ZaiChatModel
from app.chat.agent.provider_retry import (
    astream_provider_call,
    langchain_chunk_has_usable_output,
    stream_provider_call,
)
from app.core.config import Settings
from app.llm_registry.adapter_compatibility import (
    effective_adapter_family,
    normalize_model_adapter_request,
)
from app.llm_registry.task_routing import ResolvedLlmRoute
from doc_processing.llm_io.api_protocol import ApiProtocol
from doc_processing.llm_io.responses_adapter import responses_chat_openai_kwargs
from doc_processing.llm_io.protocol_correction import (
    ProviderProtocolMismatchError,
    classify_protocol_mismatch,
)
from doc_processing.llm_io.litellm_retry import litellm_retry_options


_CUSTOM_CHAT_PROVIDERS = {"zai"}
_LITELLM_CHAT_PROVIDER_SET = set(LITELLM_CHAT_PROVIDERS)


class ProviderRetryChatLiteLLM(ChatLiteLLM):
    """ChatLiteLLM with library retries and pre-output stream gating."""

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
    retries_after_initial: int = 0

    def completion_with_retry(self, run_manager=None, **kwargs: Any) -> Any:
        del run_manager
        kwargs["api_key"] = self.api_key
        streaming = kwargs.get("stream") is True
        kwargs.update(
            litellm_retry_options(
                custom_llm_provider=str(self.custom_llm_provider),
                retries_after_initial=self.retries_after_initial,
                streaming=streaming,
            )
        )
        if streaming:
            return stream_provider_call(
                lambda: self.client.completion(**kwargs),
                retries_after_initial=self.retries_after_initial,
                api_protocol="chat_completions",
            )
        try:
            return self.client.completion(**kwargs)
        except Exception as error:
            _raise_protocol_mismatch(error, api_protocol="chat_completions")
            raise

    async def acompletion_with_retry(self, run_manager=None, **kwargs: Any) -> Any:
        del run_manager
        kwargs["api_key"] = self.api_key
        streaming = kwargs.get("stream") is True
        kwargs.update(
            litellm_retry_options(
                custom_llm_provider=str(self.custom_llm_provider),
                retries_after_initial=self.retries_after_initial,
                streaming=streaming,
            )
        )
        if streaming:

            async def create_stream() -> AsyncIterator[Any]:
                return await self.client.acompletion(**kwargs)

            return astream_provider_call(
                create_stream,
                retries_after_initial=self.retries_after_initial,
                api_protocol="chat_completions",
            )
        try:
            return await self.client.acompletion(**kwargs)
        except Exception as error:
            _raise_protocol_mismatch(error, api_protocol="chat_completions")
            raise


class ProviderRetryChatOpenAI(ChatOpenAI):
    """ChatOpenAI Responses adapter with pre-output stream gating."""

    retries_after_initial: int = 0

    def _generate(self, *args: Any, **kwargs: Any) -> Any:
        parent = super()
        try:
            return parent._generate(*args, **kwargs)
        except Exception as error:
            _raise_protocol_mismatch(error, api_protocol="responses")
            raise

    async def _agenerate(self, *args: Any, **kwargs: Any) -> Any:
        parent = super()
        try:
            return await parent._agenerate(*args, **kwargs)
        except Exception as error:
            _raise_protocol_mismatch(error, api_protocol="responses")
            raise

    def _stream(self, *args: Any, **kwargs: Any) -> Any:
        parent = super()
        yield from stream_provider_call(
            lambda: parent._stream(*args, **kwargs),
            retries_after_initial=self.retries_after_initial,
            has_usable_output=langchain_chunk_has_usable_output,
            api_protocol="responses",
        )

    async def _astream(self, *args: Any, **kwargs: Any) -> Any:
        parent = super()

        async def create_stream() -> AsyncIterator[Any]:
            return parent._astream(*args, **kwargs)

        async for chunk in astream_provider_call(
            create_stream,
            retries_after_initial=self.retries_after_initial,
            has_usable_output=langchain_chunk_has_usable_output,
            api_protocol="responses",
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
    streaming: bool = True,
) -> BaseChatModel:
    """Construct a chat model from one backend-admitted route snapshot."""

    resolved_model_name = route.remote_model_id
    base_url = route.base_url
    route_provider = (
        "custom_openai"
        if route.provider_slug in {"openai-compatible", "opencode"}
        else route.provider_slug
    )
    custom_llm_provider = _normalize_provider(route_provider)
    api_key = route.api_key
    reasoning_effort = route.reasoning_effort
    configured_adapter_family = route.adapter_family
    retries_after_initial = settings.llm_retries_after_initial
    adapter_family = effective_adapter_family(
        adapter_family=configured_adapter_family,
        provider=custom_llm_provider,
        base_url=base_url,
        model=resolved_model_name,
    )
    if route.api_protocol == "responses":
        return ProviderRetryChatOpenAI(
            **responses_chat_openai_kwargs(
                adapter_family=configured_adapter_family,
                model=resolved_model_name,
                api_key=api_key,
                base_url=base_url,
                timeout=settings.llm_timeout_seconds,
                reasoning_effort=reasoning_effort,
                reasoning_control_kind=route.reasoning_control_kind,
                thinking_enabled=settings.llm_thinking_enabled,
                streaming=streaming,
                retries_after_initial=retries_after_initial,
            ),
            retries_after_initial=retries_after_initial,
        )
    if route.api_protocol != "chat_completions":
        raise ValueError(f"Unsupported LLM API protocol: {route.api_protocol!r}.")
    normalized_request = normalize_model_adapter_request(
        adapter_family=adapter_family,
        reasoning_effort=reasoning_effort,
        reasoning_control_kind=route.reasoning_control_kind,
        thinking_enabled=settings.llm_thinking_enabled,
    )
    if adapter_family == "zai":
        extra_body = normalized_request.zai_extra_body()
        return ZaiChatModel(
            model=resolved_model_name,
            api_key=str(api_key),
            base_url=base_url,
            request_timeout=settings.llm_timeout_seconds,
            retries_after_initial=retries_after_initial,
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
        max_retries=0,
        retries_after_initial=retries_after_initial,
        streaming=streaming,
        stream_options={"include_usage": True} if streaming else None,
        custom_llm_provider=custom_llm_provider,
        model_kwargs={
            **normalized_request.litellm_model_kwargs(),
            "drop_params": True,
        },
    )


def _raise_protocol_mismatch(
    error: Exception,
    *,
    api_protocol: ApiProtocol,
) -> None:
    mismatch = classify_protocol_mismatch(
        error,
        attempted_protocol=api_protocol,
    )
    if mismatch is not None:
        raise ProviderProtocolMismatchError(
            mismatch,
            provider_error=error,
        ) from error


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
