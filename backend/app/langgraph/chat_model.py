from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_litellm import ChatLiteLLM
from litellm import LITELLM_CHAT_PROVIDERS

from app.core.config import Settings, get_settings


_REASONING_EFFORTS = {"default", "none", "minimal", "low", "medium", "high", "xhigh"}
_OPENROUTER_REASONING_EFFORTS = {"low", "medium", "high"}
_OPENROUTER_REASONING_ALIASES = {"minimal": "low", "xhigh": "high"}
_DISABLED_REASONING_EFFORTS = {"default", "none"}
_PROVIDER_ALIASES = {"openai-compatible": "openai", "openai_compatible": "openai"}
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


def create_chat_model(
    *,
    settings: Settings | None = None,
    model: str | BaseChatModel | None = None,
    context: Mapping[str, Any] | None = None,
) -> BaseChatModel:
    if isinstance(model, BaseChatModel):
        return model

    settings = settings or get_settings()
    if settings.pdf_chat_test_mode == "echo":
        return EchoChatModel()

    context = context or {}
    frontend_model = context.get("agentModel")
    frontend_api_key = context.get("agentApiKey")
    frontend_provider = context.get("agentProvider")
    frontend_base_url = context.get("agentBaseUrl")
    reasoning_effort = context.get("agentReasoningEffort") or settings.llm_reasoning_effort

    model_name, base_url, custom_llm_provider = _resolve_llm_route(
        frontend_model=frontend_model,
        frontend_base_url=frontend_base_url,
        frontend_provider=frontend_provider,
        explicit_model=model,
        settings=settings,
    )

    api_key = frontend_api_key or settings.llm_api_key
    if not api_key:
        raise ValueError("An API key must be provided from the frontend configuration.")

    return ChatLiteLLM(
        model=model_name,
        api_key=str(api_key),
        api_base=base_url,
        request_timeout=settings.llm_timeout_seconds,
        max_retries=3,
        custom_llm_provider=custom_llm_provider,

        model_kwargs=_model_kwargs(
            provider=custom_llm_provider,
            reasoning_effort=reasoning_effort,
            thinking_enabled=settings.llm_thinking_enabled,
            raw_model_kwargs_json=settings.llm_model_kwargs_json,
        ),
    )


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
    provider: str,
    reasoning_effort: str | None,
    thinking_enabled: bool,
    raw_model_kwargs_json: str | None,
) -> dict[str, Any]:
    _validate_choice("reasoning effort", reasoning_effort, _REASONING_EFFORTS)

    kwargs = _reasoning_kwargs(
        provider=provider,
        reasoning_effort=reasoning_effort,
        thinking_enabled=thinking_enabled,
    )
    kwargs.update(_raw_model_kwargs(raw_model_kwargs_json))
    return kwargs


def _reasoning_kwargs(
    *,
    provider: str,
    reasoning_effort: str | None,
    thinking_enabled: bool,
) -> dict[str, Any]:
    kwargs: dict[str, Any] = {}

    if reasoning_effort and reasoning_effort not in _DISABLED_REASONING_EFFORTS:
        if provider == "openrouter":
            effort = _OPENROUTER_REASONING_ALIASES.get(reasoning_effort, reasoning_effort)
            if effort in _OPENROUTER_REASONING_EFFORTS:
                kwargs["reasoning"] = {"effort": effort}
        else:
            kwargs["reasoning_effort"] = reasoning_effort

    if thinking_enabled:
        kwargs["thinking"] = {"type": "enabled"}

    return kwargs


def _resolve_llm_route(
    *,
    frontend_model: Any | None,
    frontend_base_url: Any | None,
    frontend_provider: Any | None,
    explicit_model: str | None,
    settings: Settings,
) -> tuple[str, str, str]:
    context_values = (
        _blank_to_none(frontend_model),
        _blank_to_none(frontend_base_url),
        _blank_to_none(frontend_provider),
    )
    uses_frontend_route = any(value is not None for value in context_values)

    if uses_frontend_route:
        model_name, base_url, provider = context_values
        source = "frontend agent settings"
    else:
        model_name = _blank_to_none(explicit_model) or _blank_to_none(settings.llm_model)
        base_url = _blank_to_none(settings.llm_base_url)
        provider = _blank_to_none(settings.llm_provider)
        source = "backend LLM settings"

    if model_name is None:
        raise ValueError(f"An LLM model name must be provided via {source}.")
    if base_url is None:
        raise ValueError(f"An LLM base URL must be provided via {source}.")
    if provider is None:
        raise ValueError(f"An LLM provider must be provided via {source}.")

    return model_name, base_url, _normalize_provider(provider)


def _blank_to_none(value: Any | None) -> str | None:
    if value is None:
        return None
    normalized = str(value).strip()
    return normalized or None


def _normalize_provider(provider: str) -> str:
    normalized = str(provider).strip().lower()
    normalized = _PROVIDER_ALIASES.get(normalized, normalized)
    if normalized == "auto":
        raise ValueError("Unsupported LLM provider: 'auto'. Provider must be explicit.")
    if normalized not in _LITELLM_CHAT_PROVIDER_SET:
        allowed = ", ".join(sorted(_LITELLM_CHAT_PROVIDER_SET))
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
