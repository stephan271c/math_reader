from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_litellm import ChatLiteLLM

from app.core.config import Settings, get_settings


_REASONING_EFFORTS = {"default", "none", "minimal", "low", "medium", "high", "xhigh"}
_VERBOSITIES = {"low", "medium", "high"}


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
    frontend_base_url = context.get("agentBaseUrl")
    reasoning_effort = context.get("agentReasoningEffort") or settings.llm_reasoning_effort
    verbosity = context.get("agentVerbosity") or settings.llm_verbosity

    model_name = frontend_model or model or settings.llm_model
    if not model_name:
        raise ValueError("A model name must be provided from the frontend configuration.")

    api_key = frontend_api_key or settings.llm_api_key
    if not api_key:
        raise ValueError("An API key must be provided from the frontend configuration.")

    if frontend_base_url:
        base_url = str(frontend_base_url)
    elif frontend_model or frontend_api_key:
        base_url = None
    else:
        base_url = settings.llm_base_url

    return ChatLiteLLM(
        model=str(model_name),
        api_key=str(api_key),
        api_base=base_url,
        request_timeout=settings.llm_timeout_seconds,
        max_retries=3,
        custom_llm_provider="openai" if base_url else None,

        model_kwargs=_model_kwargs(
            reasoning_effort=reasoning_effort,
            verbosity=verbosity,
            thinking_enabled=settings.llm_thinking_enabled,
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
    reasoning_effort: str | None,
    verbosity: str | None,
    thinking_enabled: bool,
) -> dict[str, Any]:
    _validate_choice("reasoning effort", reasoning_effort, _REASONING_EFFORTS)
    _validate_choice("verbosity", verbosity, _VERBOSITIES)

    kwargs: dict[str, Any] = {}
    if reasoning_effort:
        kwargs["reasoning_effort"] = reasoning_effort
    if verbosity:
        kwargs["verbosity"] = verbosity
    if thinking_enabled:
        kwargs["thinking"] = {"type": "enabled"}
    return kwargs


def _validate_choice(name: str, value: str | None, allowed_values: set[str]) -> None:
    if value is not None and value not in allowed_values:
        allowed = ", ".join(sorted(allowed_values))
        raise ValueError(f"Unsupported {name}: {value!r}. Expected one of: {allowed}.")
