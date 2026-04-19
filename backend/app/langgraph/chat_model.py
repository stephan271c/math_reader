from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableConfig
from langchain_openai import ChatOpenAI

from app.core.config import Settings, get_settings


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
    config: RunnableConfig | None = None,
) -> BaseChatModel:
    if isinstance(model, BaseChatModel):
        return model

    settings = settings or get_settings()
    if settings.pdf_chat_test_mode == "echo":
        return EchoChatModel()

    configurable = config.get("configurable", {}) if config else {}
    frontend_model = configurable.get("agentModel")
    frontend_api_key = configurable.get("agentApiKey")
    frontend_base_url = configurable.get("agentBaseUrl")

    model_name = frontend_model or model
    if not model_name:
        raise ValueError("A model name must be provided from the frontend configuration.")

    api_key = frontend_api_key
    if not api_key:
        raise ValueError("An API key must be provided from the frontend configuration.")

    base_url = frontend_base_url

    return ChatOpenAI(
        model=model_name,
        api_key=api_key,
        base_url=base_url,
        timeout=settings.llm_timeout_seconds,
        temperature=0.0,
        max_retries=3,
        use_responses_api=False,
        default_headers={
            "HTTP-Referer": "https://github.com/arxiv-coding-agent",
            "X-Title": "Math Reader",
        },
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
