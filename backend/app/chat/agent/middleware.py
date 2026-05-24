from __future__ import annotations

from collections.abc import Awaitable, Callable, Sequence
from typing import Any

from langchain.agents.middleware import (
    AgentMiddleware,
    ModelRequest,
    ModelResponse,
    dynamic_prompt,
    wrap_model_call,
)
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage, SystemMessage

from app.chat.agent.chat_model import create_chat_model
from app.chat.agent.prompt import build_pdf_chat_system_prompt
from app.chat.agent.types import PdfChatContext


@dynamic_prompt
def pdf_chat_prompt(request: ModelRequest[PdfChatContext]) -> str:
    return build_pdf_chat_system_prompt(request.runtime.context)


def _text_content(content: Any) -> str | None:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return None

    chunks: list[str] = []
    for block in content:
        if isinstance(block, str):
            chunks.append(block)
            continue
        if not isinstance(block, dict):
            return None
        if block.get("type") != "text":
            return None
        text = block.get("text")
        if not isinstance(text, str):
            return None
        chunks.append(text)
    return "\n\n".join(chunks)


def _flattened_system_request(
    request: ModelRequest[Any],
) -> ModelRequest[Any] | None:
    system_messages: list[SystemMessage] = []
    if request.system_message is not None:
        system_messages.append(request.system_message)

    non_system_messages: list[BaseMessage] = []
    for message in request.messages:
        if isinstance(message, SystemMessage):
            system_messages.append(message)
        else:
            non_system_messages.append(message)

    if len(system_messages) <= 1:
        return None

    chunks: list[str] = []
    for message in system_messages:
        text = _text_content(message.content)
        if text is None:
            return None
        chunks.append(text)

    primary = system_messages[0]
    flattened = SystemMessage(
        content="\n\n".join(chunks),
        additional_kwargs=dict(primary.additional_kwargs),
        response_metadata=dict(primary.response_metadata),
    )
    if primary.id is not None:
        flattened.id = primary.id

    return request.override(
        system_message=flattened,
        messages=non_system_messages,
    )


class FlattenSystemMessagesMiddleware(AgentMiddleware):
    """Collapse text-only system messages into one outgoing model system prompt."""

    def wrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], ModelResponse[Any]],
    ) -> ModelResponse[Any]:
        flattened = _flattened_system_request(request)
        return handler(flattened or request)

    async def awrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]],
    ) -> ModelResponse[Any]:
        flattened = _flattened_system_request(request)
        return await handler(flattened or request)


def build_pdf_chat_middleware(
    *,
    explicit_model: BaseChatModel | None = None,
    extra_middleware: Sequence[AgentMiddleware] = (),
) -> list[AgentMiddleware]:
    @wrap_model_call
    async def select_pdf_chat_model(
        request: ModelRequest[PdfChatContext],
        handler: Callable[[ModelRequest[PdfChatContext]], Awaitable[ModelResponse]],
    ) -> ModelResponse:
        model = explicit_model or create_chat_model(context=request.runtime.context)
        return await handler(request.override(model=model))

    return [
        pdf_chat_prompt,
        select_pdf_chat_model,
        *extra_middleware,
        FlattenSystemMessagesMiddleware(),
    ]


__all__ = [
    "FlattenSystemMessagesMiddleware",
    "build_pdf_chat_middleware",
    "pdf_chat_prompt",
]
