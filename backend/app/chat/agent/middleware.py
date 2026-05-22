from __future__ import annotations

from collections.abc import Awaitable, Callable, Sequence

from langchain.agents.middleware import (
    AgentMiddleware,
    ModelRequest,
    ModelResponse,
    dynamic_prompt,
    wrap_model_call,
)
from langchain_core.language_models.chat_models import BaseChatModel

from app.chat.agent.chat_model import create_chat_model
from app.chat.agent.prompt import build_pdf_chat_system_prompt
from app.chat.agent.types import PdfChatContext


@dynamic_prompt
def pdf_chat_prompt(request: ModelRequest[PdfChatContext]) -> str:
    return build_pdf_chat_system_prompt(request.runtime.context)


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

    return [pdf_chat_prompt, select_pdf_chat_model, *extra_middleware]


__all__ = [
    "build_pdf_chat_middleware",
    "pdf_chat_prompt",
]
