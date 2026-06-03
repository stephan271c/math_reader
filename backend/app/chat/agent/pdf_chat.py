from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from typing import Any, Protocol

from langchain.agents import create_agent
from langchain.agents.middleware import (
    AgentMiddleware,
    ModelRequest,
    ModelResponse,
    wrap_model_call,
)
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.types import StateSnapshot
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.db.session import get_session_factory
from app.chat.agent.chat_model import EchoChatModel, create_chat_model
from app.chat.agent.tool_call_safety import (
    build_tool_call_safety_middleware,
    build_tool_call_safety_tools,
)
from app.chat.agent.tool.registration import build_pdf_chat_tools
from app.chat.agent.types import PdfChatContext, PdfTurnAgentInput


class PdfChatAgent(Protocol):
    def astream(
        self,
        input: PdfTurnAgentInput,
        *,
        config: RunnableConfig | None = None,
        context: PdfChatContext | None = None,
        stream_mode: Any = None,
        version: str | None = None,
    ) -> AsyncIterator[Any]: ...

    async def ainvoke(
        self,
        input: PdfTurnAgentInput,
        *,
        config: RunnableConfig | None = None,
        context: PdfChatContext | None = None,
        **kwargs: Any,
    ) -> Any: ...

    async def aget_state(
        self,
        config: RunnableConfig,
        *,
        subgraphs: bool = False,
    ) -> StateSnapshot: ...


def create_pdf_chat_agent(
    *,
    model: str | BaseChatModel | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
    session_factory_provider: Callable[
        [], async_sessionmaker[AsyncSession]
    ] = get_session_factory,
    middleware: list[AgentMiddleware] | None = None,
) -> PdfChatAgent:
    extra_middleware = list(middleware or ())
    rag_tools = build_pdf_chat_tools(session_factory_provider=session_factory_provider)
    visible_tool_names = _registered_tool_names(
        tools=rag_tools,
        middleware=extra_middleware,
    )
    safety_tools = build_tool_call_safety_tools(
        available_tool_names=visible_tool_names,
    )
    tools = [*rag_tools, *safety_tools]
    registered_tool_names = visible_tool_names | _registered_tool_names(
        tools=safety_tools,
        middleware=(),
    )
    safety_middleware = build_tool_call_safety_middleware(
        registered_tool_names=registered_tool_names,
    )
    explicit_model = _resolve_explicit_model(model)

    @wrap_model_call
    async def select_pdf_chat_model(
        request: ModelRequest[PdfChatContext],
        handler: Callable[[ModelRequest[PdfChatContext]], Awaitable[ModelResponse]],
    ) -> ModelResponse:
        model = explicit_model or create_chat_model(context=request.runtime.context)
        return await handler(request.override(model=model))

    agent = create_agent(
        model=explicit_model or EchoChatModel(),
        tools=tools,
        middleware=[
            select_pdf_chat_model,
            *safety_middleware,
            *extra_middleware,
        ],
        context_schema=PdfChatContext,
        checkpointer=checkpointer,
        name="pdf_chat",
    )
    return agent


def get_pdf_chat_agent() -> PdfChatAgent:
    return create_pdf_chat_agent()


def _resolve_explicit_model(model: str | BaseChatModel | None) -> BaseChatModel | None:
    if model is None:
        return None
    if isinstance(model, BaseChatModel):
        return model
    return create_chat_model(model=model)


def _registered_tool_names(
    *,
    tools: Sequence[Any],
    middleware: Sequence[AgentMiddleware],
) -> set[str]:
    names: set[str] = set()
    for tool_like in tools:
        if name := _tool_name(tool_like):
            names.add(name)
    for item in middleware:
        for tool_like in getattr(item, "tools", ()) or ():
            if name := _tool_name(tool_like):
                names.add(name)
    return names


def _tool_name(tool_like: Any) -> str | None:
    name = getattr(tool_like, "name", None)
    if isinstance(name, str) and name:
        return name

    if not isinstance(tool_like, dict):
        return None

    name = tool_like.get("name")
    if isinstance(name, str) and name:
        return name

    function = tool_like.get("function")
    if isinstance(function, dict):
        name = function.get("name")
        if isinstance(name, str) and name:
            return name

    return None


__all__ = [
    "create_pdf_chat_agent",
    "get_pdf_chat_agent",
    "PdfChatAgent",
]
