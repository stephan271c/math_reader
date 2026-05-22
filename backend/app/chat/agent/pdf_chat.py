from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from typing import Any, Protocol

from langchain.agents import create_agent
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.runnables import RunnableConfig
from langchain.agents.middleware import AgentMiddleware
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.types import StateSnapshot
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.db.session import get_session_factory
from app.chat.agent.chat_model import EchoChatModel, create_chat_model
from app.chat.agent.middleware import build_pdf_chat_middleware
from app.chat.agent.tools import build_pdf_chat_tools
from app.chat.agent.types import PdfChatContext


class PdfChatAgent(Protocol):
    def astream(
        self,
        input: Any,
        *,
        config: RunnableConfig | None = None,
        context: PdfChatContext | None = None,
        stream_mode: Any = None,
        version: str | None = None,
    ) -> AsyncIterator[Any]: ...

    async def ainvoke(
        self,
        input: Any,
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
    tools = build_pdf_chat_tools(session_factory_provider=session_factory_provider)
    explicit_model = _resolve_explicit_model(model)
    agent = create_agent(
        model=explicit_model or EchoChatModel(),
        tools=tools,
        middleware=build_pdf_chat_middleware(
            explicit_model=explicit_model,
            extra_middleware=middleware or (),
        ),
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


__all__ = [
    "create_pdf_chat_agent",
    "get_pdf_chat_agent",
    "PdfChatAgent",
]
