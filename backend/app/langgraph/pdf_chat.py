from __future__ import annotations

from collections.abc import Callable
from typing import Any, cast

from deepagents import create_deep_agent
from langchain.agents.middleware import wrap_model_call
from langchain_core.language_models.chat_models import BaseChatModel
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.db.session import get_session_factory
from app.langgraph.chat_model import EchoChatModel, create_chat_model
from app.langgraph.tools import build_pdf_chat_tools
from app.langgraph.types import PdfChatContext


@wrap_model_call
async def select_runtime_chat_model(request, handler):
    context = cast(PdfChatContext | None, request.runtime.context)
    resolved_model = create_chat_model(context=context)
    return await handler(request.override(model=resolved_model))


def create_pdf_deep_agent(
    *,
    model: str | BaseChatModel | None = None,
    checkpointer: Any | None = None,
    session_factory_provider: Callable[[], async_sessionmaker[AsyncSession]] = get_session_factory,
):
    resolved_model = model if model is not None else EchoChatModel()
    middleware = [] if model is not None else [select_runtime_chat_model]
    tools = build_pdf_chat_tools(session_factory_provider=session_factory_provider)
    system_prompt = (
        "You are an expert assistant for answering questions about scoped PDF documents.\n\n"
        "Ground every answer in the available project/document scope.\n"
        "Use `retrieve_scoped_context` as the primary evidence-gathering tool.\n"
        "Use `inspect_active_selection` whenever the user refers to selected text, highlights, or 'this snippet'.\n"
        "Use `get_document_context` for deeper inspection of a specific document or chunk.\n"
        "Use `list_scoped_documents` when you need to understand which documents are available.\n"
        "Do not rely on shell execution. Use the state-backed filesystem only for temporary notes."
    )
    return create_deep_agent(
        model=resolved_model,
        tools=tools,
        system_prompt=system_prompt,
        middleware=middleware,
        context_schema=PdfChatContext,
        checkpointer=checkpointer,
    )


def get_pdf_deep_agent():
    return create_pdf_deep_agent()


graph = create_pdf_deep_agent()


__all__ = [
    "create_pdf_deep_agent",
    "get_pdf_deep_agent",
    "graph",
    "select_runtime_chat_model",
]
