from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Annotated, Any, cast

from deepagents import create_deep_agent
from deepagents.middleware.subagents import SubAgent
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AnyMessage
from langchain_core.runnables import RunnableConfig
from langgraph.config import get_config
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from typing_extensions import TypedDict

from app.db.session import get_session_factory
from app.langgraph.chat_model import create_chat_model
from app.langgraph.scope import extract_scope
from app.langgraph.tools import build_pdf_chat_tools
from app.langgraph.types import PdfChatContext, SelectionInput


class PdfChatState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    selection: SelectionInput | None


def extract_selection(config: RunnableConfig | None) -> SelectionInput | None:
    configurable = (config or {}).get("configurable") or {}
    raw_selection = configurable.get("selection")
    if raw_selection is None:
        return None
    if not isinstance(raw_selection, dict):
        raise ValueError("Configured selection must be an object when provided.")
    return cast(SelectionInput, raw_selection)


def create_pdf_deep_agent(
    *,
    model: str | BaseChatModel | None = None,
    config: RunnableConfig | None = None,
    session_factory_provider: Callable[[], async_sessionmaker[AsyncSession]] = get_session_factory,
):
    resolved_model = create_chat_model(model=model, config=config)
    tools = build_pdf_chat_tools(session_factory_provider=session_factory_provider)
    research_subagent: SubAgent = {
        "name": "pdf_researcher",
        "description": (
            "Delegate focused evidence gathering over the scoped PDF collection. "
            "Use for multi-step retrieval, cross-document comparison, or collecting detailed support."
        ),
        "system_prompt": (
            "You are a focused PDF research assistant. Gather evidence from the scoped document tools, "
            "keep notes in the state-backed filesystem when useful, and return concise factual findings. "
            "Do not answer beyond the evidence in the current project scope."
        ),
        "tools": tools,
    }
    system_prompt = (
        "You are an expert assistant for answering questions about scoped PDF documents.\n\n"
        "Ground every answer in the available project/document scope.\n"
        "Use `retrieve_scoped_context` as the primary evidence-gathering tool.\n"
        "Use `inspect_active_selection` whenever the user refers to selected text, highlights, or 'this snippet'.\n"
        "Use `get_document_context` for deeper inspection of a specific document or chunk.\n"
        "Use `list_scoped_documents` when you need to understand which documents are available.\n"
        "Delegate complex evidence gathering to `pdf_researcher` when it will keep the main reasoning thread cleaner.\n"
        "Do not rely on shell execution. Use the state-backed filesystem only for temporary notes."
    )
    return create_deep_agent(
        model=resolved_model,
        tools=tools,
        system_prompt=system_prompt,
        subagents=[research_subagent],
        context_schema=PdfChatContext,
    )


def get_pdf_deep_agent(config: RunnableConfig | None = None):
    return create_pdf_deep_agent(config=config)


def create_graph(*, checkpointer: object | None = None, agent: Any | None = None):
    async def run_deep_agent(
        state: PdfChatState,
        config: RunnableConfig,
    ) -> PdfChatState:
        resolved_config = config or get_config()
        resolved_agent = agent or get_pdf_deep_agent(config=resolved_config)
        prior_messages = state.get("messages", [])
        scope = extract_scope(resolved_config)
        next_config = dict(resolved_config or {})
        context: PdfChatContext = {
            "project_id": str(scope.project_id),
            "document_ids": [str(document_id) for document_id in scope.document_ids],
            "selection": state.get("selection"),
        }

        result = await resolved_agent.ainvoke(
            {"messages": prior_messages},
            config=next_config,
            context=context,
        )

        next_messages = _extract_new_messages(
            prior_messages=prior_messages,
            result_messages=result.get("messages", []),
        )
        return {
            "messages": next_messages,
            "selection": None,
        }

    builder = StateGraph(PdfChatState)
    builder.add_node("run_deep_agent", run_deep_agent)
    builder.add_edge(START, "run_deep_agent")
    return builder.compile(checkpointer=checkpointer)


graph = create_graph()


def _extract_new_messages(
    *,
    prior_messages: Sequence[AnyMessage],
    result_messages: Sequence[AnyMessage],
) -> list[AnyMessage]:
    if len(result_messages) <= len(prior_messages):
        return list(result_messages[-1:]) if result_messages else []
    return list(result_messages[len(prior_messages) :])


__all__ = [
    "PdfChatState",
    "create_graph",
    "create_pdf_deep_agent",
    "extract_selection",
    "get_pdf_deep_agent",
    "graph",
]
