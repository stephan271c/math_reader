from __future__ import annotations

from collections.abc import Sequence
from typing import Annotated, Any

from langchain_core.messages import AnyMessage
from langchain_core.runnables import RunnableConfig
from langgraph.config import get_config
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict

from app.langgraph.deep_pdf_chat import PdfChatContext, SelectionInput, get_pdf_deep_agent
from app.langgraph.scope import extract_scope


class PdfChatState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    selection: SelectionInput | None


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


__all__ = ["PdfChatState", "create_graph", "graph"]
