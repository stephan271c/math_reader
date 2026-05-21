from __future__ import annotations

from collections.abc import Callable
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    BaseMessageChunk,
    SystemMessage,
    message_chunk_to_message,
)
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.runtime import Runtime
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.db.session import get_session_factory
from app.chat.graph.chat_model import create_chat_model
from app.chat.graph.tools import build_pdf_chat_tools
from app.chat.graph.types import PdfChatContext


PdfChatGraph = CompiledStateGraph[Any, PdfChatContext, Any, Any]

PDF_CHAT_SYSTEM_PROMPT = (
    "You are an expert assistant for answering questions about project PDF documents.\n\n"
    "Ground every answer in the documents linked to the current project.\n"
    "Use `retrieve_project_context` as the primary evidence-gathering tool. "
    "Use scope='project' for broad questions, scope='current_pdf' for the "
    "currently open PDF, and scope='document' with document_id only after "
    "choosing a specific document.\n"
    "Use `read_file` when you need a specific 1-indexed OCR markdown line window. "
    "It defaults to the current open PDF when one is available.\n"
    "Use `list_project_documents` when you need to understand which documents are available."
)


def create_pdf_chat_agent(
    *,
    model: str | BaseChatModel | None = None,
    checkpointer: Any | None = None,
    session_factory_provider: Callable[
        [], async_sessionmaker[AsyncSession]
    ] = get_session_factory,
) -> PdfChatGraph:
    tools = build_pdf_chat_tools(session_factory_provider=session_factory_provider)
    explicit_model = _resolve_explicit_model(model)

    async def call_model(state: MessagesState, runtime: Runtime[PdfChatContext]):
        chat_model = explicit_model or create_chat_model(context=runtime.context)
        model_with_tools = chat_model.bind_tools(tools)
        messages = [
            SystemMessage(content=build_pdf_chat_system_prompt(runtime.context)),
            *state["messages"],
        ]
        response_chunk: BaseMessageChunk | None = None
        async for chunk in model_with_tools.astream(messages):
            response_chunk = chunk if response_chunk is None else response_chunk + chunk
        if response_chunk is None:
            response = await model_with_tools.ainvoke(messages)
        else:
            response = message_chunk_to_message(response_chunk)
        return {"messages": [response]}

    builder = StateGraph(MessagesState, context_schema=PdfChatContext)
    builder.add_node("agent", call_model)
    builder.add_node("tools", ToolNode(tools))
    builder.add_edge(START, "agent")
    builder.add_conditional_edges(
        "agent", tools_condition, {"tools": "tools", END: END}
    )
    builder.add_edge("tools", "agent")
    return builder.compile(checkpointer=checkpointer)


def get_pdf_chat_agent() -> PdfChatGraph:
    return create_pdf_chat_agent()


def build_pdf_chat_system_prompt(context: PdfChatContext | None) -> str:
    current_pdf_name = (context or {}).get("currentPdfName")
    current_pdf_line = (
        current_pdf_name.strip() if isinstance(current_pdf_name, str) else ""
    )
    lines = [
        PDF_CHAT_SYSTEM_PROMPT,
        "",
        "Turn context:",
        f"- Current open PDF: {current_pdf_line or 'none'}",
    ]

    selection = (context or {}).get("selection")
    if selection is None:
        lines.append("- Active PDF selection: none")
        return "\n".join(lines)

    lines.extend(
        [
            "- Active PDF selection:",
            f"  - Document id: {selection['document_id']}",
            f"  - Pages: {_format_selection_pages(selection['pages'])}",
            "  - Text:",
            _indent_prompt_block(selection["text"]),
        ]
    )
    return "\n".join(lines)


def _format_selection_pages(pages: list[dict[str, Any]]) -> str:
    page_numbers = sorted({page["page_index"] + 1 for page in pages})
    if not page_numbers:
        return "none"
    if len(page_numbers) == 1:
        return str(page_numbers[0])
    return ", ".join(str(page_number) for page_number in page_numbers)


def _indent_prompt_block(text: str) -> str:
    return "\n".join(f"    {line}" if line else "    " for line in text.splitlines())


def _resolve_explicit_model(model: str | BaseChatModel | None) -> BaseChatModel | None:
    if model is None:
        return None
    if isinstance(model, BaseChatModel):
        return model
    return create_chat_model(model=model)


__all__ = [
    "PDF_CHAT_SYSTEM_PROMPT",
    "build_pdf_chat_system_prompt",
    "create_pdf_chat_agent",
    "get_pdf_chat_agent",
    "PdfChatGraph",
]
