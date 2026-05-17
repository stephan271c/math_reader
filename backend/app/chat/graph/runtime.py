from __future__ import annotations

from contextlib import AsyncExitStack
from typing import cast

from fastapi import FastAPI, Request

from app.chat.graph.checkpointer import generate_checkpointer
from app.chat.graph.pdf_chat import PdfChatGraph, create_pdf_chat_agent


async def start_pdf_chat_graph(app: FastAPI) -> PdfChatGraph:
    existing_graph = getattr(app.state, "pdf_chat_graph", None)
    if existing_graph is not None:
        raise RuntimeError("PDF chat graph is already initialized.")

    exit_stack = AsyncExitStack()
    try:
        checkpointer = await exit_stack.enter_async_context(generate_checkpointer())
        graph = create_pdf_chat_agent(checkpointer=checkpointer)
    except Exception:
        await exit_stack.aclose()
        raise

    app.state.pdf_chat_graph_exit_stack = exit_stack
    app.state.pdf_chat_graph = graph
    return graph


async def close_pdf_chat_graph(app: FastAPI) -> None:
    exit_stack = getattr(app.state, "pdf_chat_graph_exit_stack", None)
    app.state.pdf_chat_graph = None
    app.state.pdf_chat_graph_exit_stack = None
    if exit_stack is not None:
        await exit_stack.aclose()


async def get_pdf_chat_graph(request: Request) -> PdfChatGraph:
    graph = getattr(request.app.state, "pdf_chat_graph", None)
    if graph is None:
        raise RuntimeError(
            "PDF chat graph is not initialized. Did FastAPI lifespan run?"
        )
    return cast(PdfChatGraph, graph)
