"""FastAPI lifecycle hooks for the singleton PDF chat agent runtime.

The compiled LangGraph agent, checkpointer, and checkpoint-history adapter share
one app.state lifetime so checkpoint resources close with the application.
"""

from __future__ import annotations

from contextlib import AsyncExitStack
from typing import cast

from fastapi import FastAPI, Request
import httpx

from app.arxiv.research import ArxivRequestGate, ArxivResearchService
from app.chat.agent.checkpoint_forking import PdfChatCheckpointForker
from app.chat.agent.checkpoint_history import PdfChatCheckpointHistory
from app.chat.agent.checkpointer import generate_checkpointer
from app.chat.agent.pdf_chat import PdfChatAgent, create_pdf_chat_agent


async def start_pdf_chat_agent(app: FastAPI) -> PdfChatAgent:
    """Initialize the app-owned chat agent and checkpoint boundary once."""
    existing_agent = getattr(app.state, "pdf_chat_agent", None)
    if existing_agent is not None:
        raise RuntimeError("PDF chat agent is already initialized.")

    exit_stack = AsyncExitStack()
    try:
        checkpointer = await exit_stack.enter_async_context(generate_checkpointer())
        settings = app.state.settings
        arxiv_http_client = await exit_stack.enter_async_context(
            httpx.AsyncClient(
                headers={"User-Agent": settings.arxiv_user_agent},
                timeout=httpx.Timeout(
                    connect=settings.arxiv_connect_timeout_seconds,
                    read=settings.arxiv_read_timeout_seconds,
                    write=settings.arxiv_read_timeout_seconds,
                    pool=settings.arxiv_connect_timeout_seconds,
                ),
                limits=httpx.Limits(
                    max_connections=1,
                    max_keepalive_connections=1,
                ),
                follow_redirects=False,
            )
        )
        arxiv_research_service = ArxivResearchService(
            arxiv_http_client,
            request_gate=ArxivRequestGate(),
            metadata_max_bytes=settings.arxiv_metadata_max_bytes,
        )
        agent = create_pdf_chat_agent(
            checkpointer=checkpointer,
            session_factory=app.state.session_factory,
            settings=settings,
            embedding_runtime=app.state.embedding_runtime,
            arxiv_research_service=arxiv_research_service,
        )
        checkpoint_history = PdfChatCheckpointHistory(checkpointer=checkpointer)
        checkpoint_forker = PdfChatCheckpointForker(checkpointer=checkpointer)
    except Exception:
        await exit_stack.aclose()
        raise

    app.state.pdf_chat_agent_exit_stack = exit_stack
    app.state.pdf_chat_agent = agent
    app.state.pdf_chat_checkpoint_history = checkpoint_history
    app.state.pdf_chat_checkpoint_forker = checkpoint_forker
    return agent


async def close_pdf_chat_agent(app: FastAPI) -> None:
    """Close checkpoint resources and clear app.state runtime references."""
    exit_stack = getattr(app.state, "pdf_chat_agent_exit_stack", None)
    app.state.pdf_chat_agent = None
    app.state.pdf_chat_checkpoint_history = None
    app.state.pdf_chat_checkpoint_forker = None
    app.state.pdf_chat_agent_exit_stack = None
    if exit_stack is not None:
        await exit_stack.aclose()


async def get_pdf_chat_agent(request: Request) -> PdfChatAgent:
    agent = getattr(request.app.state, "pdf_chat_agent", None)
    if agent is None:
        raise RuntimeError(
            "PDF chat agent is not initialized. Did FastAPI lifespan run?"
        )
    return cast(PdfChatAgent, agent)


async def get_pdf_chat_checkpoint_history(request: Request) -> PdfChatCheckpointHistory:
    checkpoint_history = getattr(request.app.state, "pdf_chat_checkpoint_history", None)
    if checkpoint_history is None:
        raise RuntimeError(
            "PDF chat checkpoint history is not initialized. Did FastAPI lifespan run?"
        )
    return cast(PdfChatCheckpointHistory, checkpoint_history)


async def get_pdf_chat_checkpoint_forker(request: Request) -> PdfChatCheckpointForker:
    checkpoint_forker = getattr(request.app.state, "pdf_chat_checkpoint_forker", None)
    if checkpoint_forker is None:
        raise RuntimeError(
            "PDF chat checkpoint forker is not initialized. Did FastAPI lifespan run?"
        )
    return cast(PdfChatCheckpointForker, checkpoint_forker)


__all__ = [
    "close_pdf_chat_agent",
    "get_pdf_chat_checkpoint_forker",
    "get_pdf_chat_checkpoint_history",
    "get_pdf_chat_agent",
    "start_pdf_chat_agent",
]
