"""FastAPI lifecycle hooks for the singleton PDF chat agent runtime.

The compiled LangGraph agent, checkpointer, and checkpoint-history adapter share
one app.state lifetime so checkpoint resources close with the application.
"""

from __future__ import annotations

from contextlib import AsyncExitStack
from typing import cast

from fastapi import FastAPI, Request

from app.arxiv.research import ArxivResearchService
from app.chat.agent.checkpoint_forking import PdfChatCheckpointForker
from app.chat.agent.checkpoint_history import PdfChatCheckpointHistory
from app.chat.agent.checkpoint_preflight import (
    RetainedCheckpointPreflightError,
    audit_retained_checkpoint_heads,
    require_retained_checkpoint_heads,
)
from app.chat.agent.checkpointer import generate_checkpointer
from app.chat.agent.pdf_chat import PdfChatAgent, create_pdf_chat_agent
from app.chat.exceptions import ChatCheckpointUnavailableError


async def start_pdf_chat_agent(app: FastAPI) -> PdfChatAgent | None:
    """Initialize chat mutation capability without blocking SQL history reads."""
    existing_agent = getattr(app.state, "pdf_chat_agent", None)
    existing_exit_stack = getattr(app.state, "pdf_chat_agent_exit_stack", None)
    if existing_agent is not None or existing_exit_stack is not None:
        raise RuntimeError("PDF chat agent is already initialized.")

    exit_stack = AsyncExitStack()
    checkpoint_history: PdfChatCheckpointHistory | None = None
    checkpoint_preflight = None
    checkpoint_preflight_failure: RetainedCheckpointPreflightError | None = None
    agent: PdfChatAgent | None = None
    checkpoint_forker: PdfChatCheckpointForker | None = None
    try:
        try:
            checkpointer = await exit_stack.enter_async_context(generate_checkpointer())
        except Exception as exc:
            checkpoint_preflight_failure = RetainedCheckpointPreflightError(
                "Retained checkpoint preflight could not open the configured "
                "checkpoint saver."
            )
            checkpoint_preflight_failure.__cause__ = exc
            checkpointer = None
        settings = app.state.settings
        if checkpointer is not None:
            checkpoint_history = PdfChatCheckpointHistory(checkpointer=checkpointer)
            try:
                async with app.state.session_factory() as session:
                    checkpoint_preflight = await audit_retained_checkpoint_heads(
                        session=session,
                        checkpoint_history=checkpoint_history,
                    )
                require_retained_checkpoint_heads(checkpoint_preflight)
            except RetainedCheckpointPreflightError as exc:
                checkpoint_preflight_failure = exc
            except Exception as exc:
                checkpoint_preflight_failure = RetainedCheckpointPreflightError(
                    "Retained checkpoint preflight could not query the application "
                    "database and configured checkpoint saver."
                )
                checkpoint_preflight_failure.__cause__ = exc
        if checkpoint_preflight_failure is None:
            assert checkpointer is not None
            arxiv_research_service = ArxivResearchService(
                app.state.arxiv_http_client,
                request_gate=app.state.arxiv_request_gate,
                metadata_max_bytes=settings.arxiv_metadata_max_bytes,
            )
            agent = create_pdf_chat_agent(
                checkpointer=checkpointer,
                session_factory=app.state.session_factory,
                settings=settings,
                embedding_runtime=app.state.embedding_runtime,
                arxiv_research_service=arxiv_research_service,
            )
            checkpoint_forker = PdfChatCheckpointForker(checkpointer=checkpointer)
    except Exception:
        await exit_stack.aclose()
        raise

    app.state.pdf_chat_agent_exit_stack = exit_stack
    app.state.pdf_chat_agent = agent
    app.state.pdf_chat_checkpoint_history = (
        checkpoint_history if checkpoint_preflight_failure is None else None
    )
    app.state.pdf_chat_checkpoint_forker = checkpoint_forker
    app.state.pdf_chat_checkpoint_preflight = checkpoint_preflight
    app.state.pdf_chat_checkpoint_preflight_failure = checkpoint_preflight_failure
    return agent


async def close_pdf_chat_agent(app: FastAPI) -> None:
    """Close checkpoint resources and clear app.state runtime references."""
    exit_stack = getattr(app.state, "pdf_chat_agent_exit_stack", None)
    app.state.pdf_chat_agent = None
    app.state.pdf_chat_checkpoint_history = None
    app.state.pdf_chat_checkpoint_forker = None
    app.state.pdf_chat_checkpoint_preflight = None
    app.state.pdf_chat_checkpoint_preflight_failure = None
    app.state.pdf_chat_agent_exit_stack = None
    if exit_stack is not None:
        await exit_stack.aclose()


async def get_pdf_chat_agent(request: Request) -> PdfChatAgent:
    agent = getattr(request.app.state, "pdf_chat_agent", None)
    if agent is None:
        _raise_checkpoint_capability_failure(request.app)
        raise RuntimeError(
            "PDF chat agent is not initialized. Did FastAPI lifespan run?"
        )
    return cast(PdfChatAgent, agent)


async def get_pdf_chat_checkpoint_history(request: Request) -> PdfChatCheckpointHistory:
    checkpoint_history = getattr(request.app.state, "pdf_chat_checkpoint_history", None)
    if checkpoint_history is None:
        _raise_checkpoint_capability_failure(request.app)
        raise RuntimeError(
            "PDF chat checkpoint history is not initialized. Did FastAPI lifespan run?"
        )
    return cast(PdfChatCheckpointHistory, checkpoint_history)


async def get_pdf_chat_checkpoint_forker(request: Request) -> PdfChatCheckpointForker:
    checkpoint_forker = getattr(request.app.state, "pdf_chat_checkpoint_forker", None)
    if checkpoint_forker is None:
        _raise_checkpoint_capability_failure(request.app)
        raise RuntimeError(
            "PDF chat checkpoint forker is not initialized. Did FastAPI lifespan run?"
        )
    return cast(PdfChatCheckpointForker, checkpoint_forker)


def _raise_checkpoint_capability_failure(app: FastAPI) -> None:
    failure = getattr(app.state, "pdf_chat_checkpoint_preflight_failure", None)
    if isinstance(failure, RetainedCheckpointPreflightError):
        raise ChatCheckpointUnavailableError(
            "Checkpoint-dependent chat mutations are unavailable because retained "
            "checkpoint startup validation failed. Stored chat history remains "
            "readable."
        ) from failure


__all__ = [
    "close_pdf_chat_agent",
    "get_pdf_chat_checkpoint_forker",
    "get_pdf_chat_checkpoint_history",
    "get_pdf_chat_agent",
    "start_pdf_chat_agent",
]
