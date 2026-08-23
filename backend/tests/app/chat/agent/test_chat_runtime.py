from __future__ import annotations

from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

from fastapi import FastAPI
import pytest

import app.chat.agent.runtime as runtime
from app.arxiv.admission import ArxivRequestGate
from app.arxiv.research import ArxivResearchService
from app.chat.agent.checkpoint_preflight import (
    RetainedCheckpointAuditEntry,
    RetainedCheckpointAuditReport,
    RetainedCheckpointPreflightError,
    RetainedCheckpointStatus,
)
from app.chat.exceptions import ChatCheckpointUnavailableError
from app.core.config import get_settings
from app.main import create_app


class _RuntimeTracker:
    def __init__(self) -> None:
        self.entered = 0
        self.exited = 0
        self.created_with: list[Any] = []
        self.arxiv_services: list[ArxivResearchService] = []
        self.preflight_calls: list[tuple[Any, Any]] = []
        self.preflight_report = RetainedCheckpointAuditReport(entries=())
        self.preflight_error: Exception | None = None
        self.checkpointer_error: Exception | None = None


def _patch_runtime(monkeypatch, tracker: _RuntimeTracker) -> None:
    @asynccontextmanager
    async def fake_generate_checkpointer():
        tracker.entered += 1
        if tracker.checkpointer_error is not None:
            raise tracker.checkpointer_error
        try:
            yield f"checkpointer-{tracker.entered}"
        finally:
            tracker.exited += 1

    def fake_create_pdf_chat_agent(
        *,
        checkpointer: Any,
        session_factory: Any,
        settings: Any,
        embedding_runtime: Any,
        arxiv_research_service: ArxivResearchService,
    ):
        tracker.arxiv_services.append(arxiv_research_service)
        agent = {"checkpointer": checkpointer}
        tracker.created_with.append(
            {
                "checkpointer": checkpointer,
                "session_factory": session_factory,
                "settings": settings,
                "embedding_runtime": embedding_runtime,
            }
        )
        return agent

    async def fake_audit_retained_checkpoint_heads(
        *, session: Any, checkpoint_history: Any
    ) -> RetainedCheckpointAuditReport:
        tracker.preflight_calls.append((session, checkpoint_history))
        if tracker.preflight_error is not None:
            raise tracker.preflight_error
        return tracker.preflight_report

    monkeypatch.setattr(runtime, "generate_checkpointer", fake_generate_checkpointer)
    monkeypatch.setattr(runtime, "create_pdf_chat_agent", fake_create_pdf_chat_agent)
    monkeypatch.setattr(
        runtime,
        "audit_retained_checkpoint_heads",
        fake_audit_retained_checkpoint_heads,
    )


def _install_runtime_dependencies(app: FastAPI) -> None:
    @asynccontextmanager
    async def session_factory():
        yield object()

    app.state.session_factory = session_factory
    app.state.settings = get_settings()
    app.state.embedding_runtime = object()
    app.state.arxiv_http_client = object()
    app.state.arxiv_request_gate = ArxivRequestGate()


async def test_start_pdf_chat_agent_stores_agent(monkeypatch) -> None:
    app = FastAPI()
    _install_runtime_dependencies(app)
    tracker = _RuntimeTracker()
    _patch_runtime(monkeypatch, tracker)

    agent = await runtime.start_pdf_chat_agent(app)

    assert agent is app.state.pdf_chat_agent
    assert app.state.pdf_chat_checkpoint_history.checkpointer == "checkpointer-1"
    assert app.state.pdf_chat_checkpoint_preflight == tracker.preflight_report
    assert tracker.entered == 1
    assert len(tracker.preflight_calls) == 1
    assert len(tracker.arxiv_services) == 1
    assert tracker.created_with == [
        {
            "checkpointer": "checkpointer-1",
            "session_factory": app.state.session_factory,
            "settings": app.state.settings,
            "embedding_runtime": app.state.embedding_runtime,
        }
    ]

    await runtime.close_pdf_chat_agent(app)


async def test_start_pdf_chat_agent_rejects_duplicate_start(monkeypatch) -> None:
    app = FastAPI()
    _install_runtime_dependencies(app)
    tracker = _RuntimeTracker()
    _patch_runtime(monkeypatch, tracker)

    agent = await runtime.start_pdf_chat_agent(app)

    with pytest.raises(RuntimeError, match="already initialized"):
        await runtime.start_pdf_chat_agent(app)

    assert app.state.pdf_chat_agent is agent
    assert tracker.entered == 1
    assert len(tracker.arxiv_services) == 1
    assert tracker.created_with == [
        {
            "checkpointer": "checkpointer-1",
            "session_factory": app.state.session_factory,
            "settings": app.state.settings,
            "embedding_runtime": app.state.embedding_runtime,
        }
    ]

    await runtime.close_pdf_chat_agent(app)


async def test_start_pdf_chat_agent_rejects_missing_retained_checkpoint_head(
    monkeypatch,
) -> None:
    app = FastAPI()
    _install_runtime_dependencies(app)
    tracker = _RuntimeTracker()
    tracker.preflight_report = RetainedCheckpointAuditReport(
        entries=(
            RetainedCheckpointAuditEntry(
                thread_id=uuid4(),
                assistant_message_id=uuid4(),
                checkpoint_id="missing-checkpoint",
                status=RetainedCheckpointStatus.MISSING_CHECKPOINT,
            ),
        )
    )
    _patch_runtime(monkeypatch, tracker)

    agent = await runtime.start_pdf_chat_agent(app)

    assert agent is None
    assert tracker.entered == 1
    assert tracker.exited == 0
    assert tracker.created_with == []
    assert getattr(app.state, "pdf_chat_agent", None) is None
    assert isinstance(
        app.state.pdf_chat_checkpoint_preflight_failure,
        RetainedCheckpointPreflightError,
    )
    request = SimpleNamespace(app=app)
    for dependency in (
        runtime.get_pdf_chat_agent,
        runtime.get_pdf_chat_checkpoint_history,
        runtime.get_pdf_chat_checkpoint_forker,
    ):
        with pytest.raises(
            ChatCheckpointUnavailableError, match="history remains readable"
        ):
            await dependency(request)

    await runtime.close_pdf_chat_agent(app)
    assert tracker.exited == 1


async def test_start_pdf_chat_agent_rejects_unavailable_preflight_store(
    monkeypatch,
) -> None:
    app = FastAPI()
    _install_runtime_dependencies(app)
    tracker = _RuntimeTracker()
    tracker.checkpointer_error = OSError("checkpoint database unavailable")
    _patch_runtime(monkeypatch, tracker)

    agent = await runtime.start_pdf_chat_agent(app)

    assert agent is None
    assert tracker.entered == 1
    assert tracker.exited == 0
    assert tracker.created_with == []
    assert isinstance(
        app.state.pdf_chat_checkpoint_preflight_failure,
        RetainedCheckpointPreflightError,
    )
    with pytest.raises(ChatCheckpointUnavailableError):
        await runtime.get_pdf_chat_agent(SimpleNamespace(app=app))

    await runtime.close_pdf_chat_agent(app)


def test_create_app_does_not_initialize_agent_before_lifespan(monkeypatch) -> None:
    monkeypatch.setenv("OCR_ENABLED", "false")
    get_settings.cache_clear()

    app = create_app()

    assert getattr(app.state, "pdf_chat_agent", None) is None
    get_settings.cache_clear()


async def test_create_app_lifespan_starts_and_closes_agent(monkeypatch) -> None:
    monkeypatch.setenv("OCR_ENABLED", "false")
    get_settings.cache_clear()
    tracker = _RuntimeTracker()
    _patch_runtime(monkeypatch, tracker)
    app = create_app()

    assert getattr(app.state, "pdf_chat_agent", None) is None

    async with app.router.lifespan_context(app):
        assert app.state.pdf_chat_agent == {"checkpointer": "checkpointer-1"}
        assert tracker.entered == 1
        assert tracker.exited == 0
        shared_http_client = app.state.arxiv_http_client
        assert shared_http_client.is_closed is False
        [research_service] = tracker.arxiv_services
        assert research_service._http_client is shared_http_client
        assert research_service._gate is app.state.arxiv_request_gate
        assert (
            app.state.arxiv_client.metadata_request_gate is app.state.arxiv_request_gate
        )
        assert app.state.arxiv_client.http_client is app.state.arxiv_http_client

    assert app.state.pdf_chat_agent is None
    assert app.state.pdf_chat_checkpoint_history is None
    assert app.state.pdf_chat_checkpoint_forker is None
    assert app.state.pdf_chat_agent_exit_stack is None
    assert tracker.exited == 1
    assert shared_http_client.is_closed is True
    get_settings.cache_clear()


async def test_close_pdf_chat_agent_exits_owned_checkpointer(monkeypatch) -> None:
    app = FastAPI()
    _install_runtime_dependencies(app)
    tracker = _RuntimeTracker()
    _patch_runtime(monkeypatch, tracker)

    await runtime.start_pdf_chat_agent(app)
    await runtime.close_pdf_chat_agent(app)

    assert tracker.exited == 1
    assert app.state.pdf_chat_agent is None
    assert app.state.pdf_chat_checkpoint_history is None
    assert app.state.pdf_chat_agent_exit_stack is None


async def test_get_pdf_chat_agent_returns_started_agent(monkeypatch) -> None:
    app = FastAPI()
    _install_runtime_dependencies(app)
    tracker = _RuntimeTracker()
    _patch_runtime(monkeypatch, tracker)

    agent = await runtime.start_pdf_chat_agent(app)
    request = SimpleNamespace(app=app)

    assert await runtime.get_pdf_chat_agent(request) is agent

    await runtime.close_pdf_chat_agent(app)


async def test_get_pdf_chat_checkpoint_history_returns_started_history(
    monkeypatch,
) -> None:
    app = FastAPI()
    _install_runtime_dependencies(app)
    tracker = _RuntimeTracker()
    _patch_runtime(monkeypatch, tracker)

    await runtime.start_pdf_chat_agent(app)
    checkpoint_history = app.state.pdf_chat_checkpoint_history
    request = SimpleNamespace(app=app)

    assert await runtime.get_pdf_chat_checkpoint_history(request) is checkpoint_history

    await runtime.close_pdf_chat_agent(app)


async def test_get_pdf_chat_checkpoint_forker_returns_started_forker(
    monkeypatch,
) -> None:
    app = FastAPI()
    _install_runtime_dependencies(app)
    tracker = _RuntimeTracker()
    _patch_runtime(monkeypatch, tracker)

    await runtime.start_pdf_chat_agent(app)
    checkpoint_forker = app.state.pdf_chat_checkpoint_forker
    request = SimpleNamespace(app=app)

    assert await runtime.get_pdf_chat_checkpoint_forker(request) is checkpoint_forker

    await runtime.close_pdf_chat_agent(app)


async def test_get_pdf_chat_agent_requires_lifespan() -> None:
    request = SimpleNamespace(app=FastAPI())

    with pytest.raises(RuntimeError, match="lifespan"):
        await runtime.get_pdf_chat_agent(request)


async def test_get_pdf_chat_checkpoint_history_requires_lifespan() -> None:
    request = SimpleNamespace(app=FastAPI())

    with pytest.raises(RuntimeError, match="lifespan"):
        await runtime.get_pdf_chat_checkpoint_history(request)


async def test_get_pdf_chat_checkpoint_forker_requires_lifespan() -> None:
    request = SimpleNamespace(app=FastAPI())

    with pytest.raises(RuntimeError, match="lifespan"):
        await runtime.get_pdf_chat_checkpoint_forker(request)


async def test_get_pdf_chat_checkpoint_history_requires_started_state_after_close(
    monkeypatch,
) -> None:
    app = FastAPI()
    _install_runtime_dependencies(app)
    tracker = _RuntimeTracker()
    _patch_runtime(monkeypatch, tracker)

    await runtime.start_pdf_chat_agent(app)
    await runtime.close_pdf_chat_agent(app)
    request = SimpleNamespace(app=app)

    with pytest.raises(RuntimeError, match="lifespan"):
        await runtime.get_pdf_chat_checkpoint_history(request)
