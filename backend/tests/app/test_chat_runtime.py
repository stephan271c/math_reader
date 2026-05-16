from __future__ import annotations

from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any

from fastapi import FastAPI
import pytest

import app.chat.graph.runtime as runtime
from app.core.config import get_settings
from app.main import create_app


class _RuntimeTracker:
    def __init__(self) -> None:
        self.entered = 0
        self.exited = 0
        self.created_with: list[Any] = []


def _patch_runtime(monkeypatch, tracker: _RuntimeTracker) -> None:
    @asynccontextmanager
    async def fake_generate_checkpointer():
        tracker.entered += 1
        try:
            yield f"checkpointer-{tracker.entered}"
        finally:
            tracker.exited += 1

    def fake_create_pdf_chat_agent(*, checkpointer: Any):
        graph = {"checkpointer": checkpointer}
        tracker.created_with.append(checkpointer)
        return graph

    monkeypatch.setattr(runtime, "generate_checkpointer", fake_generate_checkpointer)
    monkeypatch.setattr(runtime, "create_pdf_chat_agent", fake_create_pdf_chat_agent)


async def test_start_pdf_chat_graph_stores_graph(monkeypatch) -> None:
    app = FastAPI()
    tracker = _RuntimeTracker()
    _patch_runtime(monkeypatch, tracker)

    graph = await runtime.start_pdf_chat_graph(app)

    assert graph is app.state.pdf_chat_graph
    assert tracker.entered == 1
    assert tracker.created_with == ["checkpointer-1"]

    await runtime.close_pdf_chat_graph(app)


async def test_start_pdf_chat_graph_rejects_duplicate_start(monkeypatch) -> None:
    app = FastAPI()
    tracker = _RuntimeTracker()
    _patch_runtime(monkeypatch, tracker)

    graph = await runtime.start_pdf_chat_graph(app)

    with pytest.raises(RuntimeError, match="already initialized"):
        await runtime.start_pdf_chat_graph(app)

    assert app.state.pdf_chat_graph is graph
    assert tracker.entered == 1
    assert tracker.created_with == ["checkpointer-1"]

    await runtime.close_pdf_chat_graph(app)


def test_create_app_does_not_initialize_graph_before_lifespan(monkeypatch) -> None:
    monkeypatch.setenv("OCR_ENABLED", "false")
    get_settings.cache_clear()

    app = create_app()

    assert getattr(app.state, "pdf_chat_graph", None) is None
    get_settings.cache_clear()


async def test_create_app_lifespan_starts_and_closes_graph(monkeypatch) -> None:
    monkeypatch.setenv("OCR_ENABLED", "false")
    get_settings.cache_clear()
    tracker = _RuntimeTracker()
    _patch_runtime(monkeypatch, tracker)
    app = create_app()

    assert getattr(app.state, "pdf_chat_graph", None) is None

    async with app.router.lifespan_context(app):
        assert app.state.pdf_chat_graph == {"checkpointer": "checkpointer-1"}
        assert tracker.entered == 1
        assert tracker.exited == 0

    assert app.state.pdf_chat_graph is None
    assert app.state.pdf_chat_graph_exit_stack is None
    assert tracker.exited == 1
    get_settings.cache_clear()


async def test_close_pdf_chat_graph_exits_owned_checkpointer(monkeypatch) -> None:
    app = FastAPI()
    tracker = _RuntimeTracker()
    _patch_runtime(monkeypatch, tracker)

    await runtime.start_pdf_chat_graph(app)
    await runtime.close_pdf_chat_graph(app)

    assert tracker.exited == 1
    assert app.state.pdf_chat_graph is None
    assert app.state.pdf_chat_graph_exit_stack is None


async def test_get_pdf_chat_graph_returns_started_graph(monkeypatch) -> None:
    app = FastAPI()
    tracker = _RuntimeTracker()
    _patch_runtime(monkeypatch, tracker)

    graph = await runtime.start_pdf_chat_graph(app)
    request = SimpleNamespace(app=app)

    assert await runtime.get_pdf_chat_graph(request) is graph

    await runtime.close_pdf_chat_graph(app)


async def test_get_pdf_chat_graph_requires_lifespan() -> None:
    request = SimpleNamespace(app=FastAPI())

    with pytest.raises(RuntimeError, match="lifespan"):
        await runtime.get_pdf_chat_graph(request)
