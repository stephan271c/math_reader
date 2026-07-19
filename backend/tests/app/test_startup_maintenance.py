from __future__ import annotations

import asyncio
from contextlib import contextmanager
import logging

from fastapi import FastAPI

from app.chat.runs.coordinator import ThreadRunCoordinator
from app.core.config import Settings
import app.main as main_module
from app.ingestion.ocr_providers.glm import GlmOcrProvider


def test_create_app_composes_glm_ocr_provider() -> None:
    app = main_module.create_app(Settings(_env_file=None, ocr_enabled=False))

    assert isinstance(app.state.ocr_provider, GlmOcrProvider)


async def test_lifespan_preserves_shallow_ocr_startup_readiness(
    monkeypatch,
    session_factory,
) -> None:
    readiness_calls: list[bool] = []

    class _Provider:
        async def ensure_ready(self, *, verify_generation: bool = True) -> None:
            readiness_calls.append(verify_generation)

    async def no_op(*args, **kwargs) -> None:
        return None

    monkeypatch.setattr(main_module, "_run_startup_maintenance", no_op)
    monkeypatch.setattr(main_module, "start_pdf_chat_agent", no_op)
    monkeypatch.setattr(main_module, "close_pdf_chat_agent", no_op)

    app = FastAPI()
    app.state.settings = Settings(_env_file=None, ocr_enabled=True)
    app.state.thread_run_coordinator = ThreadRunCoordinator(session_factory)
    app.state.ocr_provider = _Provider()

    async with main_module._lifespan(app):
        assert readiness_calls == [False]

    assert readiness_calls == [False]


async def test_startup_maintenance_logs_and_swallows_step_failures(
    caplog,
    monkeypatch,
) -> None:
    cleanup_called = False

    async def fail_observability_prune(*args, **kwargs):
        raise RuntimeError("database unavailable")

    async def succeed_extraction_cleanup(*args, **kwargs):
        nonlocal cleanup_called
        cleanup_called = True

    monkeypatch.setattr(
        main_module,
        "best_effort_prune_observability_logs_once_per_day",
        fail_observability_prune,
    )
    monkeypatch.setattr(
        main_module,
        "best_effort_prune_extraction_pipeline_configs_once_per_day",
        succeed_extraction_cleanup,
    )

    app = FastAPI()
    app.state.settings = Settings(_env_file=None)

    with capture_app_logger(caplog, logging.WARNING, "app.main"):
        await main_module._run_startup_maintenance(app)

    assert cleanup_called is True
    assert [
        record.message for record in caplog.records if record.name == "app.main"
    ] == ["Startup maintenance step failed: observability log retention."]


async def test_lifespan_does_not_wait_for_startup_maintenance(
    monkeypatch,
    session_factory,
) -> None:
    maintenance_started = asyncio.Event()
    release_maintenance = asyncio.Event()
    agent_started = False
    agent_closed = False

    async def slow_startup_maintenance(app):
        maintenance_started.set()
        await release_maintenance.wait()

    async def start_agent(app):
        nonlocal agent_started
        agent_started = True
        app.state.pdf_chat_agent = object()
        await asyncio.sleep(0)

    async def close_agent(app):
        nonlocal agent_closed
        agent_closed = True
        app.state.pdf_chat_agent = None

    monkeypatch.setattr(
        main_module, "_run_startup_maintenance", slow_startup_maintenance
    )
    monkeypatch.setattr(main_module, "start_pdf_chat_agent", start_agent)
    monkeypatch.setattr(main_module, "close_pdf_chat_agent", close_agent)

    app = FastAPI()
    app.state.settings = Settings(_env_file=None, ocr_enabled=False)
    app.state.thread_run_coordinator = ThreadRunCoordinator(session_factory)

    manager = main_module._lifespan(app)
    entered = False
    try:
        await asyncio.wait_for(manager.__aenter__(), timeout=0.5)
        entered = True
        assert agent_started is True
        assert maintenance_started.is_set()
        assert not release_maintenance.is_set()
    finally:
        release_maintenance.set()
        if entered:
            await asyncio.wait_for(manager.__aexit__(None, None, None), timeout=0.5)

    assert agent_closed is True


async def test_startup_maintenance_calls_both_prune_steps_with_app_dependencies(
    session_factory,
    monkeypatch,
) -> None:
    calls: list[tuple[str, object, object | None]] = []
    monkeypatch.setattr(main_module, "get_session_factory", lambda: session_factory)

    async def prune_observability_logs_once_per_day(
        received_session_factory,
        settings,
    ) -> None:
        calls.append(("observability", received_session_factory, settings))

    async def prune_extraction_pipeline_configs_once_per_day(
        received_session_factory,
    ) -> None:
        calls.append(("extraction", received_session_factory, None))

    monkeypatch.setattr(
        main_module,
        "best_effort_prune_observability_logs_once_per_day",
        prune_observability_logs_once_per_day,
    )
    monkeypatch.setattr(
        main_module,
        "best_effort_prune_extraction_pipeline_configs_once_per_day",
        prune_extraction_pipeline_configs_once_per_day,
    )

    app = FastAPI()
    settings = Settings(_env_file=None, observability_log_retention_days=30)
    app.state.settings = settings

    await main_module._run_startup_maintenance(app)

    assert calls == [
        ("observability", session_factory, settings),
        ("extraction", session_factory, None),
    ]


@contextmanager
def capture_app_logger(caplog, level: int, logger_name: str):
    app_logger = logging.getLogger("app")
    app_logger.addHandler(caplog.handler)
    caplog.set_level(level, logger=logger_name)
    try:
        yield
    finally:
        app_logger.removeHandler(caplog.handler)
