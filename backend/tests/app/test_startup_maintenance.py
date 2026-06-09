from __future__ import annotations

import asyncio
from contextlib import contextmanager
from datetime import UTC, datetime
import logging
from uuid import uuid4

from fastapi import FastAPI
from sqlalchemy import func, select

from app.core.config import Settings
import app.ingestion.maintenance as extraction_config_maintenance
import app.main as main_module
import app.observability.maintenance as observability_maintenance
from app.observability.models import ObservabilityEvent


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


async def test_startup_maintenance_prunes_observability_rows(
    session_factory,
    monkeypatch,
) -> None:
    observability_maintenance.reset_startup_prune_guard_for_tests()
    extraction_config_maintenance.reset_startup_prune_guard_for_tests()
    monkeypatch.setattr(main_module, "get_session_factory", lambda: session_factory)

    async with session_factory() as session:
        session.add(
            ObservabilityEvent(
                id=uuid4(),
                created_at=datetime(2026, 1, 1, 12, 0, tzinfo=UTC),
                level="info",
                event_type="old_event",
                message="old_event",
            )
        )
        await session.commit()

    app = FastAPI()
    app.state.settings = Settings(_env_file=None, observability_log_retention_days=30)

    await main_module._run_startup_maintenance(app)

    async with session_factory() as session:
        event_count = await session.scalar(select(func.count(ObservabilityEvent.id)))

    assert event_count == 0
    observability_maintenance.reset_startup_prune_guard_for_tests()
    extraction_config_maintenance.reset_startup_prune_guard_for_tests()


@contextmanager
def capture_app_logger(caplog, level: int, logger_name: str):
    app_logger = logging.getLogger("app")
    app_logger.addHandler(caplog.handler)
    caplog.set_level(level, logger=logger_name)
    try:
        yield
    finally:
        app_logger.removeHandler(caplog.handler)
