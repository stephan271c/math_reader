from __future__ import annotations

import asyncio
from contextlib import contextmanager
import logging
from uuid import uuid4

from fastapi import FastAPI

from app.chat.runs.mutation import ChatMutationAuthority
from app.chat.runs.retained import RetainedChatRunExecution, RetainedChatRunManager
from app.chat.runs.service import CanonicalRunBase, PreparedChatRun
from app.chat.streaming.protocol import StartChunk
from app.core.config import Settings
import app.main as main_module
from tests.app.chat_agent_helpers import _prepared_pdf_chat_context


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
    shutdown_order: list[str] = []
    producer_started = asyncio.Event()

    class RecordingRetainedChatRunManager(RetainedChatRunManager):
        async def shutdown(self) -> None:
            await super().shutdown()
            shutdown_order.append("retained-runs")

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
        assert shutdown_order == ["producer-settled", "retained-runs"]
        shutdown_order.append("agent")
        agent_closed = True
        app.state.pdf_chat_agent = None

    monkeypatch.setattr(
        main_module, "_run_startup_maintenance", slow_startup_maintenance
    )
    monkeypatch.setattr(main_module, "start_pdf_chat_agent", start_agent)
    monkeypatch.setattr(main_module, "close_pdf_chat_agent", close_agent)

    app = FastAPI()
    app.state.settings = Settings(_env_file=None, ocr_enabled=False)
    app.state.chat_mutation_authority = ChatMutationAuthority(session_factory)
    retained_manager = RecordingRetainedChatRunManager(
        app.state.chat_mutation_authority
    )
    app.state.retained_chat_run_manager = retained_manager

    manager = main_module._lifespan(app)
    entered = False
    try:
        await asyncio.wait_for(manager.__aenter__(), timeout=0.5)
        entered = True
        assert agent_started is True
        assert maintenance_started.is_set()
        assert not release_maintenance.is_set()

        prepared = PreparedChatRun(
            thread_id=uuid4(),
            human_message_id=uuid4(),
            turn_id=uuid4(),
            agent_input={"messages": []},
            context=_prepared_pdf_chat_context(project_id=uuid4()),
            canonical_base=CanonicalRunBase.initial(),
        )

        async def prepare(_session):
            return prepared

        async def blocked_stream(
            _prepared: PreparedChatRun,
            _execution: RetainedChatRunExecution,
        ):
            producer_started.set()
            try:
                await asyncio.Event().wait()
            finally:
                shutdown_order.append("producer-settled")
            if False:
                yield StartChunk(messageId=str(uuid4()))

        admission = await retained_manager.start(
            thread_id=prepared.thread_id,
            project_id=prepared.context.project_id,
            request_id="req-lifespan-shutdown",
            prepare=prepare,
            stream_factory=blocked_stream,
        )
        await asyncio.wait_for(producer_started.wait(), timeout=0.5)
        await admission.reader.aclose()
    finally:
        release_maintenance.set()
        if entered:
            await asyncio.wait_for(manager.__aexit__(None, None, None), timeout=0.5)

    assert agent_closed is True
    assert shutdown_order == ["producer-settled", "retained-runs", "agent"]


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
