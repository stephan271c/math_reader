from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
import logging
import os
from pathlib import Path
from types import SimpleNamespace
import subprocess
import sys
from uuid import uuid4

from fastapi import FastAPI
import pytest

from app.chat.runs.mutation import ChatMutationAuthority
from app.chat.runs.execution import RetainedChatRunExecution
from app.chat.runs.retained import RetainedChatRunManager
from app.chat.runs.service import CanonicalRunBase, PreparedChatRun
from app.chat.streaming.protocol import StartChunk
from app.core.config import Settings
from app.core.daily_run import DailyRunGate
from app.db.types import (
    EmbeddingStorageConfigurationError,
    PRODUCTION_EMBEDDING_DIMENSIONS,
    validate_production_embedding_dimensions,
)
import app.ingestion.ocr_providers.mineru_runtime as mineru_runtime_module
import app.main as main_module
from app.settings.application_preferences import (
    get_process_boot_ocr_preference,
    GlmOcrPreference,
    MineruOcrPreference,
    OCR_BOOT_PREFERENCE_ENV,
    ApplicationPreferencesError,
    ApplicationPreferencesRepository,
    resolve_process_application_preferences_path,
    serialize_ocr_boot_preference,
)
from tests.app.chat_agent_helpers import _prepared_pdf_chat_context
from tests.app.observability.logging_helpers import capture_app_logger


class _NoOpChatRuntime:
    async def shutdown(self) -> None:
        return None


def _install_noop_chat_runtime(app: FastAPI) -> None:
    app.state.session_factory = object()
    app.state.chat_mutation_authority = _NoOpChatRuntime()
    app.state.retained_chat_run_manager = _NoOpChatRuntime()


@pytest.fixture(autouse=True)
def isolate_external_source_scheduling(monkeypatch: pytest.MonkeyPatch) -> None:
    async def no_scheduling(_scheduler) -> None:
        return None

    monkeypatch.setattr(main_module.ExternalSourceScheduler, "start", no_scheduling)


def test_api_startup_rejects_embedding_width_outside_physical_schema() -> None:
    with pytest.raises(
        EmbeddingStorageConfigurationError,
        match=str(PRODUCTION_EMBEDDING_DIMENSIONS),
    ):
        main_module.create_app(
            Settings(_env_file=None, pgvector_dimensions=3, ocr_enabled=False)
        )


def test_embedding_width_validator_accepts_only_the_production_schema() -> None:
    validate_production_embedding_dimensions(PRODUCTION_EMBEDDING_DIMENSIONS)
    with pytest.raises(EmbeddingStorageConfigurationError):
        validate_production_embedding_dimensions(PRODUCTION_EMBEDDING_DIMENSIONS - 1)


@pytest.mark.toolchain
def test_worker_import_rejects_embedding_width_before_task_registration() -> None:
    environment = os.environ.copy()
    environment["PGVECTOR_DIMENSIONS"] = "3"

    result = subprocess.run(
        [sys.executable, "-c", "import app.celery_app"],
        cwd=Path(__file__).resolve().parents[2],
        env=environment,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )

    assert result.returncode != 0
    assert "EmbeddingStorageConfigurationError" in result.stderr
    assert str(PRODUCTION_EMBEDDING_DIMENSIONS) in result.stderr


async def test_lifespan_captures_only_active_ocr_preference_without_mineru_probe(
    monkeypatch,
) -> None:
    repository = ApplicationPreferencesRepository(
        resolve_process_application_preferences_path()
    )
    active = MineruOcrPreference(
        provider="mineru",
        mineru_path="/opt/mineru/bin/mineru",
    )
    repository.write_ocr(active)
    monkeypatch.setenv(
        OCR_BOOT_PREFERENCE_ENV,
        serialize_ocr_boot_preference(active),
    )
    get_process_boot_ocr_preference.cache_clear()

    async def no_op(*args, **kwargs) -> None:
        return None

    monkeypatch.setattr(main_module, "_run_startup_maintenance", no_op)
    monkeypatch.setattr(main_module, "start_pdf_chat_agent", no_op)
    monkeypatch.setattr(main_module, "close_pdf_chat_agent", no_op)

    def unexpected_resolve(*args, **kwargs):
        del args, kwargs
        pytest.fail("FastAPI lifespan must not resolve MinerU readiness")

    monkeypatch.setattr(
        mineru_runtime_module,
        "discover_mineru",
        unexpected_resolve,
    )

    app = FastAPI()
    app.state.settings = Settings(_env_file=None, ocr_enabled=False)
    _install_noop_chat_runtime(app)

    async with main_module._lifespan(app):
        service = app.state.ocr_settings_service
        assert service.active == active

        repository.write_ocr(MineruOcrPreference(provider="mineru", mineru_path=None))
        status = service.status()

        assert status.active == active
        assert status.configured == MineruOcrPreference(
            provider="mineru",
            mineru_path=None,
        )


async def test_lifespan_keeps_saved_mineru_pending_without_discovery_when_glm_active(
    monkeypatch,
) -> None:
    active = GlmOcrPreference(provider="glmocr")
    configured = MineruOcrPreference(
        provider="mineru",
        mineru_path="/opt/mineru/bin/mineru",
    )
    ApplicationPreferencesRepository(
        resolve_process_application_preferences_path()
    ).write_ocr(configured)
    monkeypatch.setenv(
        OCR_BOOT_PREFERENCE_ENV,
        serialize_ocr_boot_preference(active),
    )
    get_process_boot_ocr_preference.cache_clear()

    async def no_op(*args, **kwargs) -> None:
        return None

    def unexpected_discovery(*args, **kwargs):
        del args, kwargs
        pytest.fail("inactive MinerU must not be discovered or version-probed")

    monkeypatch.setattr(main_module, "_run_startup_maintenance", no_op)
    monkeypatch.setattr(main_module, "start_pdf_chat_agent", no_op)
    monkeypatch.setattr(main_module, "close_pdf_chat_agent", no_op)
    monkeypatch.setattr(mineru_runtime_module, "discover_mineru", unexpected_discovery)
    monkeypatch.setattr(mineru_runtime_module, "_run_process", unexpected_discovery)
    app = FastAPI()
    app.state.settings = Settings(_env_file=None, ocr_enabled=True)
    _install_noop_chat_runtime(app)

    try:
        async with main_module._lifespan(app):
            status = app.state.ocr_settings_service.status()
            assert status.active == active
            assert status.configured == configured
    finally:
        get_process_boot_ocr_preference.cache_clear()


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        pytest.param(None, "required for process startup", id="missing"),
        pytest.param(" ", "must be nonblank", id="blank"),
        pytest.param(
            '{"provider":"unknown"}',
            "invalid OCR preference",
            id="malformed",
        ),
    ],
)
async def test_lifespan_rejects_missing_or_invalid_boot_snapshot(
    monkeypatch: pytest.MonkeyPatch,
    payload: str | None,
    message: str,
) -> None:
    if payload is None:
        monkeypatch.delenv(OCR_BOOT_PREFERENCE_ENV, raising=False)
    else:
        monkeypatch.setenv(OCR_BOOT_PREFERENCE_ENV, payload)
    get_process_boot_ocr_preference.cache_clear()

    with pytest.raises(ApplicationPreferencesError, match=message):
        async with main_module._lifespan(FastAPI()):
            raise AssertionError("lifespan must not start")


async def test_startup_maintenance_logs_and_swallows_step_failures(
    caplog,
    monkeypatch,
) -> None:
    async def fail_checkpoint_cleanup(*args, **kwargs):
        raise RuntimeError("database unavailable")

    monkeypatch.setattr(
        main_module,
        "run_daily_processing_checkpoint_prune",
        fail_checkpoint_cleanup,
    )

    async def no_other_cleanup(*args, **kwargs):
        return None

    monkeypatch.setattr(
        main_module,
        "run_daily_langgraph_checkpoint_cleanup",
        no_other_cleanup,
    )
    monkeypatch.setattr(
        main_module,
        "run_daily_arxiv_read_snapshot_prune",
        no_other_cleanup,
    )

    async def no_context_refresh(_session_factory) -> int:
        return 0

    monkeypatch.setattr(
        main_module,
        "reconcile_missing_model_context_limits",
        no_context_refresh,
    )

    app = FastAPI()
    app.state.session_factory = object()
    app.state.settings = Settings(_env_file=None)
    app.state.chat_mutation_authority = object()
    app.state.pdf_chat_checkpoint_history = SimpleNamespace(checkpointer=object())
    app.state.processing_checkpoint_prune_gate = DailyRunGate()
    app.state.langgraph_checkpoint_cleanup_gate = DailyRunGate()
    app.state.arxiv_read_snapshot_prune_gate = DailyRunGate()

    with capture_app_logger(caplog, logging.WARNING, "app.main"):
        await main_module._run_startup_maintenance(
            app,
            run_at=datetime(2026, 2, 1, tzinfo=UTC),
        )

    assert [
        record.message for record in caplog.records if record.name == "app.main"
    ] == ["Startup maintenance step failed: processing checkpoint cleanup."]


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

    async def slow_startup_maintenance(app, *, run_at):
        assert run_at.tzinfo is not None
        assert agent_started is True
        maintenance_started.set()
        await release_maintenance.wait()

    async def start_agent(app):
        nonlocal agent_started
        agent_started = True
        app.state.pdf_chat_agent = object()
        await asyncio.sleep(0)

    async def close_agent(app):
        nonlocal agent_closed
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
    app.state.session_factory = session_factory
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
        await asyncio.wait_for(maintenance_started.wait(), timeout=0.5)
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


@pytest.mark.parametrize("checkpoint_available", [True, False])
async def test_startup_maintenance_calls_checkpoint_cleanup_with_app_dependencies(
    monkeypatch,
    checkpoint_available: bool,
) -> None:
    session_factory = object()
    run_at = datetime(2026, 2, 1, 0, 0, tzinfo=UTC)
    calls: list[tuple[str, object, object | None, datetime]] = []

    async def prune_processing_checkpoints_once_per_day(
        received_session_factory,
        *,
        gate,
        run_at,
    ) -> None:
        calls.append(("checkpoints", received_session_factory, gate, run_at))

    monkeypatch.setattr(
        main_module,
        "run_daily_processing_checkpoint_prune",
        prune_processing_checkpoints_once_per_day,
    )

    langgraph_gate = DailyRunGate()

    async def cleanup_langgraph_orphans_once_per_day(
        received_session_factory,
        *,
        checkpointer,
        mutation_authority,
        gate,
        run_at,
        batch_size,
    ) -> None:
        assert checkpointer is app.state.pdf_chat_checkpoint_history.checkpointer
        assert batch_size == 100
        assert mutation_authority is app.state.chat_mutation_authority
        calls.append(("langgraph", received_session_factory, gate, run_at))

    monkeypatch.setattr(
        main_module,
        "run_daily_langgraph_checkpoint_cleanup",
        cleanup_langgraph_orphans_once_per_day,
    )

    arxiv_gate = DailyRunGate()

    async def prune_arxiv_snapshots_once_per_day(
        received_session_factory,
        *,
        gate,
        run_at,
        retention,
        batch_size,
    ) -> None:
        assert retention == timedelta(days=30)
        assert batch_size == 100
        calls.append(("arxiv", received_session_factory, gate, run_at))

    monkeypatch.setattr(
        main_module,
        "run_daily_arxiv_read_snapshot_prune",
        prune_arxiv_snapshots_once_per_day,
    )

    async def refresh_context_limits(received_session_factory) -> int:
        calls.append(("context", received_session_factory, None, run_at))
        return 0

    monkeypatch.setattr(
        main_module,
        "reconcile_missing_model_context_limits",
        refresh_context_limits,
    )

    app = FastAPI()
    app.state.session_factory = session_factory
    settings = Settings(_env_file=None)
    app.state.settings = settings
    app.state.chat_mutation_authority = object()
    app.state.pdf_chat_checkpoint_history = SimpleNamespace(checkpointer=object())
    checkpoint_gate = DailyRunGate()
    app.state.processing_checkpoint_prune_gate = checkpoint_gate
    app.state.langgraph_checkpoint_cleanup_gate = langgraph_gate
    app.state.arxiv_read_snapshot_prune_gate = arxiv_gate
    if not checkpoint_available:
        app.state.pdf_chat_checkpoint_history = None

    await main_module._run_startup_maintenance(app, run_at=run_at)

    expected = [
        ("context", session_factory, None, run_at),
        ("checkpoints", session_factory, checkpoint_gate, run_at),
    ]
    if checkpoint_available:
        expected.append(("langgraph", session_factory, langgraph_gate, run_at))
    expected.append(("arxiv", session_factory, arxiv_gate, run_at))
    assert calls == expected
