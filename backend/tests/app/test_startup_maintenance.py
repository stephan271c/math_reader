from __future__ import annotations

import asyncio
from contextlib import contextmanager
import logging

from fastapi import FastAPI
import pytest

from app.core.config import Settings
import app.ingestion.ocr_providers.mineru_runtime as mineru_runtime_module
import app.main as main_module
from app.settings.ocr import (
    get_process_boot_ocr_preference,
    GlmOcrPreference,
    MineruOcrPreference,
    MineruRuntimeStatus,
    OCR_BOOT_PREFERENCE_ENV,
    OcrConfigRepository,
    OcrConfigurationError,
    serialize_ocr_boot_preference,
)


class _NoOpThreadRunCoordinator:
    async def shutdown(self) -> None:
        return None


def test_create_app_does_not_compose_or_probe_an_ocr_provider() -> None:
    app = main_module.create_app(Settings(_env_file=None, ocr_enabled=False))

    assert not hasattr(app.state, "ocr_provider")


async def test_lifespan_captures_one_active_ocr_preference(
    monkeypatch,
) -> None:
    repository = OcrConfigRepository()
    active = MineruOcrPreference(
        provider="mineru",
        mineru_executable="/opt/mineru/bin/mineru",
    )
    repository.write(active)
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
    readiness = MineruRuntimeStatus(
        available=True,
        executable=active.mineru_executable,
        version="2.7.1",
        discovery_source="configured",
        reason=None,
    )
    readiness_calls: list[object] = []

    async def capture_readiness(preference):
        readiness_calls.append(preference)
        return readiness

    monkeypatch.setattr(
        main_module,
        "capture_process_mineru_readiness",
        capture_readiness,
    )

    app = FastAPI()
    app.state.settings = Settings(_env_file=None, ocr_enabled=False)
    app.state.thread_run_coordinator = _NoOpThreadRunCoordinator()

    async with main_module._lifespan(app):
        service = app.state.ocr_settings_service
        assert service.active == active
        assert service.active_mineru_runtime == readiness

        repository.write(MineruOcrPreference(provider="mineru", mineru_executable=None))
        status = service.status()

        assert status.active == active
        assert status.configured == MineruOcrPreference(
            provider="mineru",
            mineru_executable=None,
        )
        assert status.restart_required is True

    assert readiness_calls == [active]


async def test_lifespan_keeps_saved_mineru_pending_without_discovery_when_glm_active(
    monkeypatch,
) -> None:
    active = GlmOcrPreference(provider="glmocr")
    configured = MineruOcrPreference(
        provider="mineru",
        mineru_executable="/opt/mineru/bin/mineru",
    )
    OcrConfigRepository().write(configured)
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
    monkeypatch.setattr(mineru_runtime_module.shutil, "which", unexpected_discovery)
    monkeypatch.setattr(mineru_runtime_module, "_run_process", unexpected_discovery)
    app = FastAPI()
    app.state.settings = Settings(_env_file=None, ocr_enabled=True)
    app.state.thread_run_coordinator = _NoOpThreadRunCoordinator()

    try:
        async with main_module._lifespan(app):
            status = app.state.ocr_settings_service.status()
            assert status.active == active
            assert status.configured == configured
            assert status.restart_required is True
            assert status.active_mineru_runtime is None
    finally:
        get_process_boot_ocr_preference.cache_clear()


async def test_lifespan_keeps_settings_available_when_active_mineru_is_missing(
    monkeypatch,
) -> None:
    repository = OcrConfigRepository()
    active = MineruOcrPreference(provider="mineru", mineru_executable=None)
    repository.write(active)
    monkeypatch.setenv(
        OCR_BOOT_PREFERENCE_ENV,
        serialize_ocr_boot_preference(active),
    )
    get_process_boot_ocr_preference.cache_clear()
    readiness = MineruRuntimeStatus(
        available=False,
        executable=None,
        version=None,
        discovery_source="path",
        reason="MinerU executable was not found on PATH.",
    )

    async def no_op(*args, **kwargs) -> None:
        return None

    async def capture_readiness(preference):
        assert preference == active
        return readiness

    monkeypatch.setattr(main_module, "_run_startup_maintenance", no_op)
    monkeypatch.setattr(main_module, "start_pdf_chat_agent", no_op)
    monkeypatch.setattr(main_module, "close_pdf_chat_agent", no_op)
    monkeypatch.setattr(
        main_module,
        "capture_process_mineru_readiness",
        capture_readiness,
    )
    app = FastAPI()
    app.state.settings = Settings(_env_file=None, ocr_enabled=True)
    app.state.thread_run_coordinator = _NoOpThreadRunCoordinator()

    async with main_module._lifespan(app):
        assert (
            app.state.ocr_settings_service.status().active_mineru_runtime == readiness
        )


async def test_lifespan_keeps_settings_available_when_version_spawn_is_invalid(
    monkeypatch,
) -> None:
    repository = OcrConfigRepository()
    active = MineruOcrPreference(provider="mineru", mineru_executable=None)
    repository.write(active)
    monkeypatch.setenv(
        OCR_BOOT_PREFERENCE_ENV,
        serialize_ocr_boot_preference(active),
    )
    get_process_boot_ocr_preference.cache_clear()

    async def no_op(*args, **kwargs) -> None:
        return None

    async def invalid_spawn(*args, **kwargs):
        raise ValueError("embedded null byte")

    class _Coordinator:
        async def shutdown(self) -> None:
            return None

    monkeypatch.setattr(main_module, "_run_startup_maintenance", no_op)
    monkeypatch.setattr(main_module, "start_pdf_chat_agent", no_op)
    monkeypatch.setattr(main_module, "close_pdf_chat_agent", no_op)
    monkeypatch.setattr(
        mineru_runtime_module.shutil,
        "which",
        lambda name: "/usr/local/bin/mineru",
    )
    monkeypatch.setattr(mineru_runtime_module, "_run_process", invalid_spawn)
    app = FastAPI()
    app.state.settings = Settings(_env_file=None, ocr_enabled=True)
    app.state.thread_run_coordinator = _Coordinator()

    async with main_module._lifespan(app):
        readiness = app.state.ocr_settings_service.status().active_mineru_runtime
        assert readiness is not None
        assert readiness.available is False
        assert readiness.reason == "MinerU executable could not be started."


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

    with pytest.raises(OcrConfigurationError, match=message):
        async with main_module._lifespan(FastAPI()):
            raise AssertionError("lifespan must not start")


async def test_lifespan_does_not_probe_ocr_provider_readiness(
    monkeypatch,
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
    app.state.thread_run_coordinator = _NoOpThreadRunCoordinator()
    app.state.ocr_provider = _Provider()

    async with main_module._lifespan(app):
        assert readiness_calls == []

    assert readiness_calls == []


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
    app.state.thread_run_coordinator = _NoOpThreadRunCoordinator()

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
    monkeypatch,
) -> None:
    session_factory = object()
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
