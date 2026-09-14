from __future__ import annotations

import asyncio
import logging
import threading
from uuid import uuid4

import pytest

from app.core.config import EXTERNAL_SOURCE_QUEUE_NAME, Settings
import app.external_sources.scheduler as scheduler_module
from app.external_sources.scheduler import ExternalSourceScheduler
from app.external_sources.task_names import EXTERNAL_SOURCE_SYNC_TASK_NAME
import app.external_sources.task_publisher as publisher_module
from app.external_sources.task_publisher import CeleryExternalSourceTaskPublisher
from tests.app.observability.logging_helpers import capture_app_logger


async def test_start_waits_for_initial_check_and_runs_again_every_five_minutes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert scheduler_module.CHECK_INTERVAL_SECONDS == 300
    monkeypatch.setattr(scheduler_module, "CHECK_INTERVAL_SECONDS", 0.01)
    initial_started = asyncio.Event()
    release_initial = asyncio.Event()
    periodic_ran = asyncio.Event()
    calls = 0
    session_factory = object()

    async def dispatch(factory, publisher, *, index_fingerprints):
        nonlocal calls
        assert factory is session_factory
        assert isinstance(publisher, CeleryExternalSourceTaskPublisher)
        assert set(index_fingerprints) == {"nlab", "stacks", "wikipedia"}
        assert index_fingerprints["wikipedia"] != index_fingerprints["nlab"]
        calls += 1
        if calls == 1:
            initial_started.set()
            await release_initial.wait()
        else:
            periodic_ran.set()
        return ()

    monkeypatch.setattr(scheduler_module, "dispatch_due_external_sources", dispatch)
    scheduler = ExternalSourceScheduler(
        session_factory, settings=Settings(_env_file=None)
    )
    starting = asyncio.create_task(scheduler.start())
    try:
        await asyncio.wait_for(initial_started.wait(), timeout=1)
        assert not starting.done()
        release_initial.set()
        await asyncio.wait_for(starting, timeout=1)
        await asyncio.wait_for(periodic_ran.wait(), timeout=1)
        assert calls >= 2
    finally:
        release_initial.set()
        await starting
        await scheduler.stop()


@pytest.mark.parametrize("failure_mode", ["exception", "timeout"])
@pytest.mark.parametrize("failure_at", [1, 2], ids=["startup", "periodic"])
async def test_transient_dispatch_failure_does_not_end_recurring_checks(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    failure_mode: str,
    failure_at: int,
) -> None:
    monkeypatch.setattr(scheduler_module, "CHECK_INTERVAL_SECONDS", 0.01)
    monkeypatch.setattr(scheduler_module, "DISPATCH_TIMEOUT_SECONDS", 0.01)
    periodic_ran = asyncio.Event()
    calls = 0

    async def dispatch(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == failure_at:
            if failure_mode == "exception":
                raise OSError("broker temporarily unavailable")
            await asyncio.Event().wait()
        if calls > failure_at:
            periodic_ran.set()
        return ()

    monkeypatch.setattr(scheduler_module, "dispatch_due_external_sources", dispatch)
    scheduler = ExternalSourceScheduler(object(), settings=Settings(_env_file=None))
    with capture_app_logger(caplog, logging.ERROR, scheduler_module.__name__):
        try:
            await asyncio.wait_for(scheduler.start(), timeout=1)
            await asyncio.wait_for(periodic_ran.wait(), timeout=1)
        finally:
            await scheduler.stop()

    assert "External-source scheduling check failed; will retry." in caplog.text


async def test_wake_coalesces_requests_without_overlapping_dispatch_and_stop_cancels(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dispatch_started = asyncio.Event()
    dispatch_cancelled = asyncio.Event()
    calls = 0

    async def dispatch(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls > 1:
            dispatch_started.set()
            try:
                await asyncio.Event().wait()
            finally:
                dispatch_cancelled.set()
        return ()

    monkeypatch.setattr(scheduler_module, "dispatch_due_external_sources", dispatch)
    scheduler = ExternalSourceScheduler(object(), settings=Settings(_env_file=None))
    await scheduler.start()
    try:
        scheduler.wake()
        scheduler.wake()
        scheduler.wake()
        await asyncio.wait_for(dispatch_started.wait(), timeout=1)
        scheduler.wake()
        await asyncio.sleep(0)
        assert calls == 2
    finally:
        await asyncio.wait_for(scheduler.stop(), timeout=1)

    assert dispatch_cancelled.is_set()
    assert not any(
        task.get_name() == "external-source-scheduler" for task in asyncio.all_tasks()
    )


async def test_api_lifespan_checks_before_serving_and_cleans_up_across_restarts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import app.main as main_module

    checks = 0

    async def dispatch(*args, **kwargs):
        nonlocal checks
        checks += 1
        return ()

    async def no_runtime(*args, **kwargs):
        return None

    monkeypatch.setattr(scheduler_module, "dispatch_due_external_sources", dispatch)
    monkeypatch.setattr(main_module, "start_pdf_chat_agent", no_runtime)
    monkeypatch.setattr(main_module, "close_pdf_chat_agent", no_runtime)
    monkeypatch.setattr(main_module, "_run_startup_maintenance", no_runtime)
    app = main_module.create_app(Settings(_env_file=None, ocr_enabled=False))
    for starts in (1, 2):
        async with app.router.lifespan_context(app):
            assert checks == starts
            assert (
                len(
                    [
                        task
                        for task in asyncio.all_tasks()
                        if task.get_name() == "external-source-scheduler"
                    ]
                )
                == 1
            )
        assert not any(
            task.get_name() == "external-source-scheduler"
            for task in asyncio.all_tasks()
        )


async def test_task_publication_uses_bounded_connection_off_event_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    event_loop_thread = threading.get_ident()
    token = uuid4()
    settings = Settings(_env_file=None)
    queue_app = publisher_module.get_task_queue_app(settings)
    calls: list[tuple[str, dict[str, object]]] = []

    def send_task(name, **options):
        assert threading.get_ident() != event_loop_thread
        connection = options.pop("connection")
        assert connection.connect_timeout == 5
        assert connection.transport_options == {
            **queue_app.conf.broker_transport_options,
            "socket_connect_timeout": 5,
            "socket_timeout": 5,
            "retry_on_timeout": False,
            "max_retries": 0,
        }
        assert connection.transport_options["visibility_timeout"] > 600
        calls.append((name, options))

    monkeypatch.setattr(queue_app, "send_task", send_task)
    publisher = CeleryExternalSourceTaskPublisher(settings)
    await publisher.publish("nlab", token, 7)

    assert calls == [
        (
            EXTERNAL_SOURCE_SYNC_TASK_NAME,
            {
                "args": ("nlab", str(token), 7),
                "queue": EXTERNAL_SOURCE_QUEUE_NAME,
                "retry": False,
                "expires": 600,
            },
        )
    ]
