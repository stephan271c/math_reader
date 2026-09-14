"""PostgreSQL/Redis contracts across actual Celery prefork worker loss."""

from __future__ import annotations

import asyncio
from contextlib import AsyncExitStack, asynccontextmanager
from datetime import UTC, datetime, timedelta
import json
import os
from pathlib import Path
import signal
import subprocess
import sys

import pytest
from redis.asyncio import Redis
from sqlalchemy import select
from sqlalchemy.orm import selectinload

from app.core.config import Settings
from app.external_sources.background_sync import dispatch_due_external_sources
from app.external_sources.models import (
    ExternalSourceDocument,
    ExternalSourcePreferenceSource,
    ExternalSourceSyncState,
)
from app.external_sources.task_publisher import CeleryExternalSourceTaskPublisher
from app.settings.external_sources import ExternalSourceSettingsService
from tests.redis_support import redis_server_url as redis_server_url
from tests.safety import sanitized_subprocess_env


pytestmark = pytest.mark.postgres_concurrency


def _git(repository: Path, *arguments: str) -> str:
    return subprocess.run(
        ["git", *arguments],
        cwd=repository,
        env=sanitized_subprocess_env(),
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    ).stdout.strip()


def _events(control: Path) -> list[dict]:
    path = control / "events.jsonl"
    if not path.exists():
        return []
    # Each event is one append; ignore a final line still being written.
    return [
        json.loads(line)
        for line in path.read_text().splitlines(keepends=True)
        if line.endswith("\n")
    ]


async def _wait_until(condition, *, seconds: float = 30):
    async with asyncio.timeout(seconds):
        while not (value := condition()):
            await asyncio.sleep(0.1)
    return value


@asynccontextmanager
async def _worker(configuration: Path, control: Path):
    backend = Path(__file__).resolve().parents[3]
    log_path = control / "worker.log"
    with log_path.open("a", encoding="utf-8") as output:
        process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "tests.app.external_sources.delivery_worker",
                str(configuration),
            ],
            cwd=control,
            env=sanitized_subprocess_env({"PYTHONPATH": str(backend)}),
            stdout=output,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            yield process
        finally:
            (control / "release").touch()
            if process.poll() is None:
                process.terminate()
                try:
                    await asyncio.to_thread(process.wait, timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    await asyncio.to_thread(process.wait, timeout=5)
            assert process.returncode == 0, log_path.read_text(encoding="utf-8")


async def test_broker_failure_gap_recovers_once_under_concurrent_dispatch(
    session_factory,
    redis_server_url,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Celery consults this environment variable before its configured broker.
    monkeypatch.delenv("CELERY_BROKER_URL")
    async with session_factory() as session:
        await ExternalSourceSettingsService(session).update(
            ExternalSourcePreferenceSource.STACKS, enabled=False
        )
    broken_publisher = CeleryExternalSourceTaskPublisher(
        Settings(
            _env_file=None,
            celery_broker_url=f"redis+socket://{tmp_path / 'missing.sock'}",
        )
    )
    now = datetime.now(UTC)
    assert (
        await dispatch_due_external_sources(session_factory, broken_publisher, now=now)
        == ()
    )
    async with session_factory() as session:
        state = await session.get(ExternalSourceSyncState, "nlab")
        token = state.lease_token
        assert token is not None
        assert state.ownership_kind == "queued"
        assert state.last_successful_check_at is None

    publisher = CeleryExternalSourceTaskPublisher(
        Settings(
            _env_file=None,
            celery_broker_url=redis_server_url.replace("unix://", "redis+socket://", 1),
        )
    )
    assert (
        await dispatch_due_external_sources(
            session_factory, publisher, now=now + timedelta(minutes=5)
        )
        == ()
    )
    triggers = await asyncio.gather(
        *(
            dispatch_due_external_sources(
                session_factory, publisher, now=now + timedelta(minutes=11)
            )
            for _ in range(8)
        )
    )
    [admission] = [admission for result in triggers for admission in result]
    assert admission.lease_token == token
    async with Redis.from_url(redis_server_url) as broker:
        assert await broker.llen("math_reader.external_sources") == 1


@pytest.mark.parametrize("interruption", ("child-kill", "worker-term"))
async def test_prefork_interruption_discards_redelivery_and_recovers_committed_batch(
    postgres_database,
    session_factory,
    redis_server_url,
    tmp_path: Path,
    interruption: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("CELERY_BROKER_URL")
    upstream = tmp_path / "upstream"
    upstream.mkdir()
    _git(upstream, "init", "--initial-branch=main")
    _git(upstream, "config", "user.email", "sync-test@example.invalid")
    _git(upstream, "config", "user.name", "Sync Test")
    for key, body in (("1", "RETAIN_COMMITTED"), ("2", "BLOCK_UNCOMMITTED")):
        page = upstream / "pages" / key
        page.mkdir(parents=True)
        (page / "name").write_text(f"Page {key}", encoding="utf-8")
        (page / "content.md").write_text(f"# Page {key}\n\n{body}.\n", encoding="utf-8")
    _git(upstream, "add", ".")
    _git(upstream, "commit", "-m", "Initial fixture snapshot")

    async with session_factory() as session:
        await ExternalSourceSettingsService(session).update(
            ExternalSourcePreferenceSource.STACKS, enabled=False
        )
    broker = redis_server_url.replace("unix://", "redis+socket://", 1)
    settings = Settings(_env_file=None, celery_broker_url=broker)
    publisher = CeleryExternalSourceTaskPublisher(settings)
    admitted_at = datetime.now(UTC)
    [admission] = await dispatch_due_external_sources(
        session_factory, publisher, now=admitted_at
    )
    assert admission.source == "nlab"
    # A broker-committed message may wait behind a long source. Retrying its
    # bounded publication window must preserve the current admission authority.
    assert (
        await dispatch_due_external_sources(
            session_factory, publisher, now=admitted_at + timedelta(minutes=5)
        )
        == ()
    )
    [republished] = await dispatch_due_external_sources(
        session_factory, publisher, now=admitted_at + timedelta(minutes=11)
    )
    assert republished.lease_token == admission.lease_token

    control = tmp_path / "control"
    control.mkdir()
    configuration = control / "worker.json"
    configuration.write_text(
        json.dumps(
            {
                "schema": postgres_database.schema,
                "control": str(control),
                "environment": {
                    "DATABASE_URL": postgres_database.url.set(
                        drivername="postgresql+asyncpg"
                    ).render_as_string(hide_password=False),
                    "CELERY_BROKER_URL": broker,
                    "CELERY_WORKER_ROLE": "external_source",
                    "EXTERNAL_SOURCE_NLAB_REPOSITORY_URL": str(upstream),
                    "EXTERNAL_SOURCE_NLAB_BRANCH": "main",
                    "EXTERNAL_SOURCE_CORPORA_DIR": str(tmp_path / "corpora"),
                    "EXTERNAL_SOURCE_EMBEDDING_GROUP_MAX_DOCUMENTS": "1",
                    "EXTERNAL_SOURCE_SYNC_GIT_TIMEOUT_SECONDS": "10",
                    "OCR_ENABLED": "false",
                    "OCR_MANAGE_CONTAINER": "false",
                },
            }
        ),
        encoding="utf-8",
    )

    async with AsyncExitStack() as workers:
        process = await workers.enter_async_context(_worker(configuration, control))
        await _wait_until(lambda: (control / "blocked.json").exists())
        child_pid = json.loads((control / "blocked.json").read_text())["pid"]
        assert child_pid != process.pid
        async with session_factory() as session:
            [retained] = (
                await session.scalars(
                    select(ExternalSourceDocument).options(
                        selectinload(ExternalSourceDocument.chunks)
                    )
                )
            ).all()
            assert retained.source_key == "pages/1/content.md"
            retained_id, retained_chunk_id = retained.id, retained.chunks[0].id
            retained_vector = list(retained.chunks[0].embedding)
            state = await session.get(ExternalSourceSyncState, "nlab")
            running_token, first_expiry = state.lease_token, state.lease_expires_at
            assert running_token != admission.lease_token
            assert state.last_successful_check_at is None

        if interruption == "child-kill":
            # The actual production heartbeat renews while inference is blocked.
            async with asyncio.timeout(30):
                while True:
                    async with session_factory() as session:
                        state = await session.get(ExternalSourceSyncState, "nlab")
                        if state.lease_expires_at > first_expiry + timedelta(seconds=5):
                            break
                    await asyncio.sleep(0.2)
        assert await dispatch_due_external_sources(session_factory, publisher) == ()
        if interruption == "child-kill":
            os.kill(child_pid, signal.SIGKILL)
            # A replacement child discards the broker's old admission; durable
            # recovery must not depend on that redelivery claiming new authority.
            await _wait_until(
                lambda: [
                    event for event in _events(control) if event["event"] == "postrun"
                ]
            )
            async with session_factory() as session:
                state = await session.get(ExternalSourceSyncState, "nlab")
                assert state.lease_token == running_token
                assert state.last_successful_check_at is None
                # Controlled expiry proves crash recovery without a two-minute sleep.
                state.lease_expires_at = datetime.now(UTC) - timedelta(seconds=1)
                await session.commit()
        else:
            process.terminate()
            async with asyncio.timeout(10):
                while True:
                    async with session_factory() as session:
                        state = await session.get(ExternalSourceSyncState, "nlab")
                        if state.lease_token is None:
                            break
                    await asyncio.sleep(0.1)
            assert state.last_error_code == "interrupted"
            assert state.last_successful_check_at is None
            assert state.next_run_at <= datetime.now(UTC)
            # Inference is a pure operation: shutdown may settle publication while
            # the executor rejoins it. Release it only after interruption is durable.
            (control / "release").touch()
            await asyncio.to_thread(process.wait, timeout=10)
            assert process.returncode == 0
            await workers.enter_async_context(_worker(configuration, control))

        (upstream / "pages/2/content.md").write_text(
            "# Page 2\n\nLATEST_RECOVERED.\n", encoding="utf-8"
        )
        _git(upstream, "add", ".")
        _git(upstream, "commit", "-m", "Latest fixture snapshot")
        latest_commit = _git(upstream, "rev-parse", "HEAD")
        [replacement] = await dispatch_due_external_sources(session_factory, publisher)
        assert replacement.lease_token != admission.lease_token
        async with asyncio.timeout(30):
            while True:
                async with session_factory() as session:
                    state = await session.get(ExternalSourceSyncState, "nlab")
                    if state.last_successful_check_at is not None:
                        break
                await asyncio.sleep(0.1)
        assert state.upstream_commit == latest_commit
        assert state.lease_token is None
        completed_at, next_run = state.last_successful_check_at, state.next_run_at
        assert next_run == completed_at + timedelta(days=7)
        async with session_factory() as session:
            documents = (
                await session.scalars(
                    select(ExternalSourceDocument)
                    .options(selectinload(ExternalSourceDocument.chunks))
                    .order_by(ExternalSourceDocument.source_key)
                )
            ).all()
            assert len(documents) == 2
            assert documents[0].id == retained_id
            assert documents[0].chunks[0].id == retained_chunk_id
            assert list(documents[0].chunks[0].embedding) == retained_vector
            assert "LATEST_RECOVERED" in documents[1].markdown
        inference = [
            event for event in _events(control) if event["event"] == "embedding"
        ]
        assert (
            sum(
                "RETAIN_COMMITTED" in text
                for event in inference
                for text in event["texts"]
            )
            == 1
        )

        deliveries_before = sum(
            event["event"] == "postrun" for event in _events(control)
        )
        await publisher.publish(
            "nlab", admission.lease_token, admission.preference_version
        )
        await _wait_until(
            lambda: (
                sum(event["event"] == "postrun" for event in _events(control))
                > deliveries_before
            )
        )
        async with session_factory() as session:
            state = await session.get(ExternalSourceSyncState, "nlab")
            assert state.upstream_commit == latest_commit
            assert state.last_successful_check_at == completed_at
            assert state.next_run_at == next_run
            assert state.lease_token is None

    # Reopening the worker and dispatcher cannot manufacture another due run.
    ready_before = sum(event["event"] == "ready" for event in _events(control))
    async with _worker(configuration, control):
        await _wait_until(
            lambda: (
                sum(event["event"] == "ready" for event in _events(control))
                > ready_before
            )
        )
        assert await dispatch_due_external_sources(session_factory, publisher) == ()
