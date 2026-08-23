from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
import logging
from types import SimpleNamespace
from uuid import uuid4

import pytest
from sqlalchemy import select

import app.llm_registry.maintenance as maintenance
import app.llm_registry.routes as registry_routes
from app.llm_registry.models import (
    LlmProvider,
    LlmProviderConnection,
)
from app.core.config import get_settings
from app.llm_registry.contracts import ApiKeySecret
from app.llm_registry.secret_store import LlmApiKeySecretStore
from tests.app.observability.logging_helpers import capture_app_logger


async def test_refresh_pass_is_sequential_and_isolates_provider_failures(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    first, second, third = uuid4(), uuid4(), uuid4()
    active: list[object] = []
    calls: list[object] = []

    async def eligible(_session_factory):
        return first, second, third

    async def refresh(
        _session_factory,
        *,
        provider_id,
        run_at,
        freshness_guard,
        force,
    ) -> bool:
        assert run_at == datetime(2026, 8, 13, tzinfo=UTC)
        assert freshness_guard == timedelta(minutes=5)
        assert force is False
        assert active == []
        active.append(provider_id)
        calls.append(provider_id)
        try:
            await asyncio.sleep(0)
            if provider_id == second:
                raise RuntimeError("provider secret must not reach logs")
            return True
        finally:
            active.remove(provider_id)

    monkeypatch.setattr(maintenance, "_eligible_provider_ids", eligible)
    monkeypatch.setattr(maintenance, "_refresh_provider_if_stale", refresh)

    with capture_app_logger(
        caplog,
        logging.WARNING,
        "app.llm_registry.maintenance",
    ):
        await maintenance.refresh_remote_catalogs(
            object(),
            run_at=datetime(2026, 8, 13, tzinfo=UTC),
        )

    assert calls == [first, second, third]
    messages = [
        record.getMessage()
        for record in caplog.records
        if record.name == "app.llm_registry.maintenance"
    ]
    assert messages == [f"Failed to refresh remote LLM catalog for provider {second}."]
    assert "secret" not in messages[0]


async def test_refresh_loop_runs_immediately_and_reenumerates_when_woken(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    passes = 0
    first_pass = asyncio.Event()
    second_pass = asyncio.Event()

    async def refresh(
        _session_factory,
        *,
        run_at,
        freshness_guard,
        force_provider_ids,
    ) -> None:
        nonlocal passes
        assert run_at.tzinfo is not None
        assert freshness_guard == timedelta(minutes=5)
        passes += 1
        if passes == 1:
            assert force_provider_ids == frozenset()
        else:
            assert len(force_provider_ids) == 1
        (first_pass if passes == 1 else second_pass).set()

    monkeypatch.setattr(maintenance, "refresh_remote_catalogs", refresh)
    refresher = maintenance.LlmCatalogRefresher(
        object(),
        refresh_interval=timedelta(hours=1),
    )
    task = asyncio.create_task(refresher.run())
    try:
        await asyncio.wait_for(first_pass.wait(), timeout=0.5)
        assert passes == 1

        refresher.request_refresh(uuid4())
        await asyncio.wait_for(second_pass.wait(), timeout=0.5)
        assert passes == 2
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task


async def test_refresh_loop_cancellation_awaits_in_progress_pass(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    started = asyncio.Event()
    settled = asyncio.Event()

    async def blocked_refresh(*args, **kwargs) -> None:
        del args, kwargs
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            await asyncio.sleep(0)
            settled.set()

    monkeypatch.setattr(maintenance, "refresh_remote_catalogs", blocked_refresh)
    refresher = maintenance.LlmCatalogRefresher(object())
    task = asyncio.create_task(refresher.run())
    await asyncio.wait_for(started.wait(), timeout=0.5)

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert settled.is_set()


def test_catalog_refresher_rejects_invalid_durations() -> None:
    with pytest.raises(ValueError, match="interval"):
        maintenance.LlmCatalogRefresher(
            object(),
            refresh_interval=timedelta(0),
        )
    with pytest.raises(ValueError, match="freshness"):
        maintenance.LlmCatalogRefresher(
            object(),
            freshness_guard=timedelta(seconds=-1),
        )


async def test_eligible_connections_include_remote_and_compatible_discovery(
    session_factory,
) -> None:
    async with session_factory() as session:
        providers = {
            provider.slug: provider
            for provider in (await session.scalars(select(LlmProvider))).all()
        }
        remote = providers["openai"]
        disabled_connection = providers["anthropic"]
        disabled_provider = providers["openrouter"]
        manual = providers["openai-compatible"]
        secrets = LlmApiKeySecretStore(get_settings().llm_secret_encryption_key)
        session.add_all(
            [
                LlmProviderConnection(
                    provider_id=provider.id,
                    base_url_override=(
                        "http://compatible.test/v1" if provider is manual else None
                    ),
                    api_key_ciphertext=secrets.seal(
                        ApiKeySecret("not-logged")
                    ).storage_value(),
                    enabled=provider is not disabled_connection,
                )
                for provider in (
                    remote,
                    disabled_connection,
                    disabled_provider,
                    manual,
                )
            ]
        )
        await session.commit()

    assert set(await maintenance._eligible_provider_ids(session_factory)) == {
        remote.id,
        disabled_provider.id,
        manual.id,
    }

    async with session_factory() as session:
        connection = await session.get(LlmProviderConnection, remote.id)
        assert connection is not None
        connection.enabled = False
        await session.commit()

    assert set(await maintenance._eligible_provider_ids(session_factory)) == {
        disabled_provider.id,
        manual.id,
    }

    async with session_factory() as session:
        connection = await session.get(LlmProviderConnection, manual.id)
        assert connection is not None
        connection.enabled = False
        await session.commit()

    assert await maintenance._eligible_provider_ids(session_factory) == (
        disabled_provider.id,
    )


async def test_freshness_guard_skips_recent_success_and_refreshes_stale_catalog(
    session_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_at = datetime(2026, 8, 13, 12, 0, tzinfo=UTC)
    async with session_factory() as session:
        provider = await session.scalar(
            select(LlmProvider).where(LlmProvider.slug == "openai")
        )
        assert provider is not None
        # A successful empty catalog has no model row, so freshness must be
        # represented on the provider-owned catalog itself.
        provider.catalog_refreshed_at = run_at - timedelta(minutes=4)
        await session.commit()
        provider_id = provider.id

    refreshes: list[object] = []

    class RecordingService:
        def __init__(self, session) -> None:
            del session

        async def try_models(self, received_provider_id) -> None:
            refreshes.append(received_provider_id)

    monkeypatch.setattr(maintenance, "LlmRegistryService", RecordingService)

    refreshed = await maintenance._refresh_provider_if_stale(
        session_factory,
        provider_id=provider_id,
        run_at=run_at,
        freshness_guard=timedelta(minutes=5),
    )
    assert refreshed is False
    assert refreshes == []

    refreshed = await maintenance._refresh_provider_if_stale(
        session_factory,
        provider_id=provider_id,
        run_at=run_at,
        freshness_guard=timedelta(minutes=5),
        force=True,
    )
    assert refreshed is True
    assert refreshes == [provider_id]
    refreshes.clear()

    async with session_factory() as session:
        stored = await session.get(LlmProvider, provider_id)
        assert stored is not None
        stored.catalog_refreshed_at = run_at - timedelta(minutes=6)
        await session.commit()

    refreshed = await maintenance._refresh_provider_if_stale(
        session_factory,
        provider_id=provider_id,
        run_at=run_at,
        freshness_guard=timedelta(minutes=5),
    )
    assert refreshed is True
    assert refreshes == [provider_id]


async def test_successful_connection_put_wakes_lifespan_refresher(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expected = object()
    wake_calls = 0

    class RecordingRefresher:
        def request_refresh(self, provider_id) -> None:
            nonlocal wake_calls
            assert provider_id == "provider"
            wake_calls += 1

    class RecordingService:
        def __init__(self, session) -> None:
            assert session == "session"

        async def put_connection(self, provider_id, payload):
            assert provider_id == "provider"
            assert payload == "payload"
            return expected

    monkeypatch.setattr(registry_routes, "LlmRegistryService", RecordingService)
    request = SimpleNamespace(
        app=SimpleNamespace(
            state=SimpleNamespace(llm_catalog_refresher=RecordingRefresher())
        )
    )

    result = await registry_routes.put_connection(
        "provider", "payload", request, "session"
    )

    assert result is expected
    assert wake_calls == 1
