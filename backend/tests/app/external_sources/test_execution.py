from __future__ import annotations

import asyncio
import time

import pytest
from sqlalchemy import select

from app.core.config import Settings
from app.external_sources.background_sync import ExternalSourceSyncStateService
from app.external_sources.execution import ExternalSourceExecution
import app.external_sources.execution as execution_module
from app.external_sources.models import (
    ExternalSourcePreferenceSource,
    ExternalSourceSetting,
    ExternalSourceSyncState,
)
from app.settings.external_sources import ExternalSourceSettingsService


async def test_heartbeat_retries_lock_contention_and_renews_while_task_loop_blocks(
    session_factory, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(execution_module, "HEARTBEAT_DATABASE_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(
        execution_module, "EXTERNAL_SOURCE_HEARTBEAT_INTERVAL_SECONDS", 0.05
    )
    async with session_factory() as session:
        await ExternalSourceSettingsService(session).list()
        token = await ExternalSourceSyncStateService(session).acquire_lease("nlab")
        assert token is not None
        await session.commit()
        original = await session.get(ExternalSourceSyncState, "nlab")
        expiry = original.lease_expires_at

    async with ExternalSourceExecution(
        "nlab",
        token,
        1,
        settings=Settings(_env_file=None),
        session_factory=session_factory,
    ):
        async with session_factory() as publication, publication.begin():
            await publication.scalar(
                select(ExternalSourceSetting)
                .where(ExternalSourceSetting.source == "nlab")
                .with_for_update()
            )
            # The private DB renewal times out on the publication fence. It must
            # retry within the lease instead of cancelling healthy publication.
            async with asyncio.timeout(3):
                while "stage=heartbeat-delayed" not in caplog.text:
                    await asyncio.sleep(0.02)
        # Block the task event loop deliberately; renewal uses its own thread.
        time.sleep(1.2)
        async with session_factory() as session:
            state = await session.get(ExternalSourceSyncState, "nlab")
            assert state.lease_token == token
            assert state.lease_expires_at > expiry


async def test_preference_loss_cancels_execution_without_releasing_another_owner(
    session_factory, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        execution_module, "EXTERNAL_SOURCE_HEARTBEAT_INTERVAL_SECONDS", 0.05
    )
    async with session_factory() as session:
        await ExternalSourceSettingsService(session).list()
        token = await ExternalSourceSyncStateService(session).acquire_lease("nlab")
        assert token is not None
        await session.commit()
    with pytest.raises(asyncio.CancelledError):
        async with ExternalSourceExecution(
            "nlab",
            token,
            1,
            settings=Settings(_env_file=None),
            session_factory=session_factory,
        ):
            async with session_factory() as session:
                await ExternalSourceSettingsService(session).update(
                    ExternalSourcePreferenceSource.NLAB, enabled=False
                )
            await asyncio.sleep(3)
    async with session_factory() as session:
        state = await session.get(ExternalSourceSyncState, "nlab")
        # Settlement belongs to the synchronizer after rollback/workspace exit.
        assert state.lease_token == token
        assert state.last_successful_check_at is None
