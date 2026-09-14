"""API-owned due checks, independent of the long-running corpus worker."""

from __future__ import annotations

import asyncio
import logging

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings
from app.external_sources.background_sync import dispatch_due_external_sources
from app.external_sources.indexing import external_source_index_fingerprints
from app.external_sources.task_publisher import CeleryExternalSourceTaskPublisher


CHECK_INTERVAL_SECONDS = 300
DISPATCH_TIMEOUT_SECONDS = 30
SHUTDOWN_TIMEOUT_SECONDS = 5
logger = logging.getLogger(__name__)


class ExternalSourceScheduler:
    """Own one immediate check and recurring, coalesced checks per API lifespan."""

    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        *,
        settings: Settings,
    ) -> None:
        self._session_factory = session_factory
        self._index_fingerprints = external_source_index_fingerprints(settings)
        self._publisher = CeleryExternalSourceTaskPublisher(settings)
        self._wake = asyncio.Event()
        self._task: asyncio.Task[None] | None = None

    async def start(self) -> None:
        await self._check_due()
        self._task = asyncio.create_task(self._run(), name="external-source-scheduler")

    def wake(self) -> None:
        """Check committed preference changes without waiting five minutes."""

        self._wake.set()

    async def stop(self) -> None:
        if self._task is None:
            return
        self._task.cancel()
        try:
            await asyncio.wait_for(self._task, timeout=SHUTDOWN_TIMEOUT_SECONDS)
        except asyncio.CancelledError:
            pass
        except TimeoutError:
            logger.error("External-source scheduler shutdown timed out.")

    async def _run(self) -> None:
        while True:
            try:
                await asyncio.wait_for(
                    self._wake.wait(), timeout=CHECK_INTERVAL_SECONDS
                )
            except TimeoutError:
                pass
            self._wake.clear()
            await self._check_due()

    async def _check_due(self) -> None:
        try:
            async with asyncio.timeout(DISPATCH_TIMEOUT_SECONDS):
                await dispatch_due_external_sources(
                    self._session_factory,
                    self._publisher,
                    index_fingerprints=self._index_fingerprints,
                )
        except Exception:
            logger.exception("External-source scheduling check failed; will retry.")
