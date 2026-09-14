"""Independent ownership renewal and cooperative prefork shutdown.

The heartbeat owns its own event loop and database engine. Downloads, parsing,
embedding, and event-loop stalls in the task cannot starve ownership renewal.
No process-death inference is made from an API restart or broker redelivery.
"""

from __future__ import annotations

import asyncio
from ctypes import c_bool
import logging
from multiprocessing.sharedctypes import RawValue
from threading import Event, Thread
import time
from types import TracebackType
from uuid import UUID

from celery import signals
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker
from sqlalchemy.exc import SQLAlchemyError

from app.core.config import (
    EXTERNAL_SOURCE_HEARTBEAT_INTERVAL_SECONDS,
    EXTERNAL_SOURCE_LEASE_DURATION_SECONDS,
    Settings,
)
from app.db.session import task_session_factory_context
from app.external_sources.background_sync import (
    ExternalSourceSyncStateService,
    ExternalSourceLeaseLostError,
    ExternalSourcePreferenceChanged,
    require_current_preference,
)


logger = logging.getLogger(__name__)
HEARTBEAT_DATABASE_TIMEOUT_SECONDS = 10
# Created before prefork, inherited by children. A single byte avoids taking a
# multiprocessing lock in Celery's POSIX signal handler. Never shared with API.
_worker_stopping = RawValue(c_bool, False)


@signals.worker_init.connect
def _reset_worker_shutdown(**_: object) -> None:
    _worker_stopping.value = False


@signals.worker_shutting_down.connect
def _request_worker_shutdown(**_: object) -> None:
    _worker_stopping.value = True


class ExternalSourceExecution:
    """Renew one execution, and request cancellation when it must stop.

    Cancellation settles in the synchronizer, which rolls back publication and
    joins mutable workspace operations before recording interruption. If it
    cannot settle within the launcher's grace period, forced death leaves the
    last lease to expire. This class never releases a lease on a worker's behalf.
    """

    def __init__(
        self,
        source: str,
        token: UUID,
        preference_version: int,
        *,
        settings: Settings,
        session_factory: async_sessionmaker[AsyncSession],
    ) -> None:
        self.source = source
        self.token = token
        self.preference_version = preference_version
        engine = session_factory.kw["bind"]
        assert isinstance(engine, AsyncEngine)
        self.settings = settings.model_copy(
            update={"database_url": engine.url.render_as_string(hide_password=False)}
        )
        self._stop = Event()
        self._thread: Thread | None = None

    async def __aenter__(self) -> ExternalSourceExecution:
        loop = asyncio.get_running_loop()
        task = asyncio.current_task()
        assert task is not None

        def request_cancellation() -> None:
            if not self._stop.is_set() and not task.done():
                task.cancel()

        def maintain() -> None:
            try:
                asyncio.run(self._maintain())
            except Exception:
                logger.exception(
                    "External-source source=%s attempt=%s stage=ownership-lost",
                    self.source,
                    self.token,
                )
            if not self._stop.is_set():
                loop.call_soon_threadsafe(request_cancellation)

        self._thread = Thread(
            target=maintain,
            name=f"external-source-{self.source}-heartbeat",
            daemon=True,
        )
        self._thread.start()
        logger.info(
            "External-source source=%s attempt=%s stage=running",
            self.source,
            self.token,
        )
        return self

    async def _maintain(self) -> None:
        async with task_session_factory_context(settings=self.settings) as factory:
            next_heartbeat = 0.0
            renewed_at = time.monotonic()
            delayed = False
            while not self._stop.is_set():
                if _worker_stopping.value:
                    return
                # Cancel conservatively before expiry if the DB stays unavailable.
                # One blocked renewal does not revoke an otherwise valid lease.
                deadline = (
                    renewed_at
                    + EXTERNAL_SOURCE_LEASE_DURATION_SECONDS
                    - EXTERNAL_SOURCE_HEARTBEAT_INTERVAL_SECONDS
                )
                if time.monotonic() >= deadline:
                    raise ExternalSourceLeaseLostError(
                        f"Ownership renewal deadline reached for {self.source}."
                    )
                if time.monotonic() >= next_heartbeat:
                    try:
                        async with asyncio.timeout(
                            min(
                                HEARTBEAT_DATABASE_TIMEOUT_SECONDS,
                                deadline - time.monotonic(),
                            )
                        ):
                            async with factory() as session, session.begin():
                                await require_current_preference(
                                    session, self.source, self.preference_version
                                )
                                await ExternalSourceSyncStateService(session).heartbeat(
                                    self.source, self.token
                                )
                    except (
                        ExternalSourceLeaseLostError,
                        ExternalSourcePreferenceChanged,
                    ):
                        raise
                    except (OSError, TimeoutError, SQLAlchemyError):
                        if not delayed:
                            logger.warning(
                                "External-source source=%s attempt=%s stage=heartbeat-delayed",
                                self.source,
                                self.token,
                            )
                        delayed = True
                    else:
                        renewed_at = time.monotonic()
                        delayed = False
                    next_heartbeat = (
                        time.monotonic() + EXTERNAL_SOURCE_HEARTBEAT_INTERVAL_SECONDS
                    )
                # This wait runs on the private heartbeat thread, never the API
                # or task loop. Shutdown is observed within one second.
                self._stop.wait(1)

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self._stop.set()
        assert self._thread is not None
        await asyncio.shield(
            asyncio.to_thread(self._thread.join, HEARTBEAT_DATABASE_TIMEOUT_SECONDS + 2)
        )
