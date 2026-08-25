"""Durable scheduling, lease, and preference fences for corpus synchronization."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
import logging
from typing import Protocol
from uuid import UUID, uuid4

from sqlalchemy import exists, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import EXTERNAL_SOURCE_LEASE_DURATION_SECONDS
from app.external_sources.models import (
    ExternalSourceProjectionStale,
    ExternalSourceSetting,
    ExternalSourceSyncState,
)
from app.settings.external_sources import ExternalSourceSettingsService


LOCAL_SYNC_SOURCES = ("nlab", "stacks", "wikipedia")
SYNC_INTERVAL = timedelta(days=7)
FAILURE_RETRY_INTERVAL = timedelta(hours=6)
DEFAULT_LEASE_DURATION = timedelta(seconds=EXTERNAL_SOURCE_LEASE_DURATION_SECONDS)
logger = logging.getLogger(__name__)


class ExternalSourceLeaseLostError(RuntimeError):
    """The job no longer owns the durable source lease."""


class ExternalSourcePreferenceChanged(RuntimeError):
    """The admitted preference version is no longer current and enabled."""


class ExternalSourceTaskPublisher(Protocol):
    def publish(
        self, source: str, lease_token: UUID, preference_version: int
    ) -> None: ...


@dataclass(frozen=True, slots=True)
class ExternalSourceSyncAdmission:
    source: str
    lease_token: UUID
    preference_version: int


class ExternalSourceSyncStateService:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def acquire_lease(
        self,
        source: str,
        *,
        now: datetime | None = None,
        lease_duration: timedelta = DEFAULT_LEASE_DURATION,
    ) -> UUID | None:
        timestamp = now or datetime.now(UTC)
        state = await self._locked_state(source)
        if state is None:
            state = ExternalSourceSyncState(source=source)
            self.session.add(state)
            await self.session.flush()
        if state.lease_token is not None and (
            state.lease_expires_at is None
            or _as_utc(state.lease_expires_at) > timestamp
        ):
            return None
        token = uuid4()
        state.lease_token = token
        state.lease_expires_at = timestamp + lease_duration
        state.last_error_code = None
        await self.session.flush()
        return token

    async def heartbeat(
        self,
        source: str,
        token: UUID,
        *,
        now: datetime | None = None,
        lease_duration: timedelta = DEFAULT_LEASE_DURATION,
    ) -> None:
        timestamp = now or datetime.now(UTC)
        state = await self._require_lease(source, token, timestamp)
        state.lease_expires_at = timestamp + lease_duration
        await self.session.flush()

    async def claim_admission(
        self,
        source: str,
        admission_token: UUID,
        *,
        now: datetime | None = None,
        lease_duration: timedelta = DEFAULT_LEASE_DURATION,
    ) -> UUID:
        """Rotate a queued admission token into one exclusive execution token."""

        timestamp = now or datetime.now(UTC)
        state = await self._require_lease(source, admission_token, timestamp)
        execution_token = uuid4()
        state.lease_token = execution_token
        state.lease_expires_at = timestamp + lease_duration
        await self.session.flush()
        return execution_token

    async def require_lease(self, source: str, token: UUID) -> None:
        await self._require_lease(source, token, datetime.now(UTC))

    async def record_success(
        self,
        source: str,
        token: UUID,
        checkpoint: str,
        *,
        index_fingerprint: str | None = None,
        now: datetime | None = None,
    ) -> None:
        timestamp = now or datetime.now(UTC)
        state = await self._require_lease(source, token, timestamp)
        state.upstream_commit = checkpoint
        if index_fingerprint is not None:
            state.completed_index_fingerprint = index_fingerprint
        state.reconciliation_incomplete = False
        pending = await self.session.scalar(
            select(exists().where(ExternalSourceProjectionStale.owner_source == source))
        )
        state.next_run_at = timestamp if pending else timestamp + SYNC_INTERVAL
        state.last_error_code = None
        self._release(state)
        await self.session.flush()

    async def record_projection_success(
        self,
        source: str,
        token: UUID,
        index_fingerprint: str,
        *,
        now: datetime | None = None,
    ) -> None:
        """Complete a stored-snapshot migration without owning Git state."""

        timestamp = now or datetime.now(UTC)
        state = await self._require_lease(source, token, timestamp)
        if state.reconciliation_incomplete:
            raise RuntimeError(
                "Cannot complete a projection migration during reconciliation."
            )
        state.completed_index_fingerprint = index_fingerprint
        # A projection-only pass intentionally does not inspect Git. Keep the source
        # immediately due so the next admitted pass can perform the upstream check.
        state.next_run_at = timestamp
        state.last_error_code = None
        self._release(state)
        await self.session.flush()

    async def mark_reconciliation_started(
        self, source: str, token: UUID, *, now: datetime | None = None
    ) -> None:
        """Durably distinguish a full attempt from its last complete checkpoint."""

        state = await self._require_lease(source, token, now or datetime.now(UTC))
        state.reconciliation_incomplete = True
        await self.session.flush()

    async def record_failure(
        self,
        source: str,
        token: UUID,
        error_code: str,
        *,
        now: datetime | None = None,
    ) -> None:
        timestamp = now or datetime.now(UTC)
        state = await self._require_lease(source, token, timestamp)
        state.next_run_at = timestamp + FAILURE_RETRY_INTERVAL
        state.last_error_code = error_code
        self._release(state)
        await self.session.flush()

    async def record_stopped(
        self,
        source: str,
        token: UUID,
        error_code: str,
        *,
        now: datetime | None = None,
    ) -> None:
        """Release an obsolete admission without moving its checkpoint."""

        timestamp = now or datetime.now(UTC)
        state = await self._require_lease(source, token, timestamp)
        state.next_run_at = timestamp
        state.last_error_code = error_code
        self._release(state)
        await self.session.flush()

    async def _locked_state(self, source: str) -> ExternalSourceSyncState | None:
        return await self.session.scalar(
            select(ExternalSourceSyncState)
            .where(ExternalSourceSyncState.source == source)
            .with_for_update()
        )

    async def _require_lease(
        self, source: str, token: UUID, now: datetime
    ) -> ExternalSourceSyncState:
        state = await self._locked_state(source)
        if (
            state is None
            or state.lease_token != token
            or state.lease_expires_at is None
            or _as_utc(state.lease_expires_at) <= now
        ):
            raise ExternalSourceLeaseLostError(f"Lease lost for {source}.")
        return state

    @staticmethod
    def _release(state: ExternalSourceSyncState) -> None:
        state.lease_token = None
        state.lease_expires_at = None


def _as_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


async def require_current_preference(
    session: AsyncSession,
    source: str,
    admitted_version: int,
) -> None:
    setting = await session.get(ExternalSourceSetting, source)
    if (
        setting is None
        or not setting.enabled
        or setting.preference_version != admitted_version
    ):
        raise ExternalSourcePreferenceChanged(
            f"External-source preference changed for {source}."
        )


async def dispatch_due_external_sources(
    session_factory: async_sessionmaker[AsyncSession],
    publisher: ExternalSourceTaskPublisher,
    *,
    now: datetime | None = None,
) -> tuple[ExternalSourceSyncAdmission, ...]:
    """Lease and publish every enabled, due local source exactly once."""

    timestamp = now or datetime.now(UTC)
    admitted: list[ExternalSourceSyncAdmission] = []
    async with session_factory() as session:
        preferences = {
            setting.source: setting
            for setting in await ExternalSourceSettingsService(session).list()
        }
        for source in LOCAL_SYNC_SOURCES:
            preference = preferences[source]
            if not preference.enabled:
                continue
            state = await session.get(ExternalSourceSyncState, source)
            if (
                state is not None
                and state.next_run_at is not None
                and _as_utc(state.next_run_at) > timestamp
            ):
                continue
            token = await ExternalSourceSyncStateService(session).acquire_lease(
                source, now=timestamp
            )
            if token is None:
                continue
            await session.commit()
            admission = ExternalSourceSyncAdmission(
                source=source,
                lease_token=token,
                preference_version=preference.preference_version,
            )
            try:
                publisher.publish(source, token, preference.preference_version)
            except Exception:
                async with session_factory() as failure_session:
                    await ExternalSourceSyncStateService(
                        failure_session
                    ).record_failure(source, token, "publish_failed", now=timestamp)
                    await failure_session.commit()
                logger.error("Failed to publish external-source sync task: %s", source)
                continue
            admitted.append(admission)
    return tuple(admitted)


__all__ = [
    "DEFAULT_LEASE_DURATION",
    "FAILURE_RETRY_INTERVAL",
    "LOCAL_SYNC_SOURCES",
    "SYNC_INTERVAL",
    "ExternalSourceLeaseLostError",
    "ExternalSourcePreferenceChanged",
    "ExternalSourceSyncAdmission",
    "ExternalSourceSyncStateService",
    "dispatch_due_external_sources",
    "require_current_preference",
]
