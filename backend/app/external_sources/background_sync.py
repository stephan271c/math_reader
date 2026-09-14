"""Durable scheduling, lease, and preference fences for corpus synchronization."""

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
import logging
from typing import Protocol
from uuid import UUID, uuid4

from sqlalchemy import exists, select
from sqlalchemy.dialects.postgresql import insert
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
QUEUED_REDELIVERY_INTERVAL = timedelta(minutes=10)
logger = logging.getLogger(__name__)


class ExternalSourceLeaseLostError(RuntimeError):
    """The job no longer owns the durable source lease."""


class ExternalSourcePreferenceChanged(RuntimeError):
    """The admitted preference version is no longer current and enabled."""


class ExternalSourceTaskPublisher(Protocol):
    async def publish(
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
        state = await self._ensure_locked_state(source)
        if state.lease_token is not None and (
            state.lease_expires_at is None
            or _as_utc(state.lease_expires_at) > timestamp
        ):
            return None
        token = uuid4()
        state.lease_token = token
        state.lease_expires_at = timestamp + lease_duration
        state.ownership_kind = "running"
        state.last_attempt_started_at = timestamp
        state.last_error_code = None
        await self.session.flush()
        return token

    async def admit_due(
        self,
        source: str,
        *,
        now: datetime,
        index_fingerprint: str | None = None,
    ) -> ExternalSourceSyncAdmission | None:
        # Preference first, then state: publication uses the same lock order.
        # ON CONFLICT also serializes first use, where SELECT FOR UPDATE alone
        # cannot lock a row that does not yet exist.
        preference = await self.session.scalar(
            select(ExternalSourceSetting)
            .where(ExternalSourceSetting.source == source)
            .with_for_update()
            .execution_options(populate_existing=True)
        )
        if preference is None or not preference.enabled:
            return None
        state = await self._ensure_locked_state(source)
        if state.lease_token is not None:
            if state.ownership_kind == "queued":
                if state.admission_preference_version == preference.preference_version:
                    if (
                        state.lease_expires_at is not None
                        and _as_utc(state.lease_expires_at) > now
                    ):
                        return None
                    # Recover an uncertain/lost broker publication using the SAME
                    # admission. Queue wait is not worker health, nor a new attempt.
                    state.lease_expires_at = now + QUEUED_REDELIVERY_INTERVAL
                    return ExternalSourceSyncAdmission(
                        source, state.lease_token, preference.preference_version
                    )
                self._release(state)
            elif (
                state.lease_expires_at is not None
                and _as_utc(state.lease_expires_at) > now
            ):
                return None
            else:
                state.last_error_code = "interrupted"
                state.reconciliation_incomplete = True
                state.next_run_at = now
                self._release(state)

        pending_repair = await self.session.scalar(
            select(exists().where(ExternalSourceProjectionStale.owner_source == source))
        )
        pipeline_changed = (
            index_fingerprint is not None
            and state.completed_index_fingerprint != index_fingerprint
        )
        # Actual failures retain their retry backoff, including failed repairs.
        in_backoff = state.last_error_code not in (
            None,
            "interrupted",
            "preference_changed",
        )
        if state.next_run_at is not None and _as_utc(state.next_run_at) > now:
            if in_backoff or not (
                pending_repair or pipeline_changed or state.reconciliation_incomplete
            ):
                return None
        token = uuid4()
        state.lease_token = token
        state.lease_expires_at = now + QUEUED_REDELIVERY_INTERVAL
        state.ownership_kind = "queued"
        state.admission_preference_version = preference.preference_version
        await self.session.flush()
        return ExternalSourceSyncAdmission(source, token, preference.preference_version)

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
        state = await self._locked_state(source)
        if (
            state is None
            or state.lease_token != admission_token
            or state.ownership_kind != "queued"
        ):
            raise ExternalSourceLeaseLostError(f"Admission superseded for {source}.")
        execution_token = uuid4()
        state.lease_token = execution_token
        state.lease_expires_at = timestamp + lease_duration
        state.ownership_kind = "running"
        state.last_attempt_started_at = timestamp
        state.last_error_code = None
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
        state.last_successful_check_at = timestamp
        if index_fingerprint is not None:
            state.completed_index_fingerprint = index_fingerprint
        state.reconciliation_incomplete = False
        pending = await self.session.scalar(
            select(exists().where(ExternalSourceProjectionStale.owner_source == source))
        )
        state.next_run_at = timestamp if pending else timestamp + SYNC_INTERVAL
        state.last_error_code = None
        self._log_settlement(source, token, "completed", state)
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
        # Local repair never checks upstream. Preserve the success fact and keep
        # the existing policy: a following admission performs the upstream check.
        state.next_run_at = timestamp
        state.last_error_code = None
        self._log_settlement(source, token, "projection-completed", state)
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
        self._log_settlement(source, token, "failed", state)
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
        if error_code != "preference_changed":
            state.next_run_at = timestamp
        state.last_error_code = error_code
        self._log_settlement(source, token, error_code, state)
        self._release(state)
        await self.session.flush()

    async def _locked_state(self, source: str) -> ExternalSourceSyncState | None:
        return await self.session.scalar(
            select(ExternalSourceSyncState)
            .where(ExternalSourceSyncState.source == source)
            .with_for_update()
            .execution_options(populate_existing=True)
        )

    async def _ensure_locked_state(self, source: str) -> ExternalSourceSyncState:
        await self.session.execute(
            insert(ExternalSourceSyncState)
            .values(source=source, reconciliation_incomplete=False)
            .on_conflict_do_nothing(index_elements=["source"])
        )
        state = await self._locked_state(source)
        assert state is not None
        return state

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
        state.ownership_kind = None
        state.admission_preference_version = None

    @staticmethod
    def _log_settlement(
        source: str, token: UUID, stage: str, state: ExternalSourceSyncState
    ) -> None:
        logger.info(
            "External-source source=%s attempt=%s stage=%s next_eligible=%s",
            source,
            token,
            stage,
            state.next_run_at,
        )


def _as_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


async def require_current_preference(
    session: AsyncSession,
    source: str,
    admitted_version: int,
) -> None:
    # Hold the preference fence until publication commits. Disable cannot race
    # between this check and the write, including in a reused ORM session.
    setting = await session.scalar(
        select(ExternalSourceSetting)
        .where(ExternalSourceSetting.source == source)
        .with_for_update()
        .execution_options(populate_existing=True)
    )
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
    index_fingerprints: Mapping[str, str] | None = None,
) -> tuple[ExternalSourceSyncAdmission, ...]:
    """Lease and publish every enabled, due local source exactly once."""

    timestamp = now or datetime.now(UTC)
    admitted: list[ExternalSourceSyncAdmission] = []
    async with session_factory() as session:
        await ExternalSourceSettingsService(session).list()
    for source in LOCAL_SYNC_SOURCES:
        async with session_factory() as session, session.begin():
            admission = await ExternalSourceSyncStateService(session).admit_due(
                source,
                now=timestamp,
                index_fingerprint=(
                    index_fingerprints.get(source) if index_fingerprints else None
                ),
            )
        if admission is None:
            continue
        try:
            await publisher.publish(
                source, admission.lease_token, admission.preference_version
            )
        except Exception:
            # Commit/publication is an outbox gap. Keep the admission current;
            # bounded republication also covers crashes before/after send. A
            # broker failure is not an upstream failure with six-hour backoff.
            logger.exception(
                "External-source source=%s attempt=%s stage=publish-failed retry_at=%s",
                source,
                admission.lease_token,
                timestamp + QUEUED_REDELIVERY_INTERVAL,
            )
            continue
        logger.info(
            "External-source source=%s attempt=%s stage=queued",
            source,
            admission.lease_token,
        )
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
