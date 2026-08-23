"""Process-owned, cache-first maintenance for remote LLM catalogs."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
import logging
from uuid import UUID

from sqlalchemy import or_, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.llm_registry.models import (
    LlmProvider,
    LlmProviderConnection,
)
from app.llm_registry.service import LlmRegistryService


logger = logging.getLogger(__name__)

CATALOG_REFRESH_INTERVAL = timedelta(hours=1)
CATALOG_FRESHNESS_GUARD = timedelta(minutes=5)


class LlmCatalogRefresher:
    """Own one wakeable, cancellable loop for remote catalog discovery."""

    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        *,
        refresh_interval: timedelta = CATALOG_REFRESH_INTERVAL,
        freshness_guard: timedelta = CATALOG_FRESHNESS_GUARD,
    ) -> None:
        if refresh_interval <= timedelta(0):
            raise ValueError("Catalog refresh interval must be positive.")
        if freshness_guard < timedelta(0):
            raise ValueError("Catalog freshness guard cannot be negative.")
        self._session_factory = session_factory
        self._refresh_interval = refresh_interval
        self._freshness_guard = freshness_guard
        self._wake = asyncio.Event()
        self._requested_provider_ids: set[UUID] = set()

    def request_refresh(self, provider_id: UUID) -> None:
        """Wake the loop after connection state changes.

        The next pass still enumerates every currently eligible connection but
        bypasses the restart freshness guard for this provider. Multiple
        requests coalesce into one pass.
        """

        self._requested_provider_ids.add(provider_id)
        self._wake.set()

    async def run(self) -> None:
        """Run an immediate best-effort pass, then repeat until cancelled."""

        while True:
            forced_provider_ids = frozenset(self._requested_provider_ids)
            self._requested_provider_ids.difference_update(forced_provider_ids)
            try:
                await refresh_remote_catalogs(
                    self._session_factory,
                    run_at=datetime.now(UTC),
                    freshness_guard=self._freshness_guard,
                    force_provider_ids=forced_provider_ids,
                )
            except Exception:
                logger.warning(
                    "Failed to enumerate remote LLM catalogs for refresh.",
                    exc_info=True,
                )

            try:
                await asyncio.wait_for(
                    self._wake.wait(),
                    timeout=self._refresh_interval.total_seconds(),
                )
            except TimeoutError:
                pass
            finally:
                self._wake.clear()


async def refresh_remote_catalogs(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    run_at: datetime,
    freshness_guard: timedelta = CATALOG_FRESHNESS_GUARD,
    force_provider_ids: frozenset[UUID] = frozenset(),
) -> None:
    """Refresh each eligible provider sequentially and independently."""

    utc_run_at = _as_utc(run_at)
    if freshness_guard < timedelta(0):
        raise ValueError("Catalog freshness guard cannot be negative.")

    provider_ids = await _eligible_provider_ids(session_factory)
    for provider_id in provider_ids:
        try:
            await _refresh_provider_if_stale(
                session_factory,
                provider_id=provider_id,
                run_at=utc_run_at,
                freshness_guard=freshness_guard,
                force=provider_id in force_provider_ids,
            )
        except Exception:
            logger.warning(
                "Failed to refresh remote LLM catalog for provider %s.",
                provider_id,
                exc_info=True,
            )


async def _eligible_provider_ids(
    session_factory: async_sessionmaker[AsyncSession],
) -> tuple[UUID, ...]:
    async with session_factory() as session:
        rows = await session.scalars(
            select(LlmProviderConnection.provider_id)
            .join(
                LlmProvider,
                LlmProvider.id == LlmProviderConnection.provider_id,
            )
            .where(
                LlmProvider.enabled.is_(True),
                LlmProviderConnection.enabled.is_(True),
                or_(
                    LlmProvider.discovery_capability == "remote",
                    LlmProvider.slug == "openai-compatible",
                ),
            )
            .order_by(LlmProviderConnection.provider_id)
        )
        return tuple(rows.all())


async def _refresh_provider_if_stale(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    provider_id: UUID,
    run_at: datetime,
    freshness_guard: timedelta,
    force: bool = False,
) -> bool:
    async with session_factory() as session:
        last_success = await session.scalar(
            select(LlmProvider.catalog_refreshed_at).where(
                LlmProvider.id == provider_id
            )
        )
        if (
            not force
            and last_success is not None
            and _database_utc(last_success) >= (run_at - freshness_guard)
        ):
            return False
        await LlmRegistryService(session).try_models(provider_id)
        return True


def _as_utc(value: datetime) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("Catalog refresh timestamps must be timezone-aware.")
    return value.astimezone(UTC)


def _database_utc(value: datetime) -> datetime:
    """Normalize UTC database timestamps, including SQLite's naive round-trip."""

    if value.tzinfo is None or value.utcoffset() is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)
