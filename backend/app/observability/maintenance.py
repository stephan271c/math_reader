"""Direct retention pruning for optional persisted diagnostic events."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
import logging

from sqlalchemy import delete
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings
from app.db.results import dml_rowcount
from app.observability.models import ObservabilityEvent


logger = logging.getLogger(__name__)


async def prune_expired_diagnostic_events(
    session_factory: async_sessionmaker[AsyncSession],
    settings: Settings,
    *,
    run_at: datetime,
) -> int:
    """Delete expired diagnostic rows and leave normalized LLM usage untouched."""

    utc_run_at = _as_utc(run_at)
    retention_days = settings.diagnostic_event_retention_days
    if not settings.diagnostic_event_persistence_enabled or retention_days is None:
        return 0

    cutoff = utc_run_at - timedelta(days=retention_days)
    async with session_factory() as session:
        async with session.begin():
            result = await session.execute(
                delete(ObservabilityEvent).where(ObservabilityEvent.created_at < cutoff)
            )
            deleted = dml_rowcount(result)
    logger.info(
        "Pruned %s diagnostic events created before %s.",
        deleted,
        cutoff.isoformat(),
    )
    return deleted


def _as_utc(value: datetime) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("Diagnostic retention timestamps must be timezone-aware.")
    return value.astimezone(UTC)
