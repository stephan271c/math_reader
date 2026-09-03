"""Bounded retention cleanup for durable arXiv read snapshots."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
import logging

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.arxiv.repository import ArxivReadSnapshotRepository
from app.core.daily_run import DailyRunGate


logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ArxivReadSnapshotPruneResult:
    cutoff: datetime
    deleted: int


async def prune_arxiv_read_snapshots(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    cutoff: datetime,
    batch_size: int,
) -> ArxivReadSnapshotPruneResult:
    utc_cutoff = _aware_utc(cutoff)
    async with session_factory() as session:
        async with session.begin():
            deleted = await ArxivReadSnapshotRepository(
                session
            ).delete_old_unreferenced(cutoff=utc_cutoff, limit=batch_size)
    return ArxivReadSnapshotPruneResult(cutoff=utc_cutoff, deleted=deleted)


async def run_daily_arxiv_read_snapshot_prune(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    gate: DailyRunGate,
    run_at: datetime,
    retention: timedelta,
    batch_size: int,
) -> ArxivReadSnapshotPruneResult | None:
    utc_run_at = _aware_utc(run_at)
    if retention <= timedelta(0):
        raise ValueError("arXiv snapshot retention must be positive.")

    async def prune() -> ArxivReadSnapshotPruneResult | None:
        try:
            result = await prune_arxiv_read_snapshots(
                session_factory,
                cutoff=utc_run_at - retention,
                batch_size=batch_size,
            )
        except Exception:
            logger.warning("Failed to prune arXiv read snapshots.")
            return None
        logger.info(
            "Pruned arXiv read snapshots before %s: deleted=%s.",
            result.cutoff.isoformat(),
            result.deleted,
        )
        return result

    return await gate.run(utc_run_at.date(), prune)


def _aware_utc(value: datetime) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("arXiv snapshot cleanup time must be timezone-aware.")
    return value.astimezone(UTC)


__all__ = [
    "ArxivReadSnapshotPruneResult",
    "prune_arxiv_read_snapshots",
    "run_daily_arxiv_read_snapshot_prune",
]
