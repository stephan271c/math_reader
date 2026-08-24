"""Bounded cleanup for abandoned document-processing checkpoints."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
import logging

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.daily_run import DailyRunGate
from app.ingestion.extraction_checkpoint import delete_expired_processing_checkpoints


logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ProcessingCheckpointPruneResult:
    cutoff: datetime
    extraction_checkpoints_deleted: int
    tex_source_checkpoints_deleted: int


async def prune_expired_processing_checkpoints(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    cutoff: datetime,
) -> ProcessingCheckpointPruneResult:
    utc_cutoff = _as_utc(cutoff)
    async with session_factory() as session:
        async with session.begin():
            (
                extraction_deleted,
                tex_deleted,
            ) = await delete_expired_processing_checkpoints(
                session,
                cutoff=utc_cutoff,
            )
    return ProcessingCheckpointPruneResult(
        cutoff=utc_cutoff,
        extraction_checkpoints_deleted=extraction_deleted,
        tex_source_checkpoints_deleted=tex_deleted,
    )


async def best_effort_prune_expired_processing_checkpoints(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    cutoff: datetime,
) -> ProcessingCheckpointPruneResult | None:
    try:
        result = await prune_expired_processing_checkpoints(
            session_factory,
            cutoff=cutoff,
        )
    except Exception:
        logger.warning("Failed to prune processing checkpoints.")
        return None
    logger.info(
        "Pruned processing checkpoints before %s: extraction=%s tex_source=%s.",
        result.cutoff.isoformat(),
        result.extraction_checkpoints_deleted,
        result.tex_source_checkpoints_deleted,
    )
    return result


async def run_daily_processing_checkpoint_prune(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    gate: DailyRunGate,
    run_at: datetime,
) -> ProcessingCheckpointPruneResult | None:
    utc_run_at = _as_utc(run_at)
    return await gate.run(
        utc_run_at.date(),
        lambda: best_effort_prune_expired_processing_checkpoints(
            session_factory,
            cutoff=utc_run_at,
        ),
    )


def _as_utc(value: datetime) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("Processing checkpoint cleanup time must be timezone-aware.")
    return value.astimezone(UTC)
