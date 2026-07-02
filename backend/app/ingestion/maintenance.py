"""Cleanup helpers for expired extraction config handoff rows."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, date, datetime
import logging

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.ingestion.extraction_config_repository import (
    ExtractionPipelineConfigRepository,
)


logger = logging.getLogger(__name__)

_last_startup_prune_date: date | None = None


@dataclass(frozen=True, slots=True)
class ExtractionConfigPruneResult:
    """Summary of one expired handoff-row pruning pass."""

    cutoff: datetime
    extraction_pipeline_configs_deleted: int


async def prune_expired_extraction_pipeline_configs(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    now: datetime | None = None,
) -> ExtractionConfigPruneResult:
    """Delete handoff rows whose expiry is older than the UTC cutoff."""

    cutoff = _as_utc(now or datetime.now(UTC))
    async with session_factory() as session:
        async with session.begin():
            deleted = await ExtractionPipelineConfigRepository(session).prune_expired(
                now=cutoff
            )
    return ExtractionConfigPruneResult(
        cutoff=cutoff,
        extraction_pipeline_configs_deleted=deleted,
    )


async def best_effort_prune_expired_extraction_configs(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    now: datetime | None = None,
) -> ExtractionConfigPruneResult | None:
    """Prune expired handoff rows without failing the caller's workflow."""

    try:
        result = await prune_expired_extraction_pipeline_configs(
            session_factory,
            now=now,
        )
    except Exception:
        logger.warning("Failed to prune extraction pipeline configs.", exc_info=True)
        return None

    logger.info(
        "Pruned extraction pipeline configs before %s: extraction_pipeline_configs=%s.",
        result.cutoff.isoformat(),
        result.extraction_pipeline_configs_deleted,
    )
    return result


async def best_effort_prune_extraction_pipeline_configs_once_per_day(
    session_factory: async_sessionmaker[AsyncSession],
    *,
    now: datetime | None = None,
) -> ExtractionConfigPruneResult | None:
    global _last_startup_prune_date

    run_date = _as_utc(now or datetime.now(UTC)).date()
    if _last_startup_prune_date == run_date:
        return None

    result = await best_effort_prune_expired_extraction_configs(
        session_factory,
        now=now,
    )
    if result is None:
        return None

    _last_startup_prune_date = run_date
    return result


def reset_startup_prune_guard_for_tests() -> None:
    global _last_startup_prune_date
    _last_startup_prune_date = None


def _as_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)
