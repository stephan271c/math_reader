"""Retention pruning for persisted observability diagnostics.

Pruning deletes observability rows by created_at only. It never mutates domain
tables, even when rows reference documents, threads, or chat turns.
"""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
import json
import logging
from typing import Sequence

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings, get_settings
from app.core.daily_run import DailyRunGate
from app.db.session import get_session_factory
from app.observability.repository import ObservabilityRepository


logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ObservabilityPruneResult:
    """Deletion counts and cutoff from one observability retention pass."""

    enabled: bool
    cutoff: datetime | None
    observability_events_deleted: int
    llm_usage_events_deleted: int


async def prune_observability_logs(
    session_factory: async_sessionmaker[AsyncSession],
    settings: Settings,
    *,
    run_at: datetime,
) -> ObservabilityPruneResult:
    """Delete observability rows older than the configured UTC retention cutoff."""

    retention_days = settings.observability_log_retention_days
    if retention_days is None:
        return ObservabilityPruneResult(
            enabled=False,
            cutoff=None,
            observability_events_deleted=0,
            llm_usage_events_deleted=0,
        )

    cutoff = _as_utc(run_at) - timedelta(days=retention_days)
    async with session_factory() as session:
        async with session.begin():
            repository = ObservabilityRepository(session)
            observability_events_deleted = (
                await repository.delete_observability_events_before(cutoff)
            )
            llm_usage_events_deleted = await repository.delete_llm_usage_events_before(
                cutoff
            )

    return ObservabilityPruneResult(
        enabled=True,
        cutoff=cutoff,
        observability_events_deleted=observability_events_deleted,
        llm_usage_events_deleted=llm_usage_events_deleted,
    )


async def best_effort_prune_observability_logs_once_per_day(
    session_factory: async_sessionmaker[AsyncSession],
    settings: Settings,
    *,
    gate: DailyRunGate,
    run_at: datetime,
) -> ObservabilityPruneResult | None:
    """Run startup pruning at most once per process-local UTC date."""

    utc_run_at = _as_utc(run_at)

    async def prune() -> ObservabilityPruneResult | None:
        try:
            return await prune_observability_logs(
                session_factory,
                settings,
                run_at=utc_run_at,
            )
        except Exception:
            logger.warning("Failed to prune observability logs.", exc_info=True)
            return None

    result = await gate.run(utc_run_at.date(), prune)
    if result is None:
        return None
    if result.enabled:
        logger.info(
            "Pruned observability logs before %s: observability_events=%s, "
            "llm_usage_events=%s.",
            result.cutoff.isoformat() if result.cutoff else None,
            result.observability_events_deleted,
            result.llm_usage_events_deleted,
        )
    else:
        logger.info("Observability log retention is disabled.")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Prune old observability_events and llm_usage_events rows."
    )
    parser.add_argument(
        "--now",
        type=_parse_cli_now,
        help=(
            "Optional timezone-aware ISO-8601 timestamp to use as the retention "
            "clock, for example 2026-02-01T12:00:00+00:00."
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    run_at = args.now if args.now is not None else datetime.now(UTC)

    result = asyncio.run(
        prune_observability_logs(
            get_session_factory(),
            get_settings(),
            run_at=run_at,
        )
    )
    payload = asdict(result)
    if result.cutoff is not None:
        payload["cutoff"] = result.cutoff.isoformat()
    print(json.dumps(payload, sort_keys=True))


def _as_utc(value: datetime) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("Observability retention timestamps must be timezone-aware.")
    return value.astimezone(UTC)


def _parse_cli_now(value: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "--now must be an ISO-8601 timestamp."
        ) from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise argparse.ArgumentTypeError(
            "--now must include a timezone offset, for example +00:00."
        )
    return parsed


if __name__ == "__main__":
    main()
