from __future__ import annotations

from contextlib import contextmanager
from datetime import UTC, datetime
import logging
from uuid import uuid4

from sqlalchemy import func, select
import pytest

from app.core.config import Settings
import app.observability.maintenance as observability_maintenance
from app.observability.maintenance import (
    ObservabilityPruneResult,
    best_effort_prune_observability_logs_once_per_day,
    build_parser,
    prune_observability_logs,
    reset_startup_prune_guard_for_tests,
)
from app.observability.models import LlmUsageEvent, ObservabilityEvent


async def test_prune_observability_logs_deletes_rows_before_cutoff(
    session_factory,
) -> None:
    now = datetime(2026, 2, 1, 12, 0, tzinfo=UTC)
    cutoff = datetime(2026, 1, 2, 12, 0, tzinfo=UTC)

    async with session_factory() as session:
        session.add_all(
            [
                _event("old_event", datetime(2026, 1, 1, 12, 0, tzinfo=UTC)),
                _event("cutoff_event", cutoff),
                _event("new_event", datetime(2026, 1, 3, 12, 0, tzinfo=UTC)),
                _usage("old_usage", datetime(2026, 1, 1, 12, 0, tzinfo=UTC)),
                _usage("cutoff_usage", cutoff),
                _usage("new_usage", datetime(2026, 1, 3, 12, 0, tzinfo=UTC)),
            ]
        )
        await session.commit()

    result = await prune_observability_logs(
        session_factory,
        Settings(_env_file=None, observability_log_retention_days=30),
        now=now,
    )

    assert result.enabled is True
    assert result.cutoff == cutoff
    assert result.observability_events_deleted == 1
    assert result.llm_usage_events_deleted == 1

    async with session_factory() as session:
        events = list(
            await session.scalars(
                select(ObservabilityEvent.event_type).order_by(
                    ObservabilityEvent.event_type
                )
            )
        )
        usage = list(
            await session.scalars(
                select(LlmUsageEvent.operation).order_by(LlmUsageEvent.operation)
            )
        )

    assert events == ["cutoff_event", "new_event"]
    assert usage == ["cutoff_usage", "new_usage"]


async def test_prune_observability_logs_disabled_leaves_rows(
    session_factory,
) -> None:
    async with session_factory() as session:
        session.add_all(
            [
                _event("old_event", datetime(2026, 1, 1, 12, 0, tzinfo=UTC)),
                _usage("old_usage", datetime(2026, 1, 1, 12, 0, tzinfo=UTC)),
            ]
        )
        await session.commit()

    result = await prune_observability_logs(
        session_factory,
        Settings(_env_file=None, observability_log_retention_days=None),
        now=datetime(2026, 2, 1, 12, 0, tzinfo=UTC),
    )

    assert result.enabled is False
    assert result.cutoff is None
    assert result.observability_events_deleted == 0
    assert result.llm_usage_events_deleted == 0
    assert await _count_events(session_factory) == (1, 1)


async def test_prune_observability_logs_runs_when_db_logging_disabled(
    session_factory,
) -> None:
    async with session_factory() as session:
        session.add_all(
            [
                _event("old_event", datetime(2026, 1, 1, 12, 0, tzinfo=UTC)),
                _usage("old_usage", datetime(2026, 1, 1, 12, 0, tzinfo=UTC)),
            ]
        )
        await session.commit()

    result = await prune_observability_logs(
        session_factory,
        Settings(
            _env_file=None,
            db_logging_enabled=False,
            observability_log_retention_days=30,
        ),
        now=datetime(2026, 2, 1, 12, 0, tzinfo=UTC),
    )

    assert result.observability_events_deleted == 1
    assert result.llm_usage_events_deleted == 1
    assert await _count_events(session_factory) == (0, 0)


async def test_prune_observability_logs_rejects_naive_now_without_pruning(
    session_factory,
) -> None:
    async with session_factory() as session:
        session.add_all(
            [
                _event("old_event", datetime(2026, 1, 1, 12, 0, tzinfo=UTC)),
                _usage("old_usage", datetime(2026, 1, 1, 12, 0, tzinfo=UTC)),
            ]
        )
        await session.commit()

    with pytest.raises(ValueError, match="timezone-aware"):
        await prune_observability_logs(
            session_factory,
            Settings(_env_file=None, observability_log_retention_days=30),
            now=datetime(2026, 2, 1, 12, 0, 0),
        )

    assert await _count_events(session_factory) == (1, 1)


async def test_best_effort_prune_logs_and_swallows_failure(caplog) -> None:
    class BrokenSessionFactory:
        def __call__(self):
            raise RuntimeError("database unavailable")

    reset_startup_prune_guard_for_tests()

    with capture_app_logger(caplog, logging.WARNING, "app.observability.maintenance"):
        result = await best_effort_prune_observability_logs_once_per_day(
            BrokenSessionFactory(),
            Settings(_env_file=None, observability_log_retention_days=30),
            now=datetime(2026, 2, 1, 12, 0, tzinfo=UTC),
        )

    assert result is None
    assert [
        record.message
        for record in caplog.records
        if record.name == "app.observability.maintenance"
    ] == ["Failed to prune observability logs."]
    reset_startup_prune_guard_for_tests()


async def test_best_effort_prune_rejects_naive_now_without_pruning_or_logging(
    session_factory,
    caplog,
) -> None:
    reset_startup_prune_guard_for_tests()
    async with session_factory() as session:
        session.add_all(
            [
                _event("old_event", datetime(2026, 1, 1, 12, 0, tzinfo=UTC)),
                _usage("old_usage", datetime(2026, 1, 1, 12, 0, tzinfo=UTC)),
            ]
        )
        await session.commit()

    try:
        with capture_app_logger(
            caplog,
            logging.WARNING,
            "app.observability.maintenance",
        ):
            with pytest.raises(ValueError, match="timezone-aware"):
                await best_effort_prune_observability_logs_once_per_day(
                    session_factory,
                    Settings(_env_file=None, observability_log_retention_days=30),
                    now=datetime(2026, 2, 1, 12, 0, 0),
                )

        assert [
            record.message
            for record in caplog.records
            if record.name == "app.observability.maintenance"
        ] == []
        assert await _count_events(session_factory) == (1, 1)
    finally:
        reset_startup_prune_guard_for_tests()


async def test_best_effort_prune_runs_once_per_day_per_process(
    session_factory,
) -> None:
    reset_startup_prune_guard_for_tests()
    now = datetime(2026, 2, 1, 12, 0, tzinfo=UTC)

    async with session_factory() as session:
        session.add(_event("old_event_1", datetime(2026, 1, 1, 12, 0, tzinfo=UTC)))
        await session.commit()

    first = await best_effort_prune_observability_logs_once_per_day(
        session_factory,
        Settings(_env_file=None, observability_log_retention_days=30),
        now=now,
    )

    async with session_factory() as session:
        session.add(_event("old_event_2", datetime(2026, 1, 1, 12, 0, tzinfo=UTC)))
        await session.commit()

    second = await best_effort_prune_observability_logs_once_per_day(
        session_factory,
        Settings(_env_file=None, observability_log_retention_days=30),
        now=now,
    )

    assert first is not None
    assert first.observability_events_deleted == 1
    assert second is None

    async with session_factory() as session:
        events = list(await session.scalars(select(ObservabilityEvent.event_type)))

    assert events == ["old_event_2"]
    reset_startup_prune_guard_for_tests()


async def test_failed_best_effort_prune_does_not_advance_daily_guard(
    session_factory,
    monkeypatch,
) -> None:
    reset_startup_prune_guard_for_tests()
    now = datetime(2026, 2, 1, 12, 0, tzinfo=UTC)
    calls = 0

    async def fail_once(session_factory, settings, *, now=None):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("database unavailable")
        return ObservabilityPruneResult(
            enabled=True,
            cutoff=datetime(2026, 1, 2, 12, 0, tzinfo=UTC),
            observability_events_deleted=0,
            llm_usage_events_deleted=0,
        )

    monkeypatch.setattr(
        observability_maintenance,
        "prune_observability_logs",
        fail_once,
    )

    first = await observability_maintenance.best_effort_prune_observability_logs_once_per_day(
        session_factory,
        Settings(_env_file=None, observability_log_retention_days=30),
        now=now,
    )
    second = await observability_maintenance.best_effort_prune_observability_logs_once_per_day(
        session_factory,
        Settings(_env_file=None, observability_log_retention_days=30),
        now=now,
    )
    third = await observability_maintenance.best_effort_prune_observability_logs_once_per_day(
        session_factory,
        Settings(_env_file=None, observability_log_retention_days=30),
        now=now,
    )

    assert first is None
    assert second == ObservabilityPruneResult(
        enabled=True,
        cutoff=datetime(2026, 1, 2, 12, 0, tzinfo=UTC),
        observability_events_deleted=0,
        llm_usage_events_deleted=0,
    )
    assert third is None
    assert calls == 2
    reset_startup_prune_guard_for_tests()


def test_retention_cli_rejects_naive_now_timestamp() -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args(["--now", "2026-02-01T12:00:00"])


def test_retention_cli_accepts_timezone_aware_now_timestamp() -> None:
    args = build_parser().parse_args(["--now", "2026-02-01T12:00:00+00:00"])

    assert args.now == datetime(2026, 2, 1, 12, 0, tzinfo=UTC)


def _event(event_type: str, created_at: datetime) -> ObservabilityEvent:
    return ObservabilityEvent(
        id=uuid4(),
        created_at=created_at,
        level="info",
        event_type=event_type,
        message=event_type,
    )


def _usage(operation: str, created_at: datetime) -> LlmUsageEvent:
    return LlmUsageEvent(
        id=uuid4(),
        created_at=created_at,
        operation=operation,
        success=True,
    )


async def _count_events(session_factory) -> tuple[int, int]:
    async with session_factory() as session:
        event_count = await session.scalar(select(func.count(ObservabilityEvent.id)))
        usage_count = await session.scalar(select(func.count(LlmUsageEvent.id)))
    return event_count or 0, usage_count or 0


@contextmanager
def capture_app_logger(caplog, level: int, logger_name: str):
    app_logger = logging.getLogger("app")
    app_logger.addHandler(caplog.handler)
    caplog.set_level(level, logger=logger_name)
    try:
        yield
    finally:
        app_logger.removeHandler(caplog.handler)
