from __future__ import annotations

from datetime import UTC, datetime
from uuid import uuid4

from sqlalchemy import select
import pytest

from app.core.config import Settings
from app.observability.maintenance import prune_expired_diagnostic_events
from app.observability.models import LlmUsageEvent, ObservabilityEvent


async def test_prune_deletes_only_diagnostics_strictly_before_cutoff(
    session_factory,
) -> None:
    run_at = datetime(2026, 2, 1, 12, 0, tzinfo=UTC)
    cutoff = datetime(2026, 1, 2, 12, 0, tzinfo=UTC)
    async with session_factory() as session:
        session.add_all(
            [
                _event("old", datetime(2026, 1, 1, 12, 0, tzinfo=UTC)),
                _event("boundary", cutoff),
                _event("new", datetime(2026, 1, 3, 12, 0, tzinfo=UTC)),
                _usage("old", datetime(2026, 1, 1, 12, 0, tzinfo=UTC)),
                _usage("boundary", cutoff),
                _usage("new", datetime(2026, 1, 3, 12, 0, tzinfo=UTC)),
            ]
        )
        await session.commit()

    deleted = await prune_expired_diagnostic_events(
        session_factory,
        Settings(
            _env_file=None,
            diagnostic_event_persistence_enabled=True,
            diagnostic_event_retention_days=30,
        ),
        run_at=run_at,
    )

    assert deleted == 1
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
    assert events == ["boundary", "new"]
    assert usage == ["boundary", "new", "old"]


@pytest.mark.parametrize(
    "settings",
    [
        Settings(
            _env_file=None,
            diagnostic_event_persistence_enabled=False,
            diagnostic_event_retention_days=30,
        ),
        Settings(
            _env_file=None,
            diagnostic_event_persistence_enabled=True,
            diagnostic_event_retention_days=None,
        ),
    ],
)
async def test_prune_returns_without_a_session_when_disabled(settings) -> None:
    assert (
        await prune_expired_diagnostic_events(
            _RejectSessionFactory(),
            settings,
            run_at=datetime(2026, 2, 1, 12, 0, tzinfo=UTC),
        )
        == 0
    )


async def test_prune_requires_timezone_aware_clock_even_when_disabled() -> None:
    with pytest.raises(ValueError, match="timezone-aware"):
        await prune_expired_diagnostic_events(
            _RejectSessionFactory(),
            Settings(_env_file=None, diagnostic_event_persistence_enabled=False),
            run_at=datetime(2026, 2, 1, 12, 0),
        )


class _RejectSessionFactory:
    def __call__(self):
        raise AssertionError("disabled retention must not open a database session")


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
