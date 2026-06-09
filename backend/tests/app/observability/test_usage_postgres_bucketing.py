from __future__ import annotations

from datetime import UTC, datetime
from zoneinfo import ZoneInfo

from sqlalchemy import select
from sqlalchemy.dialects import postgresql

from app.observability import usage_groups
from app.observability.models import LlmUsageEvent


def test_postgres_utc_day_bucket_expression_compiles_explicit_utc_conversion() -> None:
    near_midnight_utc = datetime(2026, 6, 2, 3, 30, tzinfo=UTC)
    assert near_midnight_utc.date().isoformat() == "2026-06-02"
    assert near_midnight_utc.astimezone(
        ZoneInfo("America/New_York")
    ).date().isoformat() == ("2026-06-01")

    bucket = usage_groups.utc_day_bucket_expression("postgresql")
    stmt = select(bucket.label("date")).where(
        LlmUsageEvent.created_at == near_midnight_utc
    )
    compiled = str(
        stmt.compile(
            dialect=postgresql.dialect(),
            compile_kwargs={"literal_binds": True},
        )
    )

    assert "timezone('UTC', llm_usage_events.created_at)" in compiled
    assert "CAST(" in compiled
    assert " AS DATE)" in compiled
