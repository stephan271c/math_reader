from __future__ import annotations

from datetime import UTC, datetime
from zoneinfo import ZoneInfo

import pytest
from sqlalchemy import Date, cast, select, text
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


@pytest.mark.postgres
async def test_postgres_utc_day_bucket_runtime_ignores_session_timezone(
    postgres_database,
) -> None:
    near_midnight_utc = datetime(2026, 6, 2, 3, 30, tzinfo=UTC)
    async with postgres_database.engine.begin() as connection:
        await connection.execute(text("SET TIME ZONE 'America/New_York'"))
        await connection.execute(
            text(
                "CREATE TEMPORARY TABLE llm_usage_events "
                "(created_at TIMESTAMPTZ NOT NULL) ON COMMIT DROP"
            )
        )
        await connection.execute(
            text("INSERT INTO llm_usage_events (created_at) VALUES (:created_at)"),
            {"created_at": near_midnight_utc},
        )
        bucket = usage_groups.utc_day_bucket_expression("postgresql")
        local_session_day = cast(LlmUsageEvent.created_at, Date)
        row = (
            await connection.execute(
                select(
                    bucket.label("utc_day"),
                    local_session_day.label("session_day"),
                ).select_from(LlmUsageEvent)
            )
        ).one()

    assert row.utc_day.isoformat() == "2026-06-02"
    assert row.session_day.isoformat() == "2026-06-01"
