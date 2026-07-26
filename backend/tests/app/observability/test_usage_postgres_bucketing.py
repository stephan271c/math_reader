from __future__ import annotations

import asyncio
from datetime import UTC, datetime
import os
from zoneinfo import ZoneInfo

import pytest
from sqlalchemy import Date, cast, select, text
from sqlalchemy.dialects import postgresql
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

from app.observability import usage_groups
from app.observability.models import LlmUsageEvent

_DEFAULT_POSTGRES_TEST_DATABASE_URL = (
    "postgresql+asyncpg://postgres:postgres@localhost:5433/math_reader"
)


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
async def test_postgres_utc_day_bucket_runtime_ignores_session_timezone() -> None:
    engine = await _postgres_engine_or_skip()
    near_midnight_utc = datetime(2026, 6, 2, 3, 30, tzinfo=UTC)
    try:
        async with engine.begin() as connection:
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
    finally:
        await engine.dispose()

    assert row.utc_day.isoformat() == "2026-06-02"
    assert row.session_day.isoformat() == "2026-06-01"


async def _postgres_engine_or_skip() -> AsyncEngine:
    database_url = os.environ.get(
        "POSTGRES_TEST_DATABASE_URL",
        _DEFAULT_POSTGRES_TEST_DATABASE_URL,
    )
    engine = create_async_engine(database_url, connect_args={"timeout": 1})
    try:
        async with asyncio.timeout(2):
            async with engine.connect() as connection:
                await connection.execute(text("SELECT 1"))
    except Exception as exc:  # noqa: BLE001
        await engine.dispose()
        pytest.skip(f"Postgres test database is unavailable: {exc}")
    return engine
