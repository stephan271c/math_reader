from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from uuid import uuid4

from alembic import command
import pytest
import sqlalchemy as sa
from sqlalchemy import inspect, select, text
from tests.app.db.migration_test_support import migration_database


LEGACY_REVISION = "0053_rag_indexing_authority"
REPAIR_REVISION = "0054_repair_observability_cost"


def _column_names(engine: sa.Engine) -> set[str]:
    return {
        str(column["name"])
        for column in inspect(engine).get_columns("llm_usage_events")
    }


def _usage_table(engine: sa.Engine) -> sa.Table:
    return sa.Table("llm_usage_events", sa.MetaData(), autoload_with=engine)


def _insert_legacy_usage(
    engine: sa.Engine,
    *,
    cost: Decimal | None,
    currency: str = "USD",
) -> str:
    event_id = uuid4().hex
    usage = _usage_table(engine)
    with engine.begin() as connection:
        connection.execute(
            usage.insert().values(
                id=event_id,
                operation="migration_test",
                success=True,
                cost_usd=cost,
                currency=currency,
            )
        )
    return event_id


def _rewrite_legacy_shape_to_canonical(engine: sa.Engine) -> None:
    with engine.begin() as connection:
        connection.execute(text("ALTER TABLE llm_usage_events RENAME cost_usd TO cost"))
        connection.execute(text("ALTER TABLE llm_usage_events DROP COLUMN currency"))


def test_observability_cost_legacy_upgrade_preserves_exact_and_null_costs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with migration_database(
        tmp_path, monkeypatch, "observability-cost-legacy.sqlite3"
    ) as (_, config, engine):
        command.upgrade(config, LEGACY_REVISION)
        exact_id = _insert_legacy_usage(engine, cost=Decimal("12.12345678"))
        null_id = _insert_legacy_usage(engine, cost=None)

        command.upgrade(config, REPAIR_REVISION)

        assert {"cost_usd", "currency"}.isdisjoint(_column_names(engine))
        assert "cost" in _column_names(engine)
        usage = _usage_table(engine)
        with engine.connect() as connection:
            costs = {
                row.id: row.cost
                for row in connection.execute(
                    select(usage.c.id, usage.c.cost).where(
                        usage.c.id.in_([exact_id, null_id])
                    )
                )
            }
            revision = connection.scalar(
                text("SELECT version_num FROM alembic_version")
            )

        assert costs[exact_id] == Decimal("12.12345678")
        assert costs[null_id] is None
        assert revision == REPAIR_REVISION


def test_observability_cost_canonical_shape_upgrade_is_noop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with migration_database(
        tmp_path, monkeypatch, "observability-cost-canonical.sqlite3"
    ) as (_, config, engine):
        command.upgrade(config, LEGACY_REVISION)
        event_id = _insert_legacy_usage(engine, cost=Decimal("0.00000001"))
        _rewrite_legacy_shape_to_canonical(engine)

        command.upgrade(config, REPAIR_REVISION)

        usage = _usage_table(engine)
        with engine.connect() as connection:
            cost = connection.scalar(select(usage.c.cost).where(usage.c.id == event_id))
        assert _column_names(engine).intersection({"cost", "cost_usd", "currency"}) == {
            "cost"
        }
        assert cost == Decimal("0.00000001")


def test_observability_cost_both_columns_fail_without_changing_data(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with migration_database(
        tmp_path, monkeypatch, "observability-cost-both.sqlite3"
    ) as (_, config, engine):
        command.upgrade(config, LEGACY_REVISION)
        event_id = _insert_legacy_usage(engine, cost=Decimal("0.12500000"))
        with engine.begin() as connection:
            connection.execute(
                text("ALTER TABLE llm_usage_events ADD COLUMN cost NUMERIC(18, 8)")
            )
            connection.execute(
                text("UPDATE llm_usage_events SET cost = 999 WHERE id = :event_id"),
                {"event_id": event_id},
            )

        with pytest.raises(RuntimeError, match="both cost and cost_usd"):
            command.upgrade(config, REPAIR_REVISION)

        usage = _usage_table(engine)
        with engine.connect() as connection:
            row = connection.execute(
                select(usage.c.cost, usage.c.cost_usd, usage.c.currency).where(
                    usage.c.id == event_id
                )
            ).one()
        assert row == (Decimal("999.00000000"), Decimal("0.12500000"), "USD")


def test_observability_cost_neither_column_fails_loudly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with migration_database(
        tmp_path, monkeypatch, "observability-cost-neither.sqlite3"
    ) as (_, config, engine):
        command.upgrade(config, LEGACY_REVISION)
        with engine.begin() as connection:
            connection.execute(
                text("ALTER TABLE llm_usage_events DROP COLUMN cost_usd")
            )

        with pytest.raises(RuntimeError, match="neither cost nor cost_usd"):
            command.upgrade(config, REPAIR_REVISION)

        assert "currency" in _column_names(engine)


def test_observability_cost_non_usd_fails_before_mutation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with migration_database(
        tmp_path, monkeypatch, "observability-cost-non-usd.sqlite3"
    ) as (_, config, engine):
        command.upgrade(config, LEGACY_REVISION)
        event_id = _insert_legacy_usage(
            engine,
            cost=Decimal("10.00000001"),
            currency="EUR",
        )

        with pytest.raises(RuntimeError, match="non-USD value"):
            command.upgrade(config, REPAIR_REVISION)

        usage = _usage_table(engine)
        with engine.connect() as connection:
            row = connection.execute(
                select(usage.c.cost_usd, usage.c.currency).where(usage.c.id == event_id)
            ).one()
        assert row == (Decimal("10.00000001"), "EUR")
        assert {"cost_usd", "currency"}.issubset(_column_names(engine))


@pytest.mark.parametrize(
    "inconsistent_shape", ["legacy_without_currency", "canonical_with_currency"]
)
def test_observability_cost_inconsistent_currency_shapes_fail(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    inconsistent_shape: str,
) -> None:
    with migration_database(
        tmp_path,
        monkeypatch,
        f"observability-cost-{inconsistent_shape}.sqlite3",
    ) as (_, config, engine):
        command.upgrade(config, LEGACY_REVISION)
        with engine.begin() as connection:
            if inconsistent_shape == "legacy_without_currency":
                connection.execute(
                    text("ALTER TABLE llm_usage_events DROP COLUMN currency")
                )
            else:
                connection.execute(
                    text("ALTER TABLE llm_usage_events RENAME cost_usd TO cost")
                )

        expected = (
            "without the required legacy currency"
            if inconsistent_shape == "legacy_without_currency"
            else "currency exists alongside canonical cost"
        )
        with pytest.raises(RuntimeError, match=expected):
            command.upgrade(config, REPAIR_REVISION)


def test_observability_cost_downgrade_and_reupgrade_preserve_costs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with migration_database(
        tmp_path, monkeypatch, "observability-cost-round-trip.sqlite3"
    ) as (_, config, engine):
        command.upgrade(config, REPAIR_REVISION)
        usage = _usage_table(engine)
        event_id = uuid4().hex
        with engine.begin() as connection:
            connection.execute(
                usage.insert().values(
                    id=event_id,
                    operation="round_trip",
                    success=True,
                    cost=Decimal("42.12345678"),
                )
            )

        command.downgrade(config, LEGACY_REVISION)
        legacy_usage = _usage_table(engine)
        with engine.connect() as connection:
            legacy_row = connection.execute(
                select(legacy_usage.c.cost_usd, legacy_usage.c.currency).where(
                    legacy_usage.c.id == event_id
                )
            ).one()
        assert legacy_row == (Decimal("42.12345678"), "USD")
        currency = {
            str(column["name"]): column
            for column in inspect(engine).get_columns("llm_usage_events")
        }["currency"]
        assert currency["nullable"] is False

        command.upgrade(config, REPAIR_REVISION)
        canonical_usage = _usage_table(engine)
        with engine.connect() as connection:
            cost = connection.scalar(
                select(canonical_usage.c.cost).where(canonical_usage.c.id == event_id)
            )
        assert cost == Decimal("42.12345678")
        assert _column_names(engine).intersection({"cost", "cost_usd", "currency"}) == {
            "cost"
        }
