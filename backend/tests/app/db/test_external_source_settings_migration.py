from __future__ import annotations

from pathlib import Path

from alembic import command
import pytest
from sqlalchemy import inspect, text

from tests.app.db.migration_test_support import migration_database


def test_external_source_settings_migration_seeds_defaults_and_downgrades(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with migration_database(
        tmp_path, monkeypatch, "external-source-settings.sqlite3"
    ) as (_, config, engine):
        command.upgrade(config, "0067_stable_thread_anchor")
        command.stamp(config, "0068_statement_extraction_lease")
        command.upgrade(config, "0073_external_source_settings")

        columns = {
            column["name"]: column
            for column in inspect(engine).get_columns("external_source_settings")
        }
        assert set(columns) == {
            "source",
            "enabled",
            "preference_version",
            "created_at",
            "updated_at",
        }
        assert columns["source"]["nullable"] is False
        with engine.begin() as connection:
            rows = connection.execute(
                text(
                    "SELECT source, enabled, preference_version "
                    "FROM external_source_settings ORDER BY CASE source "
                    "WHEN 'nlab' THEN 1 WHEN 'stacks' THEN 2 "
                    "WHEN 'arxiv' THEN 3 ELSE 4 END"
                )
            ).all()
        assert rows == [
            ("nlab", 1, 1),
            ("stacks", 1, 1),
            ("arxiv", 1, 1),
            ("wikipedia", 0, 1),
        ]

        command.downgrade(config, "0072_external_source_public_id")
        assert "external_source_settings" not in inspect(engine).get_table_names()
