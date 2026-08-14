from __future__ import annotations

from pathlib import Path

from alembic import command
import pytest
from sqlalchemy import inspect

from tests.app.db.migration_test_support import migration_database


def test_external_source_corpora_migration_upgrades_and_downgrades_on_sqlite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with migration_database(
        tmp_path, monkeypatch, "external-source-corpora.sqlite3"
    ) as (
        _,
        config,
        engine,
    ):
        # Revision 0068 adds a PostgreSQL constraint with ALTER TABLE, which
        # SQLite cannot emulate outside batch mode and is unrelated here.
        command.upgrade(config, "0067_stable_thread_anchor")
        command.stamp(config, "0068_statement_extraction_lease")
        command.upgrade(config, "0071_external_sources")

        inspector = inspect(engine)
        assert {
            "external_source_sync_states",
            "external_source_documents",
            "external_source_sections",
            "external_source_search_chunks",
        }.issubset(inspector.get_table_names())
        assert {
            index["name"]
            for index in inspector.get_indexes("external_source_documents")
        } == {"ix_external_source_documents_source_normalized_title"}
        assert {
            foreign_key["options"].get("ondelete")
            for foreign_key in inspector.get_foreign_keys("external_source_sections")
        } == {"CASCADE"}

        command.downgrade(config, "0070_llm_task_selections")
        assert "external_source_documents" not in inspect(engine).get_table_names()
