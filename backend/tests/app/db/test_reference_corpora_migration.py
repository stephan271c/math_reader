from __future__ import annotations

from pathlib import Path

from alembic import command
import pytest
from sqlalchemy import inspect

from tests.app.db.migration_test_support import migration_database


def test_reference_corpora_migration_upgrades_and_downgrades_on_sqlite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with migration_database(tmp_path, monkeypatch, "reference-corpora.sqlite3") as (
        _,
        config,
        engine,
    ):
        # Revision 0068 adds a PostgreSQL constraint with ALTER TABLE, which
        # SQLite cannot emulate outside batch mode and is unrelated here.
        command.upgrade(config, "0067_stable_thread_anchor")
        command.stamp(config, "0068_statement_extraction_lease")
        command.upgrade(config, "0071_reference_corpora")

        inspector = inspect(engine)
        assert {
            "reference_corpus_sync_states",
            "reference_documents",
            "reference_sections",
            "reference_search_chunks",
        }.issubset(inspector.get_table_names())
        assert {
            index["name"] for index in inspector.get_indexes("reference_documents")
        } == {"ix_reference_documents_source_normalized_title"}
        assert {
            foreign_key["options"].get("ondelete")
            for foreign_key in inspector.get_foreign_keys("reference_sections")
        } == {"CASCADE"}

        command.downgrade(config, "0070_llm_task_selections")
        assert "reference_documents" not in inspect(engine).get_table_names()
