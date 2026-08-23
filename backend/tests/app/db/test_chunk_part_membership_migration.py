from __future__ import annotations

from pathlib import Path

from alembic import command
import pytest
from sqlalchemy import inspect

from tests.app.db.migration_test_support import migration_database


def test_chunk_part_membership_migration_is_nullable_and_reversible(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with migration_database(tmp_path, monkeypatch, "chunk-part-membership.sqlite3") as (
        _,
        config,
        engine,
    ):
        command.upgrade(config, "0001_project_pdf_chat_scaffold")
        command.stamp(config, "0079_external_chat_artifacts")

        command.upgrade(config, "0080_chunk_part_membership")

        columns = {
            column["name"]: column
            for column in inspect(engine).get_columns("document_chunks")
        }
        assert columns["statement_part_memberships_json"]["nullable"] is True

        command.downgrade(config, "0079_external_chat_artifacts")

        assert "statement_part_memberships_json" not in {
            column["name"] for column in inspect(engine).get_columns("document_chunks")
        }
