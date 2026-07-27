from __future__ import annotations

from pathlib import Path

from alembic import command
import pytest
from sqlalchemy import inspect

from tests.app.db.migration_test_support import migration_database


def test_chat_thread_creation_receipt_migration_follows_0047(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with migration_database(
        tmp_path,
        monkeypatch,
        "chat-thread-creation.sqlite3",
    ) as (_, config, engine):
        command.upgrade(config, "0048_chat_thread_creation")
        inspector = inspect(engine)

        assert "chat_thread_creation_requests" in inspector.get_table_names()
        uniques = inspector.get_unique_constraints("chat_thread_creation_requests")
        assert any(
            unique["name"] == "uq_chat_thread_creation_requests_project_key"
            and set(unique["column_names"]) == {"project_id", "idempotency_key_digest"}
            for unique in uniques
        )
        foreign_keys = inspector.get_foreign_keys("chat_thread_creation_requests")
        assert {
            (foreign_key["referred_table"], foreign_key["options"].get("ondelete"))
            for foreign_key in foreign_keys
        } == {("projects", "CASCADE"), ("chat_threads", "SET NULL")}
