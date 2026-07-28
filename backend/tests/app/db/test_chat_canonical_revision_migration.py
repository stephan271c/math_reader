from __future__ import annotations

from pathlib import Path
from uuid import uuid4

from alembic import command
import pytest
from sqlalchemy import inspect, text

from tests.app.db.migration_test_support import migration_database


def test_chat_canonical_revision_defaults_existing_and_new_threads_to_zero(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with migration_database(
        tmp_path,
        monkeypatch,
        "chat-canonical-revision.sqlite3",
    ) as (_, config, engine):
        command.upgrade(config, "0051_statement_body_repair")
        project_id = uuid4().hex
        existing_thread_id = uuid4().hex
        with engine.begin() as connection:
            connection.execute(
                text("INSERT INTO projects (id, name) VALUES (:id, 'Project')"),
                {"id": project_id},
            )
            connection.execute(
                text(
                    "INSERT INTO chat_threads (id, project_id, title) "
                    "VALUES (:id, :project_id, 'Existing')"
                ),
                {"id": existing_thread_id, "project_id": project_id},
            )

        command.upgrade(config, "0052_chat_canonical_revision")

        columns = {
            column["name"]: column
            for column in inspect(engine).get_columns("chat_threads")
        }
        assert columns["canonical_revision"]["nullable"] is False
        with engine.begin() as connection:
            existing_revision = connection.scalar(
                text("SELECT canonical_revision FROM chat_threads WHERE id = :id"),
                {"id": existing_thread_id},
            )
            new_thread_id = uuid4().hex
            connection.execute(
                text(
                    "INSERT INTO chat_threads (id, project_id, title) "
                    "VALUES (:id, :project_id, 'New')"
                ),
                {"id": new_thread_id, "project_id": project_id},
            )
            new_revision = connection.scalar(
                text("SELECT canonical_revision FROM chat_threads WHERE id = :id"),
                {"id": new_thread_id},
            )

        assert existing_revision == 0
        assert new_revision == 0
