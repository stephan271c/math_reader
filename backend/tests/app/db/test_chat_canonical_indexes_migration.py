from __future__ import annotations

from pathlib import Path
from uuid import uuid4

from alembic import command
import pytest
from sqlalchemy import inspect, text

from tests.app.db.migration_test_support import migration_database


def test_chat_canonical_index_migration_backfills_stable_message_order(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with migration_database(
        tmp_path,
        monkeypatch,
        "chat-canonical-indexes.sqlite3",
    ) as (_, config, engine):
        command.upgrade(config, "0064_remove_runtime_fingerprints")
        project_id = uuid4().hex
        thread_id = uuid4().hex
        first_id = "00000000000000000000000000000001"
        second_id = "00000000000000000000000000000002"
        with engine.begin() as connection:
            connection.execute(
                text("INSERT INTO projects (id, name) VALUES (:id, 'Project')"),
                {"id": project_id},
            )
            connection.execute(
                text(
                    "INSERT INTO chat_threads "
                    "(id, project_id, title, canonical_revision) "
                    "VALUES (:id, :project_id, 'Existing', 7)"
                ),
                {"id": thread_id, "project_id": project_id},
            )
            for message_id, role in ((second_id, "ai"), (first_id, "human")):
                connection.execute(
                    text(
                        "INSERT INTO chat_messages "
                        "(id, thread_id, role, content) "
                        "VALUES (:id, :thread_id, :role, :content)"
                    ),
                    {
                        "id": message_id,
                        "thread_id": thread_id,
                        "role": role,
                        "content": role,
                    },
                )

        command.upgrade(config, "0065_chat_canonical_indexes")

        message_columns = {
            column["name"]: column
            for column in inspect(engine).get_columns("chat_messages")
        }
        assert message_columns["canonical_index"]["nullable"] is False
        with engine.begin() as connection:
            rows = connection.execute(
                text(
                    "SELECT id, canonical_index FROM chat_messages "
                    "ORDER BY canonical_index"
                )
            ).all()
            new_message_id = uuid4().hex
            connection.execute(
                text(
                    "INSERT INTO chat_messages (id, thread_id, role, content) "
                    "VALUES (:id, :thread_id, 'human', 'new')"
                ),
                {"id": new_message_id, "thread_id": thread_id},
            )
            new_index = connection.scalar(
                text(
                    "SELECT canonical_index FROM chat_messages WHERE id = :id"
                ),
                {"id": new_message_id},
            )

        assert rows == [(first_id, 0), (second_id, 1)]
        assert new_index == 0
