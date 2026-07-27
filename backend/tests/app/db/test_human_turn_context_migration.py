from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import uuid4

from alembic import command
import pytest
import sqlalchemy as sa
from sqlalchemy import inspect, select, text

from tests.app.db.migration_test_support import migration_database


def _tables() -> tuple[sa.TableClause, sa.TableClause, sa.TableClause]:
    return (
        sa.table(
            "projects",
            sa.column("id", sa.Uuid()),
            sa.column("name", sa.String()),
        ),
        sa.table(
            "chat_threads",
            sa.column("id", sa.Uuid()),
            sa.column("project_id", sa.Uuid()),
            sa.column("title", sa.String()),
        ),
        sa.table(
            "chat_messages",
            sa.column("id", sa.Uuid()),
            sa.column("thread_id", sa.Uuid()),
            sa.column("role", sa.String()),
            sa.column("content", sa.Text()),
            sa.column("metadata_json", sa.JSON()),
            sa.column("turn_id", sa.Uuid()),
            sa.column("is_generated_context", sa.Boolean()),
            sa.column("context_event", sa.String()),
            sa.column("context_human_message_id", sa.Uuid()),
            sa.column("created_at", sa.DateTime(timezone=True)),
            sa.column("updated_at", sa.DateTime(timezone=True)),
        ),
    )


def _selection() -> dict[str, object]:
    return {
        "document_id": str(uuid4()),
        "pages": [
            {
                "page_index": 0,
                "rects": [{"x0": 0.0, "y0": 0.0, "x1": 1.0, "y1": 1.0}],
            }
        ],
        "text": "selected",
    }


def _current_pdf(document_id: str, page_index: int) -> dict[str, object]:
    return {
        "name": "Paper.pdf",
        "document_id": document_id,
        "page": {"page_index": page_index, "markdown_window": None},
    }


def _project_event(document_id: str) -> dict[str, object]:
    return {
        "project_document_events": [
            {
                "snapshot": {
                    "id": document_id,
                    "title": "Paper.pdf",
                    "status": "indexed",
                    "checksum_sha256": "checksum",
                    "source_pdf_sha256": None,
                    "ocr_markdown_sha256": "markdown",
                    "ocr_blocks_sha256": None,
                },
                "model_status": "fully_indexed",
            }
        ]
    }


def _mentioned(document_id: str) -> dict[str, object]:
    return {
        "document_id": document_id,
        "document_title": "Paper.pdf",
        "mentioned_statements": [
            {
                "statement_index": 1,
                "name": "Theorem 1",
                "reference_names": [],
                "used_by_names": [],
                "markdown_start_line": 3,
                "markdown_end_line": 4,
                "proof_markdown_start_line": None,
                "proof_markdown_end_line": None,
            }
        ],
    }


def _insert_base(connection: sa.Connection) -> tuple[object, object]:
    projects, threads, _ = _tables()
    project_id = uuid4()
    thread_id = uuid4()
    connection.execute(projects.insert().values(id=project_id, name="Project"))
    connection.execute(
        threads.insert().values(id=thread_id, project_id=project_id, title="Chat")
    )
    return project_id, thread_id


def test_human_turn_context_migration_backfills_exact_bytes_and_sparse_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with migration_database(tmp_path, monkeypatch, "turn-context.sqlite3") as (
        _,
        config,
        engine,
    ):
        command.upgrade(config, "0046_statement_location")
        _, _, messages = _tables()
        human_ids = [uuid4(), uuid4(), uuid4()]
        turn_ids = [uuid4(), uuid4(), uuid4()]
        document_id = str(uuid4())
        selection = _selection()
        now = datetime.now(UTC)
        event_rows = [
            ("active_selections", "selection bytes", None),
            ("mentioned_statements", "mention bytes", _mentioned(document_id)),
            (
                "reading_position",
                "reading bytes",
                {"current_pdf": _current_pdf(document_id, 1)},
            ),
            ("project_document_changed", "changed bytes", _project_event(document_id)),
            ("project_document_added", "added bytes", _project_event(document_id)),
        ]
        with engine.begin() as connection:
            _, thread_id = _insert_base(connection)
            connection.execute(
                messages.insert(),
                [
                    {
                        "id": human_id,
                        "thread_id": thread_id,
                        "role": "human",
                        "content": f"human {index}",
                        "metadata_json": (
                            {"selections": [selection]} if index == 0 else None
                        ),
                        "turn_id": turn_ids[index],
                        "is_generated_context": False,
                        "context_event": None,
                        "context_human_message_id": None,
                        "created_at": now + timedelta(seconds=index * 10),
                        "updated_at": now + timedelta(seconds=index * 10),
                    }
                    for index, human_id in enumerate(human_ids)
                ],
            )
            # Deliberately insert reverse canonical order with identical times.
            connection.execute(
                messages.insert(),
                [
                    {
                        "id": uuid4(),
                        "thread_id": thread_id,
                        "role": "context",
                        "content": content,
                        "metadata_json": metadata,
                        "turn_id": turn_ids[0],
                        "is_generated_context": True,
                        "context_event": event,
                        "context_human_message_id": human_ids[0],
                        "created_at": now + timedelta(seconds=1),
                        "updated_at": now + timedelta(seconds=1),
                    }
                    for event, content, metadata in event_rows
                ],
            )

        command.upgrade(config, "head")
        migrated = sa.table(
            "chat_messages",
            sa.column("id", sa.Uuid()),
            sa.column("turn_context_json", sa.JSON()),
        )
        with engine.connect() as connection:
            snapshots = {
                row.id: row.turn_context_json
                for row in connection.execute(
                    select(migrated).where(migrated.c.id.in_(human_ids))
                )
            }
            revision = connection.scalar(
                text("SELECT version_num FROM alembic_version")
            )
            final_columns = {
                column["name"]
                for column in inspect(connection).get_columns("chat_messages")
            }
            remaining_roles = connection.scalars(
                text("SELECT role FROM chat_messages ORDER BY created_at")
            ).all()

    first = snapshots[human_ids[0]]
    expected_contents = [
        "added bytes",
        "changed bytes",
        "reading bytes",
        "mention bytes",
        "selection bytes",
    ]
    assert first["frozen_model_context"] == "\n\n".join(expected_contents)
    assert first["selections"] == [selection]
    assert first["emitted_reading_position"] == _current_pdf(document_id, 1)
    assert first["last_announced_reading_position"] == _current_pdf(document_id, 1)
    for human_id in human_ids[1:]:
        assert snapshots[human_id]["frozen_model_context"] == ""
        assert snapshots[human_id]["emitted_reading_position"] is None
        assert snapshots[human_id]["last_announced_reading_position"] == _current_pdf(
            document_id, 1
        )
    assert revision == "0050_remove_context_sidecars"
    assert remaining_roles == ["human", "human", "human"]
    assert {
        "is_generated_context",
        "context_event",
        "context_human_message_id",
    }.isdisjoint(final_columns)


def test_human_turn_context_migration_preflight_has_no_partial_mutation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with migration_database(tmp_path, monkeypatch, "turn-context-anomaly.sqlite3") as (
        _,
        config,
        engine,
    ):
        command.upgrade(config, "0048_chat_thread_creation")
        _, _, messages = _tables()
        human_id = uuid4()
        turn_id = uuid4()
        now = datetime.now(UTC)
        with engine.begin() as connection:
            _, thread_id = _insert_base(connection)
            connection.execute(
                messages.insert(),
                [
                    {
                        "id": human_id,
                        "thread_id": thread_id,
                        "role": "human",
                        "content": "human",
                        "metadata_json": None,
                        "turn_id": turn_id,
                        "is_generated_context": False,
                        "context_event": None,
                        "context_human_message_id": None,
                        "created_at": now,
                        "updated_at": now,
                    },
                    {
                        "id": uuid4(),
                        "thread_id": thread_id,
                        "role": "context",
                        "content": "unknown",
                        "metadata_json": {},
                        "turn_id": turn_id,
                        "is_generated_context": True,
                        "context_event": "unknown_event",
                        "context_human_message_id": human_id,
                        "created_at": now + timedelta(seconds=1),
                        "updated_at": now + timedelta(seconds=1),
                    },
                ],
            )
        with pytest.raises(RuntimeError, match="field=context_event"):
            command.upgrade(config, "head")
        with engine.connect() as connection:
            revision = connection.scalar(
                text("SELECT version_num FROM alembic_version")
            )
            columns = {
                column["name"]
                for column in inspect(connection).get_columns("chat_messages")
            }
    assert revision == "0048_chat_thread_creation"
    assert "turn_context_json" not in columns


def test_generated_context_contraction_rejects_invalid_snapshot_before_deletion(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with migration_database(tmp_path, monkeypatch, "context-contract-invalid.sqlite3") as (
        _,
        config,
        engine,
    ):
        command.upgrade(config, "0049_human_turn_context")
        _, _, messages = _tables()
        human_id = uuid4()
        sidecar_id = uuid4()
        turn_id = uuid4()
        now = datetime.now(UTC)
        with engine.begin() as connection:
            _, thread_id = _insert_base(connection)
            connection.execute(
                messages.insert(),
                [
                    {
                        "id": human_id,
                        "thread_id": thread_id,
                        "role": "human",
                        "content": "human",
                        "metadata_json": None,
                        "turn_id": turn_id,
                        "is_generated_context": False,
                        "context_event": None,
                        "context_human_message_id": None,
                        "created_at": now,
                        "updated_at": now,
                    },
                    {
                        "id": sidecar_id,
                        "thread_id": thread_id,
                        "role": "context",
                        "content": "frozen bytes",
                        "metadata_json": None,
                        "turn_id": turn_id,
                        "is_generated_context": True,
                        "context_event": "active_selections",
                        "context_human_message_id": human_id,
                        "created_at": now + timedelta(seconds=1),
                        "updated_at": now + timedelta(seconds=1),
                    },
                ],
            )

        with pytest.raises(RuntimeError, match="invalid human snapshots"):
            command.upgrade(config, "head")

        with engine.connect() as connection:
            revision = connection.scalar(text("SELECT version_num FROM alembic_version"))
            remaining_ids = set(connection.scalars(text("SELECT id FROM chat_messages")))
            columns = {
                column["name"]
                for column in inspect(connection).get_columns("chat_messages")
            }

    assert revision == "0049_human_turn_context"
    assert remaining_ids == {human_id.hex, sidecar_id.hex}
    assert {
        "is_generated_context",
        "context_event",
        "context_human_message_id",
    } <= columns
