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


def _selection() -> tuple[dict[str, object], dict[str, object]]:
    document_id = str(uuid4())
    stored = {
        "document_id": document_id,
        "pages": [
            {
                "page_index": 0,
                "rects": [
                    {
                        "x0": 0.0,
                        "y0": 0.0,
                        "x1": 1.0,
                        "y1": 1.0,
                        "legacy_rect_fact": "ignored",
                    }
                ],
                "legacy_page_fact": "ignored",
            }
        ],
        "text": "selected",
        "statements": [
            {
                "statement_index": 2,
                "name": "Lemma 2",
                "markdown_location": {
                    "start_line": 7,
                    "legacy_location_fact": "ignored",
                },
                "legacy_statement_fact": "ignored",
            }
        ],
        "legacy_selection_fact": "ignored",
    }
    projected = {
        "document_id": document_id,
        "pages": [
            {
                "page_index": 0,
                "rects": [{"x0": 0.0, "y0": 0.0, "x1": 1.0, "y1": 1.0}],
            }
        ],
        "text": "selected",
        "statements": [
            {
                "statement_index": 2,
                "name": "Lemma 2",
                "markdown_location": {
                    "start_line": 7,
                    "end_line": None,
                    "start_offset": None,
                    "end_offset": None,
                },
            }
        ],
    }
    return stored, projected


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


def _empty_snapshot(*, frozen_model_context: str = "") -> dict[str, object]:
    return {
        "version": 1,
        "frozen_model_context": frozen_model_context,
        "selections": [],
        "project_documents_added": [],
        "project_documents_changed": [],
        "mentioned_statements": None,
        "emitted_reading_position": None,
        "last_announced_reading_position": None,
    }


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
        stored_selection, projected_selection = _selection()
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
                            {"selections": [stored_selection]} if index == 0 else None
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

        command.upgrade(config, "0050_remove_context_sidecars")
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
    expected_reading_position = _current_pdf(document_id, 1)
    project_events = _project_event(document_id)["project_document_events"]
    assert first == {
        "version": 1,
        "frozen_model_context": "\n\n".join(expected_contents),
        "selections": [projected_selection],
        "project_documents_added": project_events,
        "project_documents_changed": project_events,
        "mentioned_statements": _mentioned(document_id),
        "emitted_reading_position": expected_reading_position,
        "last_announced_reading_position": expected_reading_position,
    }
    for human_id in human_ids[1:]:
        assert snapshots[human_id] == {
            **_empty_snapshot(),
            "last_announced_reading_position": expected_reading_position,
        }
    assert revision == "0050_remove_context_sidecars"
    assert remaining_roles == ["human", "human", "human"]
    assert {
        "is_generated_context",
        "context_event",
        "context_human_message_id",
    }.isdisjoint(final_columns)


def test_human_turn_context_migration_accepts_legacy_singular_selection_sidecar(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with migration_database(
        tmp_path, monkeypatch, "legacy-selection-sidecar.sqlite3"
    ) as (
        _,
        config,
        engine,
    ):
        command.upgrade(config, "0046_statement_location")
        _, _, messages = _tables()
        human_id = uuid4()
        turn_id = uuid4()
        stored_selection, projected_selection = _selection()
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
                        "metadata_json": {"selection": stored_selection},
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
                        "content": "legacy selection bytes",
                        "metadata_json": {"selection": stored_selection},
                        "turn_id": turn_id,
                        "is_generated_context": True,
                        "context_event": "active_selection",
                        "context_human_message_id": human_id,
                        "created_at": now + timedelta(seconds=1),
                        "updated_at": now + timedelta(seconds=1),
                    },
                ],
            )

        command.upgrade(config, "0050_remove_context_sidecars")
        migrated = sa.table(
            "chat_messages",
            sa.column("id", sa.Uuid()),
            sa.column("role", sa.String()),
            sa.column("turn_context_json", sa.JSON()),
        )
        with engine.connect() as connection:
            row = connection.execute(
                select(migrated).where(migrated.c.id == human_id)
            ).one()
            revision = connection.scalar(
                text("SELECT version_num FROM alembic_version")
            )
            remaining_roles = connection.scalars(select(migrated.c.role)).all()

    assert row.turn_context_json == {
        **_empty_snapshot(frozen_model_context="legacy selection bytes"),
        "selections": [projected_selection],
    }
    assert revision == "0050_remove_context_sidecars"
    assert remaining_roles == ["human"]


def test_human_turn_context_migration_resumes_existing_column_and_partial_rows(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with migration_database(tmp_path, monkeypatch, "turn-context-resume.sqlite3") as (
        _,
        config,
        engine,
    ):
        command.upgrade(config, "0048_chat_thread_creation")
        _, _, messages = _tables()
        human_ids = [uuid4(), uuid4()]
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
                        "content": f"human {index}",
                        "metadata_json": None,
                        "turn_id": uuid4(),
                        "is_generated_context": False,
                        "context_event": None,
                        "context_human_message_id": None,
                        "created_at": now + timedelta(seconds=index),
                        "updated_at": now + timedelta(seconds=index),
                    }
                    for index, human_id in enumerate(human_ids)
                ],
            )
            connection.exec_driver_sql(
                "ALTER TABLE chat_messages ADD COLUMN turn_context_json JSON"
            )
            migrated = sa.table(
                "chat_messages",
                sa.column("id", sa.Uuid()),
                sa.column("turn_context_json", sa.JSON()),
            )
            connection.execute(
                migrated.update()
                .where(migrated.c.id == human_ids[0])
                .values(turn_context_json=_empty_snapshot())
            )
            # A retry must trust the exact valid row without rewriting it.
            connection.exec_driver_sql(
                "CREATE TRIGGER reject_snapshot_rewrite "
                "BEFORE UPDATE OF turn_context_json ON chat_messages "
                f"WHEN OLD.id = '{human_ids[0].hex}' "
                "BEGIN SELECT RAISE(ABORT, 'rewrote valid snapshot'); END"
            )

        command.upgrade(config, "0049_human_turn_context")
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

    assert revision == "0049_human_turn_context"
    assert snapshots == {human_id: _empty_snapshot() for human_id in human_ids}


@pytest.mark.parametrize(
    "existing_snapshot",
    [
        {"version": 1},
        _empty_snapshot(frozen_model_context="conflicting bytes"),
    ],
    ids=["malformed", "conflicting"],
)
def test_human_turn_context_migration_rejects_untrusted_existing_snapshot(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    existing_snapshot: dict[str, object],
) -> None:
    with migration_database(
        tmp_path, monkeypatch, f"turn-context-{existing_snapshot['version']}.sqlite3"
    ) as (_, config, engine):
        command.upgrade(config, "0048_chat_thread_creation")
        _, _, messages = _tables()
        human_id = uuid4()
        now = datetime.now(UTC)
        with engine.begin() as connection:
            _, thread_id = _insert_base(connection)
            connection.execute(
                messages.insert().values(
                    id=human_id,
                    thread_id=thread_id,
                    role="human",
                    content="human",
                    metadata_json=None,
                    turn_id=uuid4(),
                    is_generated_context=False,
                    context_event=None,
                    context_human_message_id=None,
                    created_at=now,
                    updated_at=now,
                )
            )
            connection.exec_driver_sql(
                "ALTER TABLE chat_messages ADD COLUMN turn_context_json JSON"
            )
            migrated = sa.table(
                "chat_messages",
                sa.column("id", sa.Uuid()),
                sa.column("turn_context_json", sa.JSON()),
            )
            connection.execute(
                migrated.update()
                .where(migrated.c.id == human_id)
                .values(turn_context_json=existing_snapshot)
            )

        with pytest.raises(
            RuntimeError,
            match=rf"human={human_id} field=turn_context_json",
        ):
            command.upgrade(config, "0049_human_turn_context")
        with engine.connect() as connection:
            stored = connection.scalar(
                select(migrated.c.turn_context_json).where(migrated.c.id == human_id)
            )
            revision = connection.scalar(
                text("SELECT version_num FROM alembic_version")
            )

    assert revision == "0048_chat_thread_creation"
    assert stored == existing_snapshot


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
            command.upgrade(config, "0049_human_turn_context")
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
    with migration_database(
        tmp_path, monkeypatch, "context-contract-invalid.sqlite3"
    ) as (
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
            command.upgrade(config, "0050_remove_context_sidecars")

        with engine.connect() as connection:
            revision = connection.scalar(
                text("SELECT version_num FROM alembic_version")
            )
            remaining_ids = set(
                connection.scalars(text("SELECT id FROM chat_messages"))
            )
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
