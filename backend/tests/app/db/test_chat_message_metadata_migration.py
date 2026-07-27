from __future__ import annotations

from pathlib import Path
from uuid import uuid4

from alembic import command
import pytest
import sqlalchemy as sa
from sqlalchemy import select, text

from app.chat.enums import ChatMessageRole
from app.chat.public_metadata import project_public_chat_message_metadata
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
            sa.column("is_generated_context", sa.Boolean()),
        ),
    )


def _selection() -> dict[str, object]:
    return {
        "document_id": str(uuid4()),
        "document_title": "Paper.pdf",
        "pages": [
            {
                "page_index": 4,
                "rects": [{"x0": 1.0, "y0": 2.0, "x1": 3.0, "y1": 4.0}],
                "private_page_data": True,
            }
        ],
        "text": "Selected theorem",
        "private_selection_data": {"retained": True},
    }


def _insert_project_thread(
    connection: sa.Connection,
    projects: sa.TableClause,
    threads: sa.TableClause,
) -> tuple[object, object]:
    project_id = uuid4()
    thread_id = uuid4()
    connection.execute(projects.insert().values(id=project_id, name="Project"))
    connection.execute(
        threads.insert().values(
            id=thread_id,
            project_id=project_id,
            title="Historical chat",
        )
    )
    return project_id, thread_id


def test_chat_message_metadata_migration_lifts_supported_visible_rows(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with migration_database(
        tmp_path,
        monkeypatch,
        "chat-message-metadata.sqlite3",
    ) as (_, config, engine):
        command.upgrade(config, "0046_statement_location")
        projects, threads, messages = _tables()
        singular_human_id = uuid4()
        plural_human_id = uuid4()
        assistant_id = uuid4()
        current_id = uuid4()
        unrelated_id = uuid4()
        singular_selection = _selection()
        plural_selection = _selection()
        assistant_metadata = {
            "ui_parts": [{"type": "step-start"}],
            "citation_context": {"current_pdf_document_id": str(uuid4())},
            "private_assistant_data": {"retained": True},
        }
        current_metadata = {
            "message_schema_version": 1,
            "ui_parts": [{"type": "step-start"}],
        }
        unrelated_metadata = {"private": "unchanged"}
        with engine.begin() as connection:
            _, thread_id = _insert_project_thread(connection, projects, threads)
            connection.execute(
                messages.insert(),
                [
                    {
                        "id": singular_human_id,
                        "thread_id": thread_id,
                        "role": "human",
                        "content": "singular",
                        "metadata_json": {
                            "selection": singular_selection,
                            "private_human_data": {"retained": True},
                        },
                        "is_generated_context": False,
                    },
                    {
                        "id": plural_human_id,
                        "thread_id": thread_id,
                        "role": "human",
                        "content": "plural",
                        "metadata_json": {"selections": [plural_selection]},
                        "is_generated_context": False,
                    },
                    {
                        "id": assistant_id,
                        "thread_id": thread_id,
                        "role": "ai",
                        "content": "assistant",
                        "metadata_json": assistant_metadata,
                        "is_generated_context": False,
                    },
                    {
                        "id": current_id,
                        "thread_id": thread_id,
                        "role": "ai",
                        "content": "current",
                        "metadata_json": current_metadata,
                        "is_generated_context": False,
                    },
                    {
                        "id": unrelated_id,
                        "thread_id": thread_id,
                        "role": "human",
                        "content": "unrelated",
                        "metadata_json": unrelated_metadata,
                        "is_generated_context": False,
                    },
                ],
            )

        command.upgrade(config, "head")

        with engine.connect() as connection:
            rows = {
                row.id: (row.role, row.metadata_json)
                for row in connection.execute(
                    select(
                        messages.c.id,
                        messages.c.role,
                        messages.c.metadata_json,
                    ).where(
                        messages.c.id.in_(
                            [
                                singular_human_id,
                                plural_human_id,
                                assistant_id,
                                current_id,
                                unrelated_id,
                            ]
                        )
                    )
                )
            }
            revision = connection.scalar(
                text("SELECT version_num FROM alembic_version")
            )

    assert rows[singular_human_id][1] == {
        "selections": [singular_selection],
        "message_schema_version": 1,
        "private_human_data": {"retained": True},
    }
    assert rows[plural_human_id][1] == {
        "selections": [plural_selection],
        "message_schema_version": 1,
    }
    assert rows[assistant_id][1] == {
        **assistant_metadata,
        "message_schema_version": 1,
    }
    assert rows[current_id][1] == current_metadata
    assert rows[unrelated_id][1] == unrelated_metadata
    assert revision == "0050_remove_context_sidecars"

    for message_id in (singular_human_id, plural_human_id, assistant_id, current_id):
        role, metadata = rows[message_id]
        projected = project_public_chat_message_metadata(
            role=ChatMessageRole(role),
            metadata=metadata,
        )
        assert projected is not None
        projected.model_dump(mode="json", by_alias=True)


def test_chat_message_metadata_migration_rejects_non_liftable_rows_before_writing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with migration_database(
        tmp_path,
        monkeypatch,
        "chat-message-metadata-rollback.sqlite3",
    ) as (_, config, engine):
        command.upgrade(config, "0046_statement_location")
        projects, threads, messages = _tables()
        valid_id = uuid4()
        invalid_id = uuid4()
        valid_metadata = {"citation_context": {"current_pdf_document_id": str(uuid4())}}
        invalid_metadata = {"ui_parts": []}
        with engine.begin() as connection:
            _, thread_id = _insert_project_thread(connection, projects, threads)
            connection.execute(
                messages.insert(),
                [
                    {
                        "id": valid_id,
                        "thread_id": thread_id,
                        "role": "ai",
                        "content": "valid",
                        "metadata_json": valid_metadata,
                        "is_generated_context": False,
                    },
                    {
                        "id": invalid_id,
                        "thread_id": thread_id,
                        "role": "ai",
                        "content": "invalid",
                        "metadata_json": invalid_metadata,
                        "is_generated_context": False,
                    },
                ],
            )

        with pytest.raises(RuntimeError) as exc_info:
            command.upgrade(config, "head")

        assert str(invalid_id) in str(exc_info.value)
        assert "UI parts are empty" in str(exc_info.value)
        with engine.connect() as connection:
            stored = {
                row.id: row.metadata_json
                for row in connection.execute(
                    select(messages.c.id, messages.c.metadata_json).where(
                        messages.c.id.in_([valid_id, invalid_id])
                    )
                )
            }
            revision = connection.scalar(
                text("SELECT version_num FROM alembic_version")
            )

    assert stored == {valid_id: valid_metadata, invalid_id: invalid_metadata}
    assert revision == "0046_statement_location"
