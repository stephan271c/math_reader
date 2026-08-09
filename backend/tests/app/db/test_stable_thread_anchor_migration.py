from __future__ import annotations

from datetime import UTC, datetime
from uuid import uuid4

from alembic import command
from alembic.config import Config
import pytest
import sqlalchemy as sa
from sqlalchemy import create_engine

from app.core.config import get_settings
from tests.app.db.migration_test_support import migration_database
from tests.postgres_support import isolated_postgres_migration_url


def test_stable_thread_anchor_backfill_uses_earliest_canonical_first_selection(
    tmp_path,
    monkeypatch,
) -> None:
    with migration_database(tmp_path, monkeypatch, "stable-anchor.sqlite3") as (
        _,
        config,
        engine,
    ):
        command.upgrade(config, "0066_structured_annotations")
        metadata = sa.MetaData()
        metadata.reflect(engine)
        projects = metadata.tables["projects"]
        documents = metadata.tables["documents"]
        threads = metadata.tables["chat_threads"]
        messages = metadata.tables["chat_messages"]
        anchors = metadata.tables["document_chat_anchors"]
        now = datetime.now(UTC)
        project_id = uuid4().hex
        document_id = uuid4().hex
        selected_thread_id = uuid4().hex
        empty_thread_id = uuid4().hex
        earlier_message_id = uuid4().hex
        later_message_id = uuid4().hex
        earlier_anchor_id = uuid4().hex
        with engine.begin() as connection:
            connection.execute(
                projects.insert(),
                {
                    "id": project_id,
                    "name": "Stable anchor migration",
                    "created_at": now,
                    "updated_at": now,
                },
            )
            connection.execute(
                documents.insert(),
                {
                    "id": document_id,
                    "title": "Paper",
                    "original_filename": "paper.pdf",
                    "file_size": 1,
                    "checksum_sha256": "a" * 64,
                    "pipeline_generation_id": uuid4().hex,
                    "status": "uploaded",
                    "created_at": now,
                    "updated_at": now,
                },
            )
            connection.execute(
                threads.insert(),
                [
                    {
                        "id": selected_thread_id,
                        "project_id": project_id,
                        "title": "Selected",
                        "canonical_revision": 1,
                        "created_at": now,
                        "updated_at": now,
                    },
                    {
                        "id": empty_thread_id,
                        "project_id": project_id,
                        "title": "Empty",
                        "canonical_revision": 0,
                        "created_at": now,
                        "updated_at": now,
                    },
                ],
            )
            connection.execute(
                messages.insert(),
                [
                    {
                        "id": later_message_id,
                        "thread_id": selected_thread_id,
                        "role": "human",
                        "content": "Later",
                        "canonical_index": 9,
                        "created_at": now,
                        "updated_at": now,
                    },
                    {
                        "id": earlier_message_id,
                        "thread_id": selected_thread_id,
                        "role": "human",
                        "content": "Earlier",
                        "canonical_index": 2,
                        "created_at": now,
                        "updated_at": now,
                    },
                ],
            )
            connection.execute(
                anchors.insert(),
                [
                    {
                        "id": uuid4().hex,
                        "document_id": document_id,
                        "thread_id": selected_thread_id,
                        "message_id": later_message_id,
                        "selection_index": 0,
                        "source": "submitted_selection",
                        "selected_text": "later selection",
                        "pages_json": [
                            {
                                "page_index": 8,
                                "rects": [{"x0": 8, "y0": 8, "x1": 9, "y1": 9}],
                            }
                        ],
                        "created_at": now,
                        "updated_at": now,
                    },
                    {
                        "id": earlier_anchor_id,
                        "document_id": document_id,
                        "thread_id": selected_thread_id,
                        "message_id": earlier_message_id,
                        "selection_index": 0,
                        "source": "submitted_selection",
                        "selected_text": "e" * 100,
                        "pages_json": [
                            {
                                "page_index": 3,
                                "rects": [
                                    {"x0": 1, "y0": 2, "x1": 3, "y1": 4},
                                    {"x0": 5, "y0": 6, "x1": 7, "y1": 8},
                                ],
                            },
                            {
                                "page_index": 4,
                                "rects": [{"x0": 9, "y0": 9, "x1": 10, "y1": 10}],
                            },
                        ],
                        "created_at": now,
                        "updated_at": now,
                    },
                ],
            )

        command.upgrade(config, "0067_stable_thread_anchor")

        refreshed = sa.MetaData()
        refreshed.reflect(engine)
        migrated_anchors = refreshed.tables["document_chat_anchors"]
        migrated_threads = refreshed.tables["chat_threads"]
        with engine.connect() as connection:
            stable_rows = (
                connection.execute(
                    sa.select(migrated_anchors).where(
                        migrated_anchors.c.source == "thread_anchor"
                    )
                )
                .mappings()
                .all()
            )
            initialized_by_thread = dict(
                connection.execute(
                    sa.select(
                        migrated_threads.c.id,
                        migrated_threads.c.stable_anchor_initialized,
                    )
                ).all()
            )

        assert len(stable_rows) == 1
        stable = stable_rows[0]
        assert stable["thread_id"] == selected_thread_id
        assert stable["document_id"] == document_id
        assert stable["message_id"] is None
        assert stable["selection_index"] is None
        assert stable["selected_text"] == "e" * 80
        assert stable["pages_json"] == [
            {
                "page_index": 3,
                "rects": [{"x0": 1, "y0": 2, "x1": 3, "y1": 4}],
            }
        ]
        assert initialized_by_thread[selected_thread_id] is True
        assert initialized_by_thread[empty_thread_id] is False


@pytest.mark.postgres
def test_stable_thread_anchor_backfill_uses_populated_postgres_jsonb(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with isolated_postgres_migration_url() as migration_url:
        with monkeypatch.context() as migration_env:
            migration_env.setenv(
                "SYNC_DATABASE_URL",
                migration_url.render_as_string(hide_password=False),
            )
            migration_env.setenv(
                "DATABASE_URL",
                migration_url.set(drivername="postgresql+asyncpg").render_as_string(
                    hide_password=False
                ),
            )
            get_settings.cache_clear()
            config = Config("alembic.ini")
            engine = create_engine(migration_url)
            try:
                command.upgrade(config, "0066_structured_annotations")
                metadata = sa.MetaData()
                metadata.reflect(engine)
                projects = metadata.tables["projects"]
                documents = metadata.tables["documents"]
                threads = metadata.tables["chat_threads"]
                messages = metadata.tables["chat_messages"]
                anchors = metadata.tables["document_chat_anchors"]
                now = datetime.now(UTC)
                project_id = uuid4()
                document_id = uuid4()
                selected_thread_id = uuid4()
                empty_thread_id = uuid4()
                earlier_message_id = uuid4()
                later_message_id = uuid4()
                earlier_anchor_id = uuid4()
                second_earlier_anchor_id = uuid4()
                later_anchor_id = uuid4()
                earlier_pages = [
                    {
                        "page_index": 3,
                        "rects": [
                            {"x0": 1, "y0": 2, "x1": 3, "y1": 4},
                            {"x0": 5, "y0": 6, "x1": 7, "y1": 8},
                        ],
                    },
                    {
                        "page_index": 4,
                        "rects": [{"x0": 9, "y0": 9, "x1": 10, "y1": 10}],
                    },
                ]
                with engine.begin() as connection:
                    connection.execute(
                        projects.insert(),
                        {
                            "id": project_id,
                            "name": "PostgreSQL stable anchor migration",
                            "created_at": now,
                            "updated_at": now,
                        },
                    )
                    connection.execute(
                        documents.insert(),
                        {
                            "id": document_id,
                            "title": "Paper",
                            "original_filename": "paper.pdf",
                            "file_size": 1,
                            "checksum_sha256": "a" * 64,
                            "pipeline_generation_id": uuid4(),
                            "status": "uploaded",
                            "created_at": now,
                            "updated_at": now,
                        },
                    )
                    connection.execute(
                        threads.insert(),
                        [
                            {
                                "id": selected_thread_id,
                                "project_id": project_id,
                                "title": "Selected",
                                "canonical_revision": 1,
                                "created_at": now,
                                "updated_at": now,
                            },
                            {
                                "id": empty_thread_id,
                                "project_id": project_id,
                                "title": "Empty",
                                "canonical_revision": 0,
                                "created_at": now,
                                "updated_at": now,
                            },
                        ],
                    )
                    connection.execute(
                        messages.insert(),
                        [
                            {
                                "id": later_message_id,
                                "thread_id": selected_thread_id,
                                "role": "human",
                                "content": "Later",
                                "canonical_index": 9,
                                "created_at": now,
                                "updated_at": now,
                            },
                            {
                                "id": earlier_message_id,
                                "thread_id": selected_thread_id,
                                "role": "human",
                                "content": "Earlier",
                                "canonical_index": 2,
                                "created_at": now,
                                "updated_at": now,
                            },
                        ],
                    )
                    connection.execute(
                        anchors.insert(),
                        [
                            {
                                "id": later_anchor_id,
                                "document_id": document_id,
                                "thread_id": selected_thread_id,
                                "message_id": later_message_id,
                                "selection_index": 0,
                                "source": "submitted_selection",
                                "selected_text": "later selection",
                                "pages_json": [
                                    {
                                        "page_index": 8,
                                        "rects": [{"x0": 8, "y0": 8, "x1": 9, "y1": 9}],
                                    }
                                ],
                                "source_offsets_json": None,
                                "sentence_indices_json": None,
                                "created_at": now,
                                "updated_at": now,
                            },
                            {
                                "id": second_earlier_anchor_id,
                                "document_id": document_id,
                                "thread_id": selected_thread_id,
                                "message_id": earlier_message_id,
                                "selection_index": 1,
                                "source": "submitted_selection",
                                "selected_text": "second earlier selection",
                                "pages_json": [
                                    {
                                        "page_index": 1,
                                        "rects": [
                                            {"x0": 20, "y0": 20, "x1": 21, "y1": 21}
                                        ],
                                    }
                                ],
                                "source_offsets_json": None,
                                "sentence_indices_json": None,
                                "created_at": now,
                                "updated_at": now,
                            },
                            {
                                "id": earlier_anchor_id,
                                "document_id": document_id,
                                "thread_id": selected_thread_id,
                                "message_id": earlier_message_id,
                                "selection_index": 0,
                                "source": "submitted_selection",
                                "selected_text": "e" * 100,
                                "pages_json": earlier_pages,
                                "source_offsets_json": {"start": 12, "end": 34},
                                "sentence_indices_json": [2, 3],
                                "created_at": now,
                                "updated_at": now,
                            },
                        ],
                    )

                command.upgrade(config, "0067_stable_thread_anchor")

                refreshed = sa.MetaData()
                refreshed.reflect(engine)
                migrated_anchors = refreshed.tables["document_chat_anchors"]
                migrated_threads = refreshed.tables["chat_threads"]
                with engine.connect() as connection:
                    stable_rows = (
                        connection.execute(
                            sa.select(migrated_anchors).where(
                                migrated_anchors.c.source == "thread_anchor"
                            )
                        )
                        .mappings()
                        .all()
                    )
                    submitted_rows = (
                        connection.execute(
                            sa.select(migrated_anchors)
                            .where(migrated_anchors.c.source == "submitted_selection")
                            .order_by(
                                migrated_anchors.c.message_id,
                                migrated_anchors.c.selection_index,
                            )
                        )
                        .mappings()
                        .all()
                    )
                    initialized_by_thread = dict(
                        connection.execute(
                            sa.select(
                                migrated_threads.c.id,
                                migrated_threads.c.stable_anchor_initialized,
                            )
                        ).all()
                    )

                assert len(stable_rows) == 1
                stable = stable_rows[0]
                assert stable["id"] != earlier_anchor_id
                assert stable["thread_id"] == selected_thread_id
                assert stable["document_id"] == document_id
                assert stable["message_id"] is None
                assert stable["selection_index"] is None
                assert stable["selected_text"] == "e" * 80
                assert stable["pages_json"] == [
                    {
                        "page_index": 3,
                        "rects": [{"x0": 1, "y0": 2, "x1": 3, "y1": 4}],
                    }
                ]
                assert stable["source_offsets_json"] is None
                assert stable["sentence_indices_json"] is None
                assert {row["id"] for row in submitted_rows} == {
                    earlier_anchor_id,
                    second_earlier_anchor_id,
                    later_anchor_id,
                }
                submitted_by_id = {row["id"]: row for row in submitted_rows}
                assert (
                    submitted_by_id[later_anchor_id]["message_id"] == later_message_id
                )
                assert submitted_by_id[later_anchor_id]["selection_index"] == 0
                assert submitted_by_id[later_anchor_id]["selected_text"] == (
                    "later selection"
                )
                assert submitted_by_id[later_anchor_id]["pages_json"] == [
                    {
                        "page_index": 8,
                        "rects": [{"x0": 8, "y0": 8, "x1": 9, "y1": 9}],
                    }
                ]
                assert submitted_by_id[second_earlier_anchor_id]["message_id"] == (
                    earlier_message_id
                )
                assert submitted_by_id[second_earlier_anchor_id]["selection_index"] == 1
                assert submitted_by_id[second_earlier_anchor_id]["selected_text"] == (
                    "second earlier selection"
                )
                assert submitted_by_id[second_earlier_anchor_id]["pages_json"] == [
                    {
                        "page_index": 1,
                        "rects": [{"x0": 20, "y0": 20, "x1": 21, "y1": 21}],
                    }
                ]
                assert submitted_by_id[earlier_anchor_id]["selected_text"] == "e" * 100
                earlier_rows = [
                    row
                    for row in submitted_rows
                    if row["message_id"] == earlier_message_id
                ]
                assert [row["selection_index"] for row in earlier_rows] == [0, 1]
                assert earlier_rows[0]["pages_json"] == earlier_pages
                assert earlier_rows[0]["source_offsets_json"] == {
                    "start": 12,
                    "end": 34,
                }
                assert earlier_rows[0]["sentence_indices_json"] == [2, 3]
                assert initialized_by_thread[selected_thread_id] is True
                assert initialized_by_thread[empty_thread_id] is False
            finally:
                engine.dispose()
                get_settings.cache_clear()
