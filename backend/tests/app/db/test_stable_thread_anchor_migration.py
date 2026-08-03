from __future__ import annotations

from datetime import UTC, datetime
from uuid import uuid4

from alembic import command
import sqlalchemy as sa

from tests.app.db.migration_test_support import migration_database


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

        command.upgrade(config, "head")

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
