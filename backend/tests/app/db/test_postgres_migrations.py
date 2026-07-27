from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator
from uuid import uuid4

from alembic import command
from alembic.config import Config
import pytest
import sqlalchemy as sa
from sqlalchemy import create_engine, inspect, select, text
from sqlalchemy.engine import Engine

from app.core.config import get_settings
from tests.postgres_support import isolated_postgres_migration_url


pytestmark = pytest.mark.postgres


@contextmanager
def _migrated_database(
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[tuple[Config, Engine]]:
    with isolated_postgres_migration_url() as migration_url:
        with monkeypatch.context() as migration_env:
            rendered = migration_url.render_as_string(hide_password=False)
            migration_env.setenv("SYNC_DATABASE_URL", rendered)
            migration_env.setenv(
                "DATABASE_URL",
                migration_url.set(drivername="postgresql+asyncpg").render_as_string(
                    hide_password=False
                ),
            )
            get_settings.cache_clear()
            engine = create_engine(migration_url)
            try:
                with engine.begin() as connection:
                    connection.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
                _create_repository_width_alembic_version_table(engine)
                yield Config("alembic.ini"), engine
            finally:
                engine.dispose()
                get_settings.cache_clear()


def _create_repository_width_alembic_version_table(engine: Engine) -> None:
    metadata = sa.MetaData()
    sa.Table(
        "alembic_version",
        metadata,
        sa.Column("version_num", sa.String(length=255), nullable=False),
        sa.PrimaryKeyConstraint("version_num", name="alembic_version_pkc"),
    )
    metadata.create_all(engine)


def test_postgres_alembic_base_to_head_builds_types_and_concurrent_indexes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _migrated_database(monkeypatch) as (config, engine):
        command.upgrade(config, "head")

        inspector = inspect(engine)
        artifact_columns = {
            column["name"]: str(column["type"])
            for column in inspector.get_columns("document_artifacts")
        }
        chunk_columns = {
            column["name"]: str(column["type"])
            for column in inspector.get_columns("document_chunks")
        }
        message_columns = {
            column["name"]: str(column["type"])
            for column in inspector.get_columns("chat_messages")
        }
        with engine.connect() as connection:
            revision = connection.scalar(
                text("SELECT version_num FROM alembic_version")
            )
            indexes = set(
                connection.scalars(
                    text(
                        "SELECT indexname FROM pg_indexes "
                        "WHERE schemaname = current_schema()"
                    )
                )
            )
            valid_indexes = {
                index_name: is_valid
                for index_name, is_valid in connection.execute(
                    text(
                        "SELECT c.relname, i.indisvalid AND i.indisready "
                        "FROM pg_index i JOIN pg_class c ON c.oid = i.indexrelid "
                        "JOIN pg_namespace n ON n.oid = c.relnamespace "
                        "WHERE n.nspname = current_schema()"
                    )
                ).tuples()
            }

        assert revision == "0050_remove_context_sidecars"
        assert artifact_columns["ocr_blocks_json"] == "JSONB"
        assert chunk_columns["embedding"].startswith("VECTOR")
        assert message_columns["turn_context_json"] == "JSONB"
        assert {
            "ix_document_chunks_embedding_hnsw_ip",
            "ix_document_chunks_search_text_gin",
        }.issubset(indexes)
        assert valid_indexes["ix_document_chunks_embedding_hnsw_ip"] is True
        assert valid_indexes["ix_document_chunks_search_text_gin"] is True


def test_postgres_0024_to_head_preserves_json_and_chat_metadata_exactly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _migrated_database(monkeypatch) as (config, engine):
        command.upgrade(config, "0024_normalize_statement_reference_pointers")
        project_id = uuid4()
        document_id = uuid4()
        thread_id = uuid4()
        statement_ids = [uuid4() for _ in range(4)]
        human_ids = [uuid4() for _ in range(3)]
        assistant_id = uuid4()
        metadata = sa.MetaData()
        projects = sa.Table("projects", metadata, autoload_with=engine)
        documents = sa.Table("documents", metadata, autoload_with=engine)
        statements = sa.Table("document_statements", metadata, autoload_with=engine)
        threads = sa.Table("chat_threads", metadata, autoload_with=engine)
        messages = sa.Table("chat_messages", metadata, autoload_with=engine)
        with engine.begin() as connection:
            connection.execute(projects.insert().values(id=project_id, name="Legacy"))
            connection.execute(
                documents.insert().values(
                    id=document_id,
                    title="Legacy",
                    original_filename="legacy.pdf",
                    content_type="application/pdf",
                    file_size=1,
                    checksum_sha256="a" * 64,
                    status="statements_ready",
                )
            )
            connection.execute(
                statements.insert(),
                [
                    {
                        "id": statement_ids[0],
                        "document_id": document_id,
                        "statement_index": 0,
                        "statement_text": "Valid mixed arrays.",
                        "equations_json": ["x", 7, None],
                        "references_json": [1, "bad", 2.5, True],
                        "used_by_json": [2, "bad"],
                    },
                    {
                        "id": statement_ids[1],
                        "document_id": document_id,
                        "statement_index": 1,
                        "statement_text": "Empty arrays.",
                        "equations_json": [],
                        "references_json": [],
                        "used_by_json": [],
                    },
                    {
                        "id": statement_ids[2],
                        "document_id": document_id,
                        "statement_index": 2,
                        "statement_text": "Null arrays.",
                        "equations_json": None,
                        "references_json": None,
                        "used_by_json": None,
                    },
                    {
                        "id": statement_ids[3],
                        "document_id": document_id,
                        "statement_index": 3,
                        "statement_text": "Malformed objects.",
                        "equations_json": {"bad": True},
                        "references_json": {"bad": True},
                        "used_by_json": {"bad": True},
                    },
                ],
            )
            connection.execute(
                threads.insert().values(
                    id=thread_id,
                    project_id=project_id,
                    title="Legacy chat",
                    metadata_json=None,
                )
            )
            connection.execute(
                messages.insert(),
                [
                    {
                        "id": human_ids[0],
                        "thread_id": thread_id,
                        "role": "human",
                        "content": "Null metadata",
                        "metadata_json": None,
                        "turn_id": uuid4(),
                        "is_generated_context": False,
                        "context_event": None,
                        "context_human_message_id": None,
                    },
                    {
                        "id": human_ids[1],
                        "thread_id": thread_id,
                        "role": "human",
                        "content": "Empty metadata",
                        "metadata_json": {},
                        "turn_id": uuid4(),
                        "is_generated_context": False,
                        "context_event": None,
                        "context_human_message_id": None,
                    },
                    {
                        "id": human_ids[2],
                        "thread_id": thread_id,
                        "role": "human",
                        "content": "Valid metadata",
                        "metadata_json": {
                            "selections": [
                                {
                                    "document_id": str(document_id),
                                    "document_title": "Legacy",
                                    "text": "Selected text",
                                    "pages": [
                                        {
                                            "page_index": 0,
                                            "rects": [
                                                {
                                                    "x0": 0.0,
                                                    "y0": 0.0,
                                                    "x1": 1.0,
                                                    "y1": 1.0,
                                                }
                                            ],
                                        }
                                    ],
                                }
                            ]
                        },
                        "turn_id": uuid4(),
                        "is_generated_context": False,
                        "context_event": None,
                        "context_human_message_id": None,
                    },
                    {
                        "id": assistant_id,
                        "thread_id": thread_id,
                        "role": "ai",
                        "content": "Malformed metadata is retained",
                        "metadata_json": ["historical", "malformed"],
                        "turn_id": uuid4(),
                        "is_generated_context": False,
                        "context_event": None,
                        "context_human_message_id": None,
                    },
                ],
            )

        command.upgrade(config, "head")

        final_statements = sa.Table(
            "document_statements",
            sa.MetaData(),
            autoload_with=engine,
        )
        final_messages = sa.Table("chat_messages", sa.MetaData(), autoload_with=engine)
        with engine.connect() as connection:
            statement_rows = list(
                connection.execute(
                    select(
                        final_statements.c.statement_index,
                        final_statements.c.equations,
                        final_statements.c["references"],
                        final_statements.c.used_by,
                    )
                    .where(final_statements.c.document_id == document_id)
                    .order_by(final_statements.c.statement_index)
                )
            )
            message_rows = {
                row.id: row
                for row in connection.execute(
                    select(
                        final_messages.c.id,
                        final_messages.c.metadata_json,
                        final_messages.c.turn_context_json,
                    ).where(final_messages.c.thread_id == thread_id)
                )
            }
            type_row = connection.execute(
                text(
                    'SELECT pg_typeof("references")::text, '
                    "pg_typeof(metadata_json)::text, "
                    "pg_typeof(turn_context_json)::text "
                    "FROM document_statements CROSS JOIN chat_messages LIMIT 1"
                )
            ).one()

        assert [
            (row.equations, row.references, row.used_by) for row in statement_rows
        ] == [
            (["x"], [1], [2]),
            ([], [], []),
            (None, None, None),
            (None, None, None),
        ]
        assert message_rows[human_ids[0]].metadata_json is None
        assert message_rows[human_ids[1]].metadata_json == {}
        assert message_rows[human_ids[2]].metadata_json == {
            "message_schema_version": 1,
            "selections": [
                {
                    "document_id": str(document_id),
                    "document_title": "Legacy",
                    "text": "Selected text",
                    "pages": [
                        {
                            "page_index": 0,
                            "rects": [
                                {
                                    "x0": 0.0,
                                    "y0": 0.0,
                                    "x1": 1.0,
                                    "y1": 1.0,
                                }
                            ],
                        }
                    ],
                }
            ],
        }
        assert message_rows[assistant_id].metadata_json == [
            "historical",
            "malformed",
        ]
        assert all(message_rows[human_id].turn_context_json for human_id in human_ids)
        assert tuple(type_row) == ("integer[]", "jsonb", "jsonb")
