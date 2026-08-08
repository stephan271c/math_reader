from __future__ import annotations

from contextlib import contextmanager
from datetime import UTC, datetime
from typing import Iterator
from uuid import uuid4

from alembic import command
from alembic.config import Config
from alembic.script import ScriptDirectory
import pytest
import sqlalchemy as sa
from sqlalchemy import create_engine, inspect, select, text
from sqlalchemy.engine import Engine

from app.core.config import get_settings
from app.rag.models import DocumentChunk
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
                yield Config("alembic.ini"), engine
            finally:
                engine.dispose()
                get_settings.cache_clear()


def test_postgres_alembic_base_to_head_builds_types_and_search_indexes(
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
            extension_versions = {
                extension_name: extension_version
                for extension_name, extension_version in connection.execute(
                    text(
                        "SELECT extname, extversion FROM pg_extension "
                        "WHERE extname IN ('vector', 'pg_textsearch')"
                    )
                ).tuples()
            }
            bm25_access_method, bm25_options = connection.execute(
                text(
                    """
                    SELECT am.amname, c.reloptions
                    FROM pg_class AS c
                    JOIN pg_am AS am ON am.oid = c.relam
                    JOIN pg_namespace AS n ON n.oid = c.relnamespace
                    WHERE n.nspname = current_schema()
                      AND c.relname =
                          'ix_document_chunks_search_text_english_bm25'
                    """
                )
            ).one()

        assert revision == ScriptDirectory.from_config(config).get_current_head()
        assert artifact_columns["ocr_blocks_json"] == "JSONB"
        assert chunk_columns["embedding"].startswith("VECTOR")
        assert (
            next(
                column
                for column in inspector.get_columns("document_chunks")
                if column["name"] == "search_text"
            )["nullable"]
            is False
        )
        assert message_columns["turn_context_json"] == "JSONB"
        assert {
            "ix_document_chunks_embedding_hnsw_ip",
            "ix_document_chunks_search_text_english_bm25",
        }.issubset(indexes)
        assert "ix_document_chunks_search_text_english_gin" not in indexes
        assert extension_versions["vector"]
        assert extension_versions["pg_textsearch"] == "1.3.1"
        assert bm25_access_method == "bm25"
        assert "text_config=english" in bm25_options
        assert valid_indexes["ix_document_chunks_embedding_hnsw_ip"] is True
        assert valid_indexes["ix_document_chunks_search_text_english_bm25"] is True
        assert {index.name for index in DocumentChunk.__table__.indexes} == {
            "ix_document_chunks_embedding_hnsw_ip",
            "ix_document_chunks_search_text_english_bm25",
        }


def test_postgres_arxiv_source_magic_enum_upgrade_and_downgrade_preserve_data(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _migrated_database(monkeypatch) as (config, engine):
        command.upgrade(config, "0059_simplify_diagnostics")
        document_id = uuid4()
        payload = b"persisted TeX source"
        with engine.begin() as connection:
            connection.execute(
                text(
                    """
                    INSERT INTO documents (
                        id, title, original_filename, file_size,
                        checksum_sha256, status
                    ) VALUES (
                        :document_id, 'Native enum migration', 'source.pdf', 1,
                        :checksum, 'uploaded'
                    )
                    """
                ),
                {"document_id": document_id, "checksum": "a" * 64},
            )
            connection.execute(
                text(
                    """
                    INSERT INTO arxiv_document_sources (
                        document_id, base_id, requested_version,
                        resolved_arxiv_id, resolved_version, abstract_url,
                        pdf_url, source_url, source_fetch_status,
                        source_fetch_diagnostic, source_archive, source_size,
                        source_magic_type, source_sha256
                    ) VALUES (
                        :document_id, '2012.34567', NULL,
                        '2012.34567v2', 2,
                        'https://arxiv.org/abs/2012.34567v2',
                        'https://arxiv.org/pdf/2012.34567v2.pdf',
                        'https://arxiv.org/e-print/2012.34567v2',
                        'downloaded', 'source_downloaded', :payload, :source_size,
                        'tex', :source_sha256
                    )
                    """
                ),
                {
                    "document_id": document_id,
                    "payload": payload,
                    "source_size": len(payload),
                    "source_sha256": "b" * 64,
                },
            )
            before = connection.execute(
                text(
                    "SELECT data_type, udt_name FROM information_schema.columns "
                    "WHERE table_schema = current_schema() "
                    "AND table_name = 'arxiv_document_sources' "
                    "AND column_name = 'source_magic_type'"
                )
            ).one()
        assert before == ("character varying", "varchar")

        command.upgrade(config, "0060_native_arxiv_source_magic")

        with engine.connect() as connection:
            native_column = connection.execute(
                text(
                    "SELECT data_type, udt_name FROM information_schema.columns "
                    "WHERE table_schema = current_schema() "
                    "AND table_name = 'arxiv_document_sources' "
                    "AND column_name = 'source_magic_type'"
                )
            ).one()
            labels = tuple(
                connection.scalars(
                    text(
                        "SELECT e.enumlabel FROM pg_type AS t "
                        "JOIN pg_enum AS e ON e.enumtypid = t.oid "
                        "JOIN pg_namespace AS n ON n.oid = t.typnamespace "
                        "WHERE n.nspname = current_schema() "
                        "AND t.typname = 'arxiv_source_magic_type' "
                        "ORDER BY e.enumsortorder"
                    )
                )
            )
            stored_magic = connection.scalar(
                text(
                    "SELECT source_magic_type::text FROM arxiv_document_sources "
                    "WHERE document_id = :document_id"
                ),
                {"document_id": document_id},
            )

        assert native_column == ("USER-DEFINED", "arxiv_source_magic_type")
        assert labels == ("gzip_tar", "tar", "gzip_tex", "tex", "pdf", "unknown")
        assert stored_magic == "tex"

        command.downgrade(config, "0059_simplify_diagnostics")

        with engine.connect() as connection:
            downgraded_column = connection.execute(
                text(
                    "SELECT data_type, udt_name FROM information_schema.columns "
                    "WHERE table_schema = current_schema() "
                    "AND table_name = 'arxiv_document_sources' "
                    "AND column_name = 'source_magic_type'"
                )
            ).one()
            stored_magic = connection.scalar(
                text(
                    "SELECT source_magic_type FROM arxiv_document_sources "
                    "WHERE document_id = :document_id"
                ),
                {"document_id": document_id},
            )
            enum_exists = connection.scalar(
                text(
                    "SELECT EXISTS ("
                    "SELECT 1 FROM pg_type AS t "
                    "JOIN pg_namespace AS n ON n.oid = t.typnamespace "
                    "WHERE n.nspname = current_schema() "
                    "AND t.typname = 'arxiv_source_magic_type'"
                    ")"
                )
            )

        assert downgraded_column == ("character varying", "varchar")
        assert stored_magic == "tex"
        assert enum_exists is False


def test_postgres_rag_bm25_cutover_and_rollback_preserve_chunk_data(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _migrated_database(monkeypatch) as (config, engine):
        command.upgrade(config, "0055_use_english_rag_fts")
        metadata = sa.MetaData()
        documents = sa.Table("documents", metadata, autoload_with=engine)
        chunks = sa.Table("document_chunks", metadata, autoload_with=engine)
        document_id = uuid4()
        chunk_id = uuid4()
        created_at = datetime(2026, 7, 30, 12, 0, tzinfo=UTC)
        updated_at = datetime(2026, 7, 31, 13, 15, tzinfo=UTC)
        embedding = [0.001] * 1024
        with engine.begin() as connection:
            connection.execute(
                documents.insert().values(
                    id=document_id,
                    title="BM25 migration contract",
                    original_filename="bm25.pdf",
                    file_size=321,
                    checksum_sha256="b" * 64,
                    status="fully_indexed",
                )
            )
            connection.execute(
                chunks.insert().values(
                    id=chunk_id,
                    document_id=document_id,
                    chunk_id="migration-chunk",
                    text="Raw display text for groups over the real numbers.",
                    search_text="group set_real",
                    source_offsets={"start": 12, "end": 64},
                    markdown_start_offset=12,
                    markdown_end_offset=64,
                    markdown_start_line=3,
                    markdown_end_line=4,
                    embedding=embedding,
                    created_at=created_at,
                    updated_at=updated_at,
                )
            )

        before = _chunk_storage_snapshot(engine, chunk_id)
        command.upgrade(config, "0058_rag_keyword_bm25")

        assert _chunk_storage_snapshot(engine, chunk_id) == before
        _assert_search_index_contract(
            engine,
            present="ix_document_chunks_search_text_english_bm25",
            absent="ix_document_chunks_search_text_english_gin",
        )

        command.downgrade(config, "0057_restore_tex_origin")

        assert _chunk_storage_snapshot(engine, chunk_id) == before
        _assert_search_index_contract(
            engine,
            present="ix_document_chunks_search_text_english_gin",
            absent="ix_document_chunks_search_text_english_bm25",
        )
        with engine.connect() as connection:
            assert (
                connection.scalar(
                    text(
                        "SELECT extversion FROM pg_extension "
                        "WHERE extname = 'pg_textsearch'"
                    )
                )
                is None
            )


def test_postgres_rag_bm25_cutover_rolls_back_on_conflicting_owned_index(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _migrated_database(monkeypatch) as (config, engine):
        command.upgrade(config, "0057_restore_tex_origin")
        with engine.begin() as connection:
            assert (
                connection.scalar(
                    text("SELECT 1 FROM pg_extension WHERE extname = 'pg_textsearch'")
                )
                is None
            )
            connection.execute(
                text(
                    """
                    CREATE INDEX ix_document_chunks_search_text_english_bm25
                    ON document_chunks (search_text)
                    """
                )
            )

        with pytest.raises(
            sa.exc.ProgrammingError,
            match="ix_document_chunks_search_text_english_bm25.*already exists",
        ):
            command.upgrade(config, "0058_rag_keyword_bm25")

        with engine.connect() as connection:
            revision = connection.scalar(
                text("SELECT version_num FROM alembic_version")
            )
            index_methods = {
                index_name: access_method
                for index_name, access_method in connection.execute(
                    text(
                        """
                        SELECT c.relname, am.amname
                        FROM pg_index AS i
                        JOIN pg_class AS c ON c.oid = i.indexrelid
                        JOIN pg_namespace AS n ON n.oid = c.relnamespace
                        JOIN pg_am AS am ON am.oid = c.relam
                        WHERE n.nspname = current_schema()
                          AND c.relname IN (
                              'ix_document_chunks_search_text_english_bm25',
                              'ix_document_chunks_search_text_english_gin'
                          )
                        """
                    )
                ).tuples()
            }
            pg_textsearch_installed = connection.scalar(
                text("SELECT 1 FROM pg_extension WHERE extname = 'pg_textsearch'")
            )
        assert revision == "0057_restore_tex_origin"
        assert index_methods == {
            "ix_document_chunks_search_text_english_bm25": "btree",
            "ix_document_chunks_search_text_english_gin": "gin",
        }
        assert pg_textsearch_installed is None

        with engine.begin() as connection:
            connection.execute(
                text("DROP INDEX ix_document_chunks_search_text_english_bm25")
            )

        command.upgrade(config, "0058_rag_keyword_bm25")
        _assert_search_index_contract(
            engine,
            present="ix_document_chunks_search_text_english_bm25",
            absent="ix_document_chunks_search_text_english_gin",
        )

        command.downgrade(config, "0057_restore_tex_origin")
        _assert_search_index_contract(
            engine,
            present="ix_document_chunks_search_text_english_gin",
            absent="ix_document_chunks_search_text_english_bm25",
        )
        with engine.connect() as connection:
            assert (
                connection.scalar(
                    text("SELECT 1 FROM pg_extension WHERE extname = 'pg_textsearch'")
                )
                is None
            )


def _chunk_storage_snapshot(engine: Engine, chunk_id) -> tuple[object, ...]:
    with engine.connect() as connection:
        return (
            connection.execute(
                text(
                    """
                SELECT text, search_text, source_offsets,
                       markdown_start_offset, markdown_end_offset,
                       markdown_start_line, markdown_end_line,
                       embedding::text, created_at, updated_at
                FROM document_chunks
                WHERE id = :chunk_id
                """
                ),
                {"chunk_id": chunk_id},
            )
            .one()
            ._tuple()
        )


def _assert_search_index_contract(
    engine: Engine,
    *,
    present: str,
    absent: str,
) -> None:
    with engine.connect() as connection:
        index_state = {
            index_name: valid_and_ready
            for index_name, valid_and_ready in connection.execute(
                text(
                    """
                    SELECT c.relname, i.indisvalid AND i.indisready
                    FROM pg_index AS i
                    JOIN pg_class AS c ON c.oid = i.indexrelid
                    JOIN pg_namespace AS n ON n.oid = c.relnamespace
                    WHERE n.nspname = current_schema()
                      AND c.relname IN (:present, :absent)
                    """
                ),
                {"present": present, "absent": absent},
            ).tuples()
        }
    assert index_state == {present: True}


def test_postgres_observability_cost_legacy_upgrade_renames_without_data_loss(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _migrated_database(monkeypatch) as (config, engine):
        command.upgrade(config, "0053_rag_indexing_authority")
        usage = sa.Table(
            "llm_usage_events",
            sa.MetaData(),
            autoload_with=engine,
        )
        event_id = uuid4()
        exact_cost = "1234567890.12345678"
        with engine.begin() as connection:
            connection.execute(
                usage.insert().values(
                    id=event_id,
                    operation="postgres_migration_test",
                    success=True,
                    cost_usd=exact_cost,
                    currency="USD",
                )
            )

        command.upgrade(config, "head")

        columns = {
            str(column["name"]): column
            for column in inspect(engine).get_columns("llm_usage_events")
        }
        canonical_usage = sa.Table(
            "llm_usage_events",
            sa.MetaData(),
            autoload_with=engine,
        )
        with engine.connect() as connection:
            cost = connection.scalar(
                select(canonical_usage.c.cost).where(canonical_usage.c.id == event_id)
            )
        assert set(columns).intersection({"cost", "cost_usd", "currency"}) == {"cost"}
        assert columns["cost"]["nullable"] is True
        assert columns["cost"]["type"].precision == 18
        assert columns["cost"]["type"].scale == 8
        assert str(cost) == exact_cost


def test_postgres_v2_chat_cutover_rolls_back_then_repairs_missing_resolution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _migrated_database(monkeypatch) as (config, engine):
        command.upgrade(config, "0055_use_english_rag_fts")
        metadata = sa.MetaData()
        projects = sa.Table("projects", metadata, autoload_with=engine)
        threads = sa.Table("chat_threads", metadata, autoload_with=engine)
        messages = sa.Table("chat_messages", metadata, autoload_with=engine)
        project_id = uuid4()
        thread_id = uuid4()
        valid_id = uuid4()
        invalid_id = uuid4()
        location = {
            "start_line": 10,
            "end_line": 12,
            "start_offset": None,
            "end_offset": None,
        }
        statement_output = {
            "document_id": "doc-1",
            "document_title": "Notes",
            "name": "Theorem 1",
            "statement": "Exact visible statement",
            "proof": None,
            "markdown_location": location,
            "proof_markdown_location": location,
            "equations": [],
            "references": [],
            "used_by": [],
        }
        valid_metadata = {
            "message_schema_version": 1,
            "ui_parts": [
                {
                    "type": "tool-statement_search",
                    "toolCallId": "statement-legacy",
                    "state": "output-available",
                    "input": {"query": "Theorem 1"},
                    "output": statement_output,
                    "title": "Using statement search",
                }
            ],
        }
        invalid_metadata = {
            "message_schema_version": 1,
            "ui_parts": [{"type": "text", "text": "invalid", "state": "done"}],
        }
        with engine.begin() as connection:
            connection.execute(projects.insert().values(id=project_id, name="Legacy"))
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
                        "id": valid_id,
                        "thread_id": thread_id,
                        "role": "ai",
                        "content": "valid",
                        "metadata_json": valid_metadata,
                        "turn_id": uuid4(),
                    },
                    {
                        "id": invalid_id,
                        "thread_id": thread_id,
                        "role": "ai",
                        "content": "invalid",
                        "metadata_json": invalid_metadata,
                        "turn_id": uuid4(),
                    },
                ],
            )

        with pytest.raises(RuntimeError, match=str(invalid_id)):
            command.upgrade(config, "head")

        with engine.connect() as connection:
            revision = connection.scalar(
                text("SELECT version_num FROM alembic_version")
            )
            stored = {
                message_id: metadata_json
                for message_id, metadata_json in connection.execute(
                    select(messages.c.id, messages.c.metadata_json).where(
                        messages.c.id.in_([valid_id, invalid_id])
                    )
                ).tuples()
            }
        assert revision == "0055_use_english_rag_fts"
        assert stored == {valid_id: valid_metadata, invalid_id: invalid_metadata}

        repaired_metadata = {
            "message_schema_version": 1,
            "ui_parts": [{"type": "step-start"}],
        }
        with engine.begin() as connection:
            connection.execute(
                messages.update()
                .where(messages.c.id == invalid_id)
                .values(metadata_json=repaired_metadata)
            )

        command.upgrade(config, "head")

        with engine.connect() as connection:
            revision = connection.scalar(
                text("SELECT version_num FROM alembic_version")
            )
            stored = {
                message_id: metadata_json
                for message_id, metadata_json in connection.execute(
                    select(messages.c.id, messages.c.metadata_json).where(
                        messages.c.id.in_([valid_id, invalid_id])
                    )
                ).tuples()
            }
        assert revision == ScriptDirectory.from_config(config).get_current_head()
        assert stored[valid_id] == {**valid_metadata, "message_schema_version": 2}
        assert "name_resolution" not in stored[valid_id]["ui_parts"][0]["output"]
        assert stored[invalid_id] == {
            **repaired_metadata,
            "message_schema_version": 2,
        }


def test_postgres_0024_to_head_invalidates_statements_and_preserves_chat_metadata(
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
                    "SELECT "
                    "(SELECT format_type(atttypid, atttypmod) "
                    " FROM pg_attribute "
                    " WHERE attrelid = 'document_statements'::regclass "
                    " AND attname = 'references'), "
                    "(SELECT format_type(atttypid, atttypmod) "
                    " FROM pg_attribute "
                    " WHERE attrelid = 'chat_messages'::regclass "
                    " AND attname = 'metadata_json'), "
                    "(SELECT format_type(atttypid, atttypmod) "
                    " FROM pg_attribute "
                    " WHERE attrelid = 'chat_messages'::regclass "
                    " AND attname = 'turn_context_json')"
                )
            ).one()

        # Revision 0051 intentionally clears this derived projection so the
        # supported ingestion path can rebuild it under the new body contract.
        assert statement_rows == []
        assert message_rows[human_ids[0]].metadata_json is None
        assert message_rows[human_ids[1]].metadata_json == {}
        assert message_rows[human_ids[2]].metadata_json == {
            "message_schema_version": 2,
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
