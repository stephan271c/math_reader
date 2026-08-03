from __future__ import annotations

from pathlib import Path
from typing import Any
from uuid import uuid4

from alembic import command
import pytest
import sqlalchemy as sa
from sqlalchemy import create_engine, inspect, select, text

from tests.app.db.migration_test_support import (
    load_migration_module as _load_migration_module,
    migration_database as _migration_database,
)


def _compact_sql(sql: object) -> str:
    return " ".join(str(sql).split())


class _EmptyResult:
    def all(self) -> list[Any]:
        return []


class _PostgresBind:
    def __init__(self, operations: list[tuple[str, Any]]) -> None:
        self.dialect = type("Dialect", (), {"name": "postgresql"})()
        self._operations = operations
        self.shared_preload_libraries = "pg_textsearch"

    def execute(
        self,
        statement: Any,
        parameters: dict[str, Any] | None = None,
    ) -> _EmptyResult:
        del parameters
        self._operations.append(("bind_execute", statement))
        return _EmptyResult()

    def scalar(
        self,
        statement: Any,
        parameters: dict[str, Any] | None = None,
    ) -> Any:
        del parameters
        if "shared_preload_libraries" in str(statement):
            return self.shared_preload_libraries
        raise AssertionError(f"Unexpected scalar migration query: {statement}")


class _AutocommitBlock:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *exc_info: object) -> None:
        return None


class _MigrationContext:
    def autocommit_block(self) -> _AutocommitBlock:
        return _AutocommitBlock()


class _BatchRecorder:
    def __init__(self, operations: list[tuple[str, Any]], table_name: str) -> None:
        self._operations = operations
        self._table_name = table_name

    def __enter__(self) -> "_BatchRecorder":
        return self

    def __exit__(self, *exc_info: object) -> None:
        return None

    def add_column(self, column: sa.Column[Any]) -> None:
        self._operations.append(("batch_add_column", self._table_name, column))

    def alter_column(self, column_name: str, **kwargs: Any) -> None:
        self._operations.append(
            ("batch_alter_column", self._table_name, column_name, kwargs)
        )

    def drop_column(self, column_name: str) -> None:
        self._operations.append(("batch_drop_column", self._table_name, column_name))


class _AlembicOpRecorder:
    def __init__(self) -> None:
        self.operations: list[tuple[str, Any]] = []
        self.bind = _PostgresBind(self.operations)

    def get_bind(self) -> _PostgresBind:
        return self.bind

    def get_context(self) -> _MigrationContext:
        return _MigrationContext()

    def execute(self, statement: Any) -> None:
        self.operations.append(("execute", statement))

    def batch_alter_table(self, table_name: str) -> _BatchRecorder:
        return _BatchRecorder(self.operations, table_name)


def _documents_table_before_content_type_drop() -> sa.TableClause:
    return sa.table(
        "documents",
        sa.column("id", sa.Uuid()),
        sa.column("title", sa.String()),
        sa.column("original_filename", sa.String()),
        sa.column("content_type", sa.String()),
        sa.column("file_size", sa.Integer()),
        sa.column("checksum_sha256", sa.String()),
        sa.column("status", sa.String()),
    )


def _assert_concurrent_index_sql(
    create_sql: object,
    drop_sql: object,
    *,
    index_name: str,
    table_name: str,
    expression_fragment: str,
    expected_drop_sql: str,
    where_fragment: str | None = None,
) -> None:
    compact_create_sql = _compact_sql(create_sql)
    assert f"CREATE INDEX CONCURRENTLY {index_name}" in compact_create_sql
    assert f"ON {table_name}" in compact_create_sql
    assert expression_fragment in compact_create_sql
    if where_fragment is not None:
        assert where_fragment in compact_create_sql
    assert _compact_sql(drop_sql) == expected_drop_sql


def test_alembic_upgrade_creates_scaffold_tables(tmp_path: Path, monkeypatch) -> None:
    with _migration_database(tmp_path, monkeypatch, "migration.sqlite3") as (
        _,
        config,
        engine,
    ):
        command.upgrade(config, "head")

        inspector = inspect(engine)
        tables = set(inspector.get_table_names())
        assert {
            "projects",
            "documents",
            "project_documents",
            "document_artifacts",
            "document_chunks",
            "chat_threads",
            "chat_thread_creation_requests",
            "chat_messages",
            "document_chat_anchors",
            "document_alignment_pages",
            "document_statements",
            "document_statement_labels",
            "arxiv_document_sources",
            "observability_events",
            "llm_usage_events",
            "extraction_pipeline_configs",
        }.issubset(tables)
        assert "chat_turns" not in tables
        assert "chat_turn_admissions" not in tables

        chat_thread_columns = {
            column["name"]: column for column in inspector.get_columns("chat_threads")
        }
        assert chat_thread_columns["stable_anchor_initialized"]["nullable"] is False

        creation_columns = {
            column["name"]
            for column in inspector.get_columns("chat_thread_creation_requests")
        }
        assert creation_columns == {
            "id",
            "project_id",
            "idempotency_key_digest",
            "payload_fingerprint",
            "thread_id",
            "created_at",
            "updated_at",
        }
        creation_uniques = inspector.get_unique_constraints(
            "chat_thread_creation_requests"
        )
        assert any(
            unique["name"] == "uq_chat_thread_creation_requests_project_key"
            and set(unique["column_names"]) == {"project_id", "idempotency_key_digest"}
            for unique in creation_uniques
        )

        document_chunk_columns = {
            column["name"] for column in inspector.get_columns("document_chunks")
        }
        assert {
            "source_ocr_markdown_sha256",
            "source_ocr_blocks_sha256",
            "source_pdf_sha256",
            "chunker_version",
            "chunker_config_json",
        }.isdisjoint(document_chunk_columns)
        assert {
            "chunk_id",
            "text",
            "search_text",
            "is_oversized",
            "embedding",
        }.issubset(document_chunk_columns)

        artifact_columns = {
            column["name"] for column in inspector.get_columns("document_artifacts")
        }
        assert {
            "pdf_line_index_json",
            "pdf_line_index_version",
            "ocr_revision",
            "annotations_json",
            "annotation_revision",
        }.issubset(artifact_columns)
        assert "annotated_pdf" not in artifact_columns
        assert "pdf_line_index_source_pdf_sha256" not in artifact_columns

        alignment_columns = {
            column["name"]
            for column in inspector.get_columns("document_alignment_pages")
        }
        assert "pipeline_generation_id" in alignment_columns
        assert {
            "source_ocr_markdown_sha256",
            "source_ocr_blocks_sha256",
            "source_pdf_sha256",
        }.isdisjoint(alignment_columns)

        chat_message_turn_fks = [
            foreign_key
            for foreign_key in inspector.get_foreign_keys("chat_messages")
            if foreign_key["constrained_columns"] == ["turn_id"]
        ]
        assert chat_message_turn_fks == []

        chat_anchor_columns = {
            column["name"]: column
            for column in inspector.get_columns("document_chat_anchors")
        }
        assert chat_anchor_columns["source"]["nullable"] is False
        assert chat_anchor_columns["selection_index"]["nullable"] is True

        chat_anchor_indexes = {
            index["name"]: index
            for index in inspector.get_indexes("document_chat_anchors")
        }
        assert "uq_document_chat_anchors_submitted_selection_message" not in (
            chat_anchor_indexes
        )
        submitted_anchor_index = chat_anchor_indexes[
            "uq_document_chat_anchors_submitted_selection_message_index"
        ]
        assert submitted_anchor_index["unique"] == 1
        assert submitted_anchor_index["column_names"] == [
            "thread_id",
            "message_id",
            "selection_index",
        ]
        assert (
            chat_anchor_indexes["uq_document_chat_anchors_thread_anchor"]["unique"] == 1
        )
        assert chat_anchor_indexes["ix_document_chat_anchors_document_thread_anchor"][
            "column_names"
        ] == ["document_id", "id"]
        assert chat_anchor_indexes[
            "ix_document_chat_anchors_thread_document_submitted"
        ]["column_names"] == ["thread_id", "document_id", "id"]
        chat_anchor_checks = {
            check["name"]: _compact_sql(check["sqltext"])
            for check in inspector.get_check_constraints("document_chat_anchors")
        }
        assert (
            chat_anchor_checks["ck_document_chat_anchors_selection_index_nonnegative"]
            == "selection_index IS NULL OR selection_index >= 0"
        )
        assert (
            chat_anchor_checks["ck_document_chat_anchors_manual_selection_index_null"]
            == "source != 'manual' OR selection_index IS NULL"
        )
        assert chat_anchor_checks[
            "ck_document_chat_anchors_linked_submitted_selection_index"
        ] == (
            "source != 'submitted_selection' OR message_id IS NULL "
            "OR selection_index IS NOT NULL"
        )
        assert (
            chat_anchor_checks[
                "ck_document_chat_anchors_thread_anchor_selection_index_null"
            ]
            == "source != 'thread_anchor' OR selection_index IS NULL"
        )


def test_observability_cost_clean_migration_uses_canonical_physical_schema(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _migration_database(
        tmp_path, monkeypatch, "observability-cost-clean-history.sqlite3"
    ) as (_, config, engine):
        command.upgrade(config, "head")

        columns = {
            str(column["name"]): column
            for column in inspect(engine).get_columns("llm_usage_events")
        }
        assert set(columns).intersection({"cost", "cost_usd", "currency"}) == {"cost"}
        assert columns["cost"]["nullable"] is True
        assert columns["cost"]["type"].precision == 18
        assert columns["cost"]["type"].scale == 8


def test_submitted_anchor_index_migration_backfills_and_downgrades_deterministically(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _migration_database(
        tmp_path, monkeypatch, "submitted-anchor-selection-index.sqlite3"
    ) as (_, config, engine):
        command.upgrade(config, "0037_submitted_selection_chat_anchor_source")

        project_id = uuid4()
        document_id = uuid4()
        thread_id = uuid4()
        message_id = uuid4()
        first_anchor_id = uuid4()
        projects = sa.table(
            "projects",
            sa.column("id", sa.Uuid()),
            sa.column("name", sa.String()),
        )
        documents = sa.table(
            "documents",
            sa.column("id", sa.Uuid()),
            sa.column("title", sa.String()),
            sa.column("original_filename", sa.String()),
            sa.column("file_size", sa.Integer()),
            sa.column("checksum_sha256", sa.String()),
            sa.column("status", sa.String()),
        )
        threads = sa.table(
            "chat_threads",
            sa.column("id", sa.Uuid()),
            sa.column("project_id", sa.Uuid()),
            sa.column("title", sa.String()),
        )
        messages = sa.table(
            "chat_messages",
            sa.column("id", sa.Uuid()),
            sa.column("thread_id", sa.Uuid()),
            sa.column("role", sa.String()),
            sa.column("content", sa.Text()),
        )
        anchors_before = sa.table(
            "document_chat_anchors",
            sa.column("id", sa.Uuid()),
            sa.column("document_id", sa.Uuid()),
            sa.column("thread_id", sa.Uuid()),
            sa.column("message_id", sa.Uuid()),
            sa.column("source", sa.String()),
            sa.column("selected_text", sa.Text()),
            sa.column("pages_json", sa.JSON()),
        )
        with engine.begin() as connection:
            connection.execute(projects.insert().values(id=project_id, name="Project"))
            connection.execute(
                documents.insert().values(
                    id=document_id,
                    title="Document",
                    original_filename="document.pdf",
                    file_size=1,
                    checksum_sha256="a" * 64,
                    status="uploaded",
                )
            )
            connection.execute(
                threads.insert().values(
                    id=thread_id,
                    project_id=project_id,
                    title="Thread",
                )
            )
            connection.execute(
                messages.insert().values(
                    id=message_id,
                    thread_id=thread_id,
                    role="human",
                    content="Question",
                )
            )
            connection.execute(
                anchors_before.insert().values(
                    id=first_anchor_id,
                    document_id=document_id,
                    thread_id=thread_id,
                    message_id=message_id,
                    source="submitted_selection",
                    selected_text="lowest index",
                    pages_json=[],
                )
            )

        command.upgrade(config, "0038_index_submitted_selection_chat_anchors")

        anchors_after = sa.table(
            "document_chat_anchors",
            sa.column("id", sa.Uuid()),
            sa.column("document_id", sa.Uuid()),
            sa.column("thread_id", sa.Uuid()),
            sa.column("message_id", sa.Uuid()),
            sa.column("selection_index", sa.Integer()),
            sa.column("source", sa.String()),
            sa.column("selected_text", sa.Text()),
            sa.column("pages_json", sa.JSON()),
        )
        with engine.begin() as connection:
            backfilled = connection.execute(
                select(anchors_after.c.selection_index).where(
                    anchors_after.c.id == first_anchor_id
                )
            ).scalar_one()
            assert backfilled == 0
            connection.execute(
                anchors_after.insert().values(
                    id=uuid4(),
                    document_id=document_id,
                    thread_id=thread_id,
                    message_id=message_id,
                    selection_index=1,
                    source="submitted_selection",
                    selected_text="discarded on downgrade",
                    pages_json=[],
                )
            )

        command.downgrade(config, "0037_submitted_selection_chat_anchor_source")

        inspector = inspect(engine)
        assert "selection_index" not in {
            column["name"] for column in inspector.get_columns("document_chat_anchors")
        }
        indexes = {
            index["name"]: index
            for index in inspector.get_indexes("document_chat_anchors")
        }
        restored = indexes["uq_document_chat_anchors_submitted_selection_message"]
        assert restored["column_names"] == [
            "document_id",
            "thread_id",
            "message_id",
        ]
        with engine.connect() as connection:
            retained_texts = (
                connection.execute(
                    select(anchors_before.c.selected_text).where(
                        anchors_before.c.message_id == message_id
                    )
                )
                .scalars()
                .all()
            )
        assert retained_texts == ["lowest index"]


@pytest.mark.parametrize(
    (
        "migration_filename",
        "index_name",
        "table_name",
        "expression_fragment",
        "where_fragment",
        "expected_drop_sql",
    ),
    [
        (
            "0006_add_hnsw_inner_product_index.py",
            "ix_document_chunks_embedding_hnsw_ip",
            "document_chunks",
            "USING hnsw (embedding vector_ip_ops)",
            "WHERE embedding IS NOT NULL",
            "DROP INDEX CONCURRENTLY IF EXISTS ix_document_chunks_embedding_hnsw_ip",
        ),
        (
            "0007_add_document_chunks_text_search_index.py",
            "ix_document_chunks_text_search_gin",
            "document_chunks",
            "USING gin (to_tsvector('simple', text))",
            None,
            "DROP INDEX CONCURRENTLY IF EXISTS ix_document_chunks_text_search_gin",
        ),
    ],
)
def test_concurrent_index_migrations_use_expected_postgres_sql(
    migration_filename: str,
    index_name: str,
    table_name: str,
    expression_fragment: str,
    where_fragment: str | None,
    expected_drop_sql: str,
) -> None:
    migration = _load_migration_module(migration_filename)
    recorder = _AlembicOpRecorder()
    migration.op = recorder

    migration.upgrade()

    assert len(recorder.operations) == 1
    assert recorder.operations[0][0] == "execute"

    downgrade_recorder = _AlembicOpRecorder()
    migration.op = downgrade_recorder

    migration.downgrade()

    assert len(downgrade_recorder.operations) == 1
    assert downgrade_recorder.operations[0][0] == "execute"
    _assert_concurrent_index_sql(
        recorder.operations[0][1],
        downgrade_recorder.operations[0][1],
        index_name=index_name,
        table_name=table_name,
        expression_fragment=expression_fragment,
        where_fragment=where_fragment,
        expected_drop_sql=expected_drop_sql,
    )


def test_drop_artifact_resolved_statements_migration_backfills_statement_rows(
    tmp_path: Path, monkeypatch
) -> None:
    with _migration_database(tmp_path, monkeypatch, "legacy-statements.sqlite3") as (
        _,
        config,
        engine,
    ):
        command.upgrade(config, "0021_remove_programmatic_reference_app_schema")

        document_id = uuid4()
        payload = {
            "statements": [
                {
                    "index": 0,
                    "type": "Lemma",
                    "author_label": "1",
                    "system_number": "1",
                    "statement": "Lemma 1. A.",
                    "document_offsets": {"start": 0, "end": 11},
                    "highlight_regions": [{"page_index": 0, "bbox_2d": [1, 2, 3, 4]}],
                    "references": [{"raw": "Theorem 2"}],
                    "programmatic_references": [{"raw": "Theorem 2"}],
                }
            ],
            "summary": {"statements_total": 1, "programmatic_reference_total": 1},
        }
        documents = _documents_table_before_content_type_drop()
        artifacts = sa.table(
            "document_artifacts",
            sa.column("document_id", sa.Uuid()),
            sa.column("ocr_markdown", sa.Text()),
            sa.column("resolved_statements_json", sa.JSON()),
        )
        with engine.begin() as connection:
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
                artifacts.insert().values(
                    document_id=document_id,
                    ocr_markdown="Lemma 1. A.",
                    resolved_statements_json=payload,
                )
            )

        command.upgrade(config, "head")

        inspector = inspect(engine)
        artifact_columns = {
            column["name"] for column in inspector.get_columns("document_artifacts")
        }
        assert "resolved_statements_json" not in artifact_columns

        statements = sa.table(
            "document_statements",
            sa.column("id", sa.Uuid()),
            sa.column("document_id", sa.Uuid()),
            sa.column("statement_index", sa.Integer()),
            sa.column("statement_text", sa.Text()),
            sa.column("markdown_start_line", sa.Integer()),
            sa.column("references", sa.JSON()),
        )
        labels = sa.table(
            "document_statement_labels",
            sa.column("document_id", sa.Uuid()),
            sa.column("normalized_type", sa.String()),
            sa.column("normalized_label", sa.String()),
        )
        with engine.connect() as connection:
            statement = connection.execute(
                select(statements).where(statements.c.document_id == document_id)
            ).one()
            label_rows = connection.execute(
                select(labels.c.normalized_type, labels.c.normalized_label).where(
                    labels.c.document_id == document_id
                )
            ).all()

        assert statement.statement_index == 0
        assert statement.statement_text == "Lemma 1. A."
        assert statement.markdown_start_line == 1
        assert statement._mapping["references"] == []
        assert ("lemma", "1") in label_rows


def test_statement_reference_pointer_migration_normalizes_existing_rows(
    tmp_path: Path, monkeypatch
) -> None:
    with _migration_database(
        tmp_path, monkeypatch, "legacy-reference-pointers.sqlite3"
    ) as (_, config, engine):
        command.upgrade(config, "0023_normalize_chat_generated_context_metadata")

        document_id = uuid4()
        documents = _documents_table_before_content_type_drop()
        statements = sa.table(
            "document_statements",
            sa.column("id", sa.Uuid()),
            sa.column("document_id", sa.Uuid()),
            sa.column("statement_index", sa.Integer()),
            sa.column("statement_text", sa.Text()),
            sa.column("references_json", sa.JSON()),
            sa.column("used_by_json", sa.JSON()),
        )
        with engine.begin() as connection:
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
                        "id": uuid4(),
                        "document_id": document_id,
                        "statement_index": 0,
                        "statement_text": "Lemma 1.",
                        "references_json": [],
                        "used_by_json": [
                            {"statement_index": 1},
                            {"statement_index": 1},
                            {"statement_index": 99},
                            {"statement_index": True},
                        ],
                    },
                    {
                        "id": uuid4(),
                        "document_id": document_id,
                        "statement_index": 1,
                        "statement_text": "Theorem 2.",
                        "references_json": [
                            {"raw": "Lemma 1", "resolved_index": 0},
                            {"raw": "Lemma 1 again", "resolved_index": 0},
                            2,
                            {"raw": "Corollary 3", "resolved_index": 2},
                            {"raw": "Missing", "resolved_index": 99},
                            {"raw": "Unresolved"},
                        ],
                        "used_by_json": [{"statement_index": 0}],
                    },
                    {
                        "id": uuid4(),
                        "document_id": document_id,
                        "statement_index": 2,
                        "statement_text": "Corollary 3.",
                        "references_json": [{"resolved_index": True}],
                        "used_by_json": [],
                    },
                ],
            )

        command.upgrade(config, "head")

        migrated_statements = sa.table(
            "document_statements",
            sa.column("document_id", sa.Uuid()),
            sa.column("statement_index", sa.Integer()),
            sa.column("references", sa.JSON()),
            sa.column("used_by", sa.JSON()),
        )
        with engine.connect() as connection:
            rows = connection.execute(
                select(
                    migrated_statements.c.statement_index,
                    migrated_statements.c["references"],
                    migrated_statements.c.used_by,
                )
                .where(migrated_statements.c.document_id == document_id)
                .order_by(migrated_statements.c.statement_index)
            ).all()

        assert [(row._mapping["references"], row.used_by) for row in rows] == [
            ([], [1]),
            ([0, 2], []),
            ([], [1]),
        ]


def test_app_region_schema_migration_normalizes_existing_region_blobs(
    tmp_path: Path, monkeypatch
) -> None:
    with _migration_database(tmp_path, monkeypatch, "legacy-region-schema.sqlite3") as (
        _,
        config,
        engine,
    ):
        command.upgrade(config, "0025_rename_statement_list_columns")

        document_id = uuid4()
        documents = _documents_table_before_content_type_drop()
        statements = sa.table(
            "document_statements",
            sa.column("id", sa.Uuid()),
            sa.column("document_id", sa.Uuid()),
            sa.column("statement_index", sa.Integer()),
            sa.column("statement_text", sa.Text()),
            sa.column("pdf_regions_json", sa.JSON()),
            sa.column("line_regions_json", sa.JSON()),
            sa.column("proof_pdf_regions_json", sa.JSON()),
            sa.column("proof_line_regions_json", sa.JSON()),
        )
        chunks = sa.table(
            "document_chunks",
            sa.column("id", sa.Uuid()),
            sa.column("document_id", sa.Uuid()),
            sa.column("chunk_id", sa.String()),
            sa.column("text", sa.Text()),
            sa.column("pdf_regions_json", sa.JSON()),
            sa.column("line_regions_json", sa.JSON()),
            sa.column("is_oversized", sa.Boolean()),
        )
        rich_pdf_region = {
            "page_index": 2,
            "page_number": 3,
            "bbox_2d": [1, 2, 3, 4],
            "x0": 1,
            "y0": 2,
            "x1": 3,
            "y1": 4,
            "source": "statement_highlight",
        }
        rich_line_region = {
            "page": 2,
            "page_number": 3,
            "bbox_2d": [5, 6, 7, 8],
            "block_index": 9,
            "line_index": 10,
            "global_line_index": 11,
            "global_block_index": 12,
            "text_excerpt": "drop me",
            "source": "alignment",
        }
        with engine.begin() as connection:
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
                statements.insert().values(
                    id=uuid4(),
                    document_id=document_id,
                    statement_index=0,
                    statement_text="Lemma 1.",
                    pdf_regions_json=[
                        rich_pdf_region,
                        {"page_index": 4},
                        {"page_index": -1, "bbox_2d": [9, 9, 9, 9]},
                        {"page": -2, "bbox_2d": [9, 9, 9, 9]},
                    ],
                    line_regions_json=[
                        rich_line_region,
                        {"page_index": 4},
                        {"page_index": -1, "global_line_index": 99},
                        {"page": -2, "bbox_2d": [9, 9, 9, 9]},
                    ],
                    proof_pdf_regions_json=[{**rich_pdf_region, "page_index": 3}],
                    proof_line_regions_json=[
                        {
                            "page_index": 3,
                            "global_line_index": 7,
                            "source": "alignment",
                        }
                    ],
                )
            )
            connection.execute(
                chunks.insert().values(
                    id=uuid4(),
                    document_id=document_id,
                    chunk_id="chunk_001",
                    text="Chunk text.",
                    pdf_regions_json=[
                        rich_pdf_region,
                        {"page_index": -1, "bbox_2d": [9, 9, 9, 9]},
                    ],
                    line_regions_json=[
                        rich_line_region,
                        {"page": -2, "bbox_2d": [9, 9, 9, 9]},
                    ],
                    is_oversized=False,
                )
            )

        command.upgrade(config, "head")

        with engine.connect() as connection:
            statement = connection.execute(select(statements)).one()
            chunk = connection.execute(select(chunks)).one()

        assert statement.pdf_regions_json == [
            {"page_index": 2, "bbox_2d": [1.0, 2.0, 3.0, 4.0]}
        ]
        assert statement.line_regions_json == [
            {
                "page_index": 2,
                "bbox_2d": [5.0, 6.0, 7.0, 8.0],
                "global_line_index": 11,
                "block_index": 9,
                "line_index": 10,
            }
        ]
        assert statement.proof_pdf_regions_json == [
            {"page_index": 3, "bbox_2d": [1.0, 2.0, 3.0, 4.0]}
        ]
        assert statement.proof_line_regions_json == [
            {"page_index": 3, "bbox_2d": None, "global_line_index": 7}
        ]
        assert chunk.pdf_regions_json == [
            {"page_index": 2, "bbox_2d": [1.0, 2.0, 3.0, 4.0]}
        ]
        assert chunk.line_regions_json == [
            {
                "page_index": 2,
                "bbox_2d": [5.0, 6.0, 7.0, 8.0],
                "global_line_index": 11,
                "block_index": 9,
                "line_index": 10,
            }
        ]


def test_generated_context_metadata_migration_backfills_human_message_fk(
    tmp_path: Path, monkeypatch
) -> None:
    with _migration_database(tmp_path, monkeypatch, "legacy-chat-context.sqlite3") as (
        _,
        config,
        engine,
    ):
        command.upgrade(config, "0022_drop_artifact_resolved_statements_json")

        project_id = uuid4()
        thread_id = uuid4()
        human_id = uuid4()
        linked_context_id = uuid4()
        orphan_context_id = uuid4()
        missing_human_id = uuid4()
        projects = sa.table(
            "projects",
            sa.column("id", sa.Uuid()),
            sa.column("name", sa.String()),
        )
        threads = sa.table(
            "chat_threads",
            sa.column("id", sa.Uuid()),
            sa.column("project_id", sa.Uuid()),
            sa.column("title", sa.String()),
            sa.column("metadata_json", sa.JSON()),
        )
        messages = sa.table(
            "chat_messages",
            sa.column("id", sa.Uuid()),
            sa.column("thread_id", sa.Uuid()),
            sa.column("role", sa.String()),
            sa.column("content", sa.Text()),
            sa.column("metadata_json", sa.JSON()),
            sa.column("turn_id", sa.Uuid()),
        )
        with engine.begin() as connection:
            connection.execute(
                projects.insert().values(
                    id=project_id,
                    name="Legacy project",
                )
            )
            connection.execute(
                threads.insert().values(
                    id=thread_id,
                    project_id=project_id,
                    title="Legacy thread",
                    metadata_json={},
                )
            )
            connection.execute(
                messages.insert(),
                [
                    {
                        "id": human_id,
                        "thread_id": thread_id,
                        "role": "human",
                        "content": "Human message",
                        "metadata_json": None,
                        "turn_id": None,
                    },
                    {
                        "id": linked_context_id,
                        "thread_id": thread_id,
                        "role": "context",
                        "content": "Linked context",
                        "metadata_json": {
                            "generated_context": True,
                            "context_event": "reading_position",
                            "human_message_id": str(human_id),
                        },
                        "turn_id": None,
                    },
                    {
                        "id": orphan_context_id,
                        "thread_id": thread_id,
                        "role": "context",
                        "content": "Orphan context",
                        "metadata_json": {
                            "generated_context": True,
                            "context_event": "reading_position",
                            "human_message_id": str(missing_human_id),
                        },
                        "turn_id": None,
                    },
                ],
            )

        command.upgrade(config, "0038_index_submitted_selection_chat_anchors")

        migrated_messages = sa.table(
            "chat_messages",
            sa.column("id", sa.Uuid()),
            sa.column("is_generated_context", sa.Boolean()),
            sa.column("context_event", sa.String()),
            sa.column("context_human_message_id", sa.Uuid()),
        )
        with engine.connect() as connection:
            rows = {
                row.id: row
                for row in connection.execute(
                    select(migrated_messages).where(
                        migrated_messages.c.id.in_(
                            [linked_context_id, orphan_context_id]
                        )
                    )
                )
            }

        linked_context = rows[linked_context_id]
        assert linked_context.is_generated_context is True
        assert linked_context.context_event == "reading_position"
        assert linked_context.context_human_message_id == human_id

        orphan_context = rows[orphan_context_id]
        assert orphan_context.is_generated_context is True
        assert orphan_context.context_event == "reading_position"
        assert orphan_context.context_human_message_id is None


def _migrated_canonical_context_metadata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    context_rows: list[dict[str, Any]],
    *,
    human_id: object | None = None,
) -> dict[object, dict[str, Any]]:
    with _migration_database(
        tmp_path, monkeypatch, "canonical-chat-context.sqlite3"
    ) as (_, config, engine):
        command.upgrade(config, "0030_add_statement_extraction_parts")

        project_id = uuid4()
        thread_id = uuid4()
        human_id = human_id or uuid4()
        projects = sa.table(
            "projects",
            sa.column("id", sa.Uuid()),
            sa.column("name", sa.String()),
        )
        threads = sa.table(
            "chat_threads",
            sa.column("id", sa.Uuid()),
            sa.column("project_id", sa.Uuid()),
            sa.column("title", sa.String()),
            sa.column("metadata_json", sa.JSON()),
        )
        messages = sa.table(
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
        )
        with engine.begin() as connection:
            connection.execute(
                projects.insert().values(id=project_id, name="Canonical project")
            )
            connection.execute(
                threads.insert().values(
                    id=thread_id,
                    project_id=project_id,
                    title="Canonical thread",
                    metadata_json={},
                )
            )
            connection.execute(
                messages.insert(),
                [
                    {
                        "id": human_id,
                        "thread_id": thread_id,
                        "role": "human",
                        "content": "Human message",
                        "metadata_json": {},
                        "turn_id": None,
                        "is_generated_context": False,
                        "context_event": None,
                        "context_human_message_id": None,
                    },
                    *[
                        {
                            "thread_id": thread_id,
                            "role": "context",
                            "content": "Context message",
                            "turn_id": None,
                            "is_generated_context": True,
                            "context_human_message_id": human_id,
                            **row,
                        }
                        for row in context_rows
                    ],
                ],
            )

        command.upgrade(config, "0038_index_submitted_selection_chat_anchors")

        migrated_messages = sa.table(
            "chat_messages",
            sa.column("id", sa.Uuid()),
            sa.column("metadata_json", sa.JSON()),
        )
        context_ids = [row["id"] for row in context_rows]
        with engine.connect() as connection:
            return {
                row.id: row.metadata_json
                for row in connection.execute(
                    select(migrated_messages).where(
                        migrated_messages.c.id.in_(context_ids)
                    )
                )
            }


def test_generated_context_project_document_metadata_canonicalization_migration(
    tmp_path: Path, monkeypatch
) -> None:
    human_id = uuid4()
    aggregate_context_id = uuid4()
    single_context_id = uuid4()
    malformed_project_context_id = uuid4()
    first_document_id = str(uuid4())
    second_document_id = str(uuid4())

    rows = _migrated_canonical_context_metadata(
        tmp_path,
        monkeypatch,
        [
            {
                "id": aggregate_context_id,
                "content": "Aggregate project documents",
                "metadata_json": {
                    "generated_context": True,
                    "context_event": "project_document_added",
                    "human_message_id": str(human_id),
                    "project_documents": [
                        {
                            "id": first_document_id,
                            "title": "First.pdf",
                            "status": "uploaded",
                        },
                        {
                            "id": second_document_id,
                            "title": "Second.pdf",
                            "status": "uploaded",
                            "is_current": False,
                        },
                    ],
                    "project_document_snapshots": [
                        {
                            "id": first_document_id,
                            "title": "First.pdf",
                            "status": "uploaded",
                        },
                        {
                            "id": second_document_id,
                            "title": "Second.pdf",
                            "status": "ocr_ready",
                            "checksum_sha256": None,
                            "ocr_markdown_sha256": "ocr",
                        },
                    ],
                },
                "context_event": "project_document_added",
            },
            {
                "id": single_context_id,
                "content": "Single project document",
                "metadata_json": {
                    "project_document": {
                        "id": first_document_id,
                        "title": "First.pdf",
                        "status": "indexed",
                    },
                    "project_document_snapshot": {
                        "id": first_document_id,
                        "title": "First.pdf",
                        "status": "indexed",
                        "checksum_sha256": "checksum",
                        "source_pdf_sha256": None,
                        "ocr_markdown_sha256": "ocr",
                        "ocr_blocks_sha256": "blocks",
                    },
                },
                "context_event": "project_document_changed",
            },
            {
                "id": malformed_project_context_id,
                "content": "Malformed project documents",
                "metadata_json": {
                    "project_documents": [
                        {"id": str(uuid4()), "status": "uploaded"},
                        {"id": str(uuid4()), "title": "Missing status.pdf"},
                        {
                            "id": str(uuid4()),
                            "title": "Bad status.pdf",
                            "status": False,
                        },
                        {
                            "id": str(uuid4()),
                            "title": "Missing snapshot title.pdf",
                            "status": "uploaded",
                        },
                        {
                            "id": str(uuid4()),
                            "title": "Missing snapshot status.pdf",
                            "status": "uploaded",
                        },
                        {
                            "id": str(uuid4()),
                            "title": "Bad digest.pdf",
                            "status": "uploaded",
                        },
                    ],
                    "project_document_snapshots": [
                        {
                            "id": str(uuid4()),
                            "title": "Missing item title.pdf",
                            "status": "uploaded",
                        },
                        {
                            "id": str(uuid4()),
                            "title": "Missing item status.pdf",
                            "status": "uploaded",
                        },
                        {
                            "id": str(uuid4()),
                            "title": "Bad item status.pdf",
                            "status": "uploaded",
                        },
                        {"id": str(uuid4()), "status": "uploaded"},
                        {
                            "id": str(uuid4()),
                            "title": "Missing snapshot status.pdf",
                        },
                        {
                            "id": str(uuid4()),
                            "title": "Bad digest.pdf",
                            "status": "uploaded",
                            "checksum_sha256": False,
                        },
                    ],
                },
                "context_event": "project_document_added",
            },
        ],
        human_id=human_id,
    )

    assert rows[aggregate_context_id] == {
        "project_document_events": [
            {
                "item": {
                    "id": first_document_id,
                    "title": "First.pdf",
                    "status": "no_ocr_markdown",
                    "is_current": False,
                },
                "snapshot": {
                    "id": first_document_id,
                    "title": "First.pdf",
                    "status": "uploaded",
                    "checksum_sha256": None,
                    "source_pdf_sha256": None,
                    "ocr_markdown_sha256": None,
                    "ocr_blocks_sha256": None,
                },
            },
            {
                "item": {
                    "id": second_document_id,
                    "title": "Second.pdf",
                    "status": "ocr_markdown_no_rag_chunks",
                    "is_current": False,
                },
                "snapshot": {
                    "id": second_document_id,
                    "title": "Second.pdf",
                    "status": "ocr_ready",
                    "checksum_sha256": None,
                    "source_pdf_sha256": None,
                    "ocr_markdown_sha256": "ocr",
                    "ocr_blocks_sha256": None,
                },
            },
        ]
    }
    assert {
        "generated_context",
        "context_event",
        "human_message_id",
    }.isdisjoint(rows[aggregate_context_id])

    assert rows[single_context_id] == {
        "project_document_events": [
            {
                "item": {
                    "id": first_document_id,
                    "title": "First.pdf",
                    "status": "fully_indexed",
                    "is_current": False,
                },
                "snapshot": {
                    "id": first_document_id,
                    "title": "First.pdf",
                    "status": "indexed",
                    "checksum_sha256": "checksum",
                    "source_pdf_sha256": None,
                    "ocr_markdown_sha256": "ocr",
                    "ocr_blocks_sha256": "blocks",
                },
            }
        ]
    }
    assert rows[malformed_project_context_id] == {"project_document_events": []}


def test_generated_context_selection_and_reading_metadata_canonicalization_migration(
    tmp_path: Path, monkeypatch
) -> None:
    human_id = uuid4()
    active_context_id = uuid4()
    valid_active_context_id = uuid4()
    reading_context_id = uuid4()
    reading_bool_page_context_id = uuid4()
    first_document_id = str(uuid4())

    rows = _migrated_canonical_context_metadata(
        tmp_path,
        monkeypatch,
        [
            {
                "id": active_context_id,
                "content": "Selection",
                "metadata_json": {
                    "generated_context": True,
                    "context_event": "active_selection",
                    "human_message_id": str(human_id),
                    "ignored": "removed",
                    "selection": {
                        "document_id": first_document_id,
                        "pages": [],
                        "text": "selected",
                        "statements": [
                            {
                                "statement_index": 1,
                                "name": "Theorem 1",
                                "references": [2],
                                "reference_names": ["Lemma 1"],
                                "coverage": 0.75,
                            }
                        ],
                        "selection_expansion": {
                            "original_offsets": {"start": 1, "end": 5},
                            "expanded_offsets": {"start": None, "end": 8},
                            "threshold": 0.5,
                            "expanded_statement_indices": [1, 2],
                            "expanded_statement_names": ["Theorem 1"],
                        },
                        "debug_metrics": {"selected_line_count": 2},
                    },
                },
                "context_event": "active_selection",
            },
            {
                "id": valid_active_context_id,
                "content": "Valid selection",
                "metadata_json": {
                    "generated_context": True,
                    "context_event": "active_selection",
                    "human_message_id": str(human_id),
                    "ignored": "removed",
                    "selection": {
                        "document_id": first_document_id,
                        "pages": [],
                        "text": "selected",
                        "statements": [
                            {
                                "statement_index": 1,
                                "name": "Theorem 1",
                                "references": [2],
                                "reference_names": ["Lemma 1"],
                                "coverage": 0.75,
                            }
                        ],
                        "selection_expansion": {
                            "original_offsets": {"start": 1, "end": 5},
                            "expanded_offsets": {"start": 0, "end": 8},
                            "threshold": 0.5,
                            "expanded_statement_indices": [1, 2],
                            "expanded_statement_names": ["Theorem 1"],
                        },
                        "debug_metrics": {"selected_line_count": 2},
                    },
                },
                "context_event": "active_selection",
            },
            {
                "id": reading_context_id,
                "content": "Reading position",
                "metadata_json": {
                    "reading_position": {
                        "current_pdf_name": 7,
                        "document_id": first_document_id,
                    },
                    "current_pdf_page": {
                        "document_id": first_document_id,
                        "page_index": 1,
                        "page_number": 2,
                        "markdown_start_line": False,
                        "mapping_method": "ocr",
                    },
                },
                "context_event": "reading_position",
            },
            {
                "id": reading_bool_page_context_id,
                "content": "Reading position bool page",
                "metadata_json": {
                    "reading_position": {
                        "current_pdf_name": "Bool.pdf",
                        "document_id": first_document_id,
                    },
                    "current_pdf_page": {
                        "document_id": first_document_id,
                        "page_index": True,
                        "page_number": 2,
                    },
                },
                "context_event": "reading_position",
            },
        ],
        human_id=human_id,
    )

    assert rows[active_context_id] == {}
    assert rows[valid_active_context_id] == {
        "selection": {
            "document_id": first_document_id,
            "pages": [],
            "text": "selected",
            "statements": [
                {
                    "statement_index": 1,
                    "name": "Theorem 1",
                    "references": [2],
                    "reference_names": ["Lemma 1"],
                    "coverage": 0.75,
                }
            ],
            "selection_expansion": {
                "original_offsets": {"start": 1, "end": 5},
                "expanded_offsets": {"start": 0, "end": 8},
                "threshold": 0.5,
                "expanded_statement_indices": [1, 2],
                "expanded_statement_names": ["Theorem 1"],
            },
            "debug_metrics": {"selected_line_count": 2},
        }
    }
    assert rows[reading_context_id] == {}
    assert rows[reading_bool_page_context_id] == {
        "reading_position": {
            "current_pdf_name": "Bool.pdf",
            "document_id": first_document_id,
        },
        "current_pdf_page": None,
    }


def test_generated_context_mentioned_statements_and_fallback_metadata_migration(
    tmp_path: Path, monkeypatch
) -> None:
    human_id = uuid4()
    mentioned_context_id = uuid4()
    mentioned_line_context_id = uuid4()
    unknown_context_id = uuid4()
    manual_context_id = uuid4()
    first_document_id = str(uuid4())

    rows = _migrated_canonical_context_metadata(
        tmp_path,
        monkeypatch,
        [
            {
                "id": mentioned_context_id,
                "content": "Mentioned statements",
                "metadata_json": {"mentioned_statements": "bad"},
                "context_event": "mentioned_statements",
            },
            {
                "id": mentioned_line_context_id,
                "content": "Mentioned statement lines",
                "metadata_json": {
                    "mentioned_statements": [
                        {
                            "document_id": first_document_id,
                            "document_title": "First.pdf",
                            "statement_index": 1,
                            "name": "Theorem 1",
                            "reference_names": ["Lemma 1"],
                            "used_by_names": [],
                            "markdown_start_line": 1,
                            "markdown_end_line": 2,
                            "proof_markdown_start_line": None,
                            "proof_markdown_end_line": None,
                        },
                        {
                            "document_id": first_document_id,
                            "document_title": "First.pdf",
                            "statement_index": 2,
                            "name": "Theorem 2",
                            "reference_names": [],
                            "used_by_names": [],
                            "markdown_start_line": False,
                            "markdown_end_line": 3,
                            "proof_markdown_start_line": None,
                            "proof_markdown_end_line": None,
                        },
                        {"name": "bad"},
                    ]
                },
                "context_event": "mentioned_statements",
            },
            {
                "id": unknown_context_id,
                "content": "Unknown generated context",
                "metadata_json": {
                    "generated_context": True,
                    "context_event": "unknown",
                    "human_message_id": str(human_id),
                    "note": "kept",
                },
                "context_event": "unknown",
            },
            {
                "id": manual_context_id,
                "content": "Manual context",
                "metadata_json": {
                    "generated_context": True,
                    "context_event": "active_selection",
                },
                "is_generated_context": False,
                "context_event": None,
                "context_human_message_id": None,
            },
        ],
        human_id=human_id,
    )

    assert rows[mentioned_context_id] == {"mentioned_statements": []}
    assert rows[mentioned_line_context_id] == {
        "mentioned_statements": [
            {
                "document_id": first_document_id,
                "document_title": "First.pdf",
                "statement_index": 1,
                "name": "Theorem 1",
                "reference_names": ["Lemma 1"],
                "used_by_names": [],
                "markdown_start_line": 1,
                "markdown_end_line": 2,
                "proof_markdown_start_line": None,
                "proof_markdown_end_line": None,
            }
        ]
    }
    assert rows[unknown_context_id] == {
        "generated_context": True,
        "context_event": "unknown",
        "human_message_id": str(human_id),
        "note": "kept",
    }
    assert rows[manual_context_id] == {
        "generated_context": True,
        "context_event": "active_selection",
    }


def test_artifact_source_hash_migration_clears_legacy_alignment_caches(
    tmp_path: Path, monkeypatch
) -> None:
    with _migration_database(
        tmp_path, monkeypatch, "legacy-alignment-caches.sqlite3"
    ) as (_, config, engine):
        command.upgrade(config, "0013_add_document_alignment_pages")

        document_id = uuid4()
        documents = _documents_table_before_content_type_drop()
        artifacts = sa.table(
            "document_artifacts",
            sa.column("document_id", sa.Uuid()),
            sa.column("selection_alignment_json", sa.JSON()),
        )
        alignment_pages = sa.table(
            "document_alignment_pages",
            sa.column("document_id", sa.Uuid()),
            sa.column("page_index", sa.Integer()),
            sa.column("alignment_version", sa.Integer()),
            sa.column("alignment_json", sa.JSON()),
        )
        with engine.begin() as connection:
            connection.execute(
                documents.insert().values(
                    id=document_id,
                    title="Legacy",
                    original_filename="legacy.pdf",
                    content_type="application/pdf",
                    file_size=1,
                    checksum_sha256="a" * 64,
                    status="aligned",
                )
            )
            connection.execute(
                artifacts.insert().values(
                    document_id=document_id,
                    selection_alignment_json={"legacy": "cache"},
                )
            )
            connection.execute(
                alignment_pages.insert().values(
                    document_id=document_id,
                    page_index=0,
                    alignment_version=1,
                    alignment_json={"legacy": "page-cache"},
                )
            )

        command.upgrade(config, "0014_add_artifact_source_hashes")

        with engine.connect() as connection:
            alignment_count = connection.execute(
                select(sa.func.count()).select_from(alignment_pages)
            ).scalar_one()
            artifact = connection.execute(select(artifacts)).one()

        assert alignment_count == 0
        assert artifact.selection_alignment_json is None


def test_document_chunks_search_text_migration_replaces_raw_text_gin_index() -> None:
    migration = _load_migration_module("0029_add_document_chunk_search_text.py")
    recorder = _AlembicOpRecorder()
    migration.op = recorder

    migration.upgrade()

    assert [operation[0] for operation in recorder.operations] == [
        "batch_add_column",
        "bind_execute",
        "batch_alter_column",
        "execute",
        "execute",
    ]
    add_column_operation = recorder.operations[0]
    assert add_column_operation[1] == "document_chunks"
    added_column = add_column_operation[2]
    assert added_column.name == "search_text"
    assert added_column.nullable is True

    alter_operation = recorder.operations[2]
    assert alter_operation == (
        "batch_alter_column",
        "document_chunks",
        "search_text",
        {"nullable": False},
    )

    create_sql = recorder.operations[3][1]
    _assert_concurrent_index_sql(
        create_sql,
        recorder.operations[4][1],
        index_name="ix_document_chunks_search_text_gin",
        table_name="document_chunks",
        expression_fragment="USING gin (to_tsvector('simple', search_text))",
        expected_drop_sql=(
            "DROP INDEX CONCURRENTLY IF EXISTS ix_document_chunks_text_search_gin"
        ),
    )
    assert "coalesce(search_text, text)" not in _compact_sql(create_sql)

    downgrade_recorder = _AlembicOpRecorder()
    migration.op = downgrade_recorder

    migration.downgrade()

    assert [operation[0] for operation in downgrade_recorder.operations] == [
        "execute",
        "execute",
        "batch_drop_column",
    ]
    _assert_concurrent_index_sql(
        downgrade_recorder.operations[0][1],
        downgrade_recorder.operations[1][1],
        index_name="ix_document_chunks_text_search_gin",
        table_name="document_chunks",
        expression_fragment="USING gin (to_tsvector('simple', text))",
        expected_drop_sql=(
            "DROP INDEX CONCURRENTLY IF EXISTS ix_document_chunks_search_text_gin"
        ),
    )
    assert downgrade_recorder.operations[2] == (
        "batch_drop_column",
        "document_chunks",
        "search_text",
    )


def test_rag_fts_english_migration_replaces_simple_search_index() -> None:
    migration = _load_migration_module("0055_use_english_rag_fts.py")
    recorder = _AlembicOpRecorder()
    migration.op = recorder

    migration.upgrade()

    assert [operation[0] for operation in recorder.operations] == [
        "bind_execute",
        "execute",
        "execute",
    ]
    _assert_concurrent_index_sql(
        recorder.operations[1][1],
        recorder.operations[2][1],
        index_name="ix_document_chunks_search_text_english_gin",
        table_name="document_chunks",
        expression_fragment="USING gin (to_tsvector('english', search_text))",
        expected_drop_sql=(
            "DROP INDEX CONCURRENTLY IF EXISTS ix_document_chunks_search_text_gin"
        ),
    )

    downgrade_recorder = _AlembicOpRecorder()
    migration.op = downgrade_recorder

    migration.downgrade()

    assert [operation[0] for operation in downgrade_recorder.operations] == [
        "execute",
        "execute",
    ]
    _assert_concurrent_index_sql(
        downgrade_recorder.operations[0][1],
        downgrade_recorder.operations[1][1],
        index_name="ix_document_chunks_search_text_gin",
        table_name="document_chunks",
        expression_fragment="USING gin (to_tsvector('simple', search_text))",
        expected_drop_sql=(
            "DROP INDEX CONCURRENTLY IF EXISTS "
            "ix_document_chunks_search_text_english_gin"
        ),
    )


def test_rag_fts_english_migration_backfills_frozen_normalization_idempotently(
    tmp_path: Path,
    monkeypatch,
) -> None:
    with _migration_database(tmp_path, monkeypatch, "rag-english-v1.sqlite3") as (
        _,
        config,
        engine,
    ):
        command.upgrade(config, "0054_repair_observability_cost")

        document_id = uuid4()
        documents = sa.table(
            "documents",
            sa.column("id", sa.Uuid()),
            sa.column("title", sa.String()),
            sa.column("original_filename", sa.String()),
            sa.column("file_size", sa.Integer()),
            sa.column("checksum_sha256", sa.String()),
            sa.column("status", sa.String()),
        )
        chunks = sa.table(
            "document_chunks",
            sa.column("id", sa.Uuid()),
            sa.column("document_id", sa.Uuid()),
            sa.column("chunk_id", sa.String()),
            sa.column("text", sa.Text()),
            sa.column("search_text", sa.Text()),
        )
        with engine.begin() as connection:
            connection.execute(
                documents.insert().values(
                    id=document_id,
                    title="Legacy normalization",
                    original_filename="legacy.pdf",
                    file_size=1,
                    checksum_sha256="a" * 64,
                    status="indexed",
                )
            )
            connection.execute(
                chunks.insert(),
                [
                    {
                        "id": uuid4(),
                        "document_id": document_id,
                        "chunk_id": "set",
                        "text": "The integers form a ring.",
                        "search_text": "the integer form a ring",
                    },
                    {
                        "id": uuid4(),
                        "document_id": document_id,
                        "chunk_id": "arrow",
                        "text": r"Compact groups map $x \rightarrow y$.",
                        "search_text": "compact groups map x to y",
                    },
                    {
                        "id": uuid4(),
                        "document_id": document_id,
                        "chunk_id": "nul",
                        "text": "A\x00B",
                        "search_text": "unexpected legacy value",
                    },
                ],
            )

        command.upgrade(config, "0055_use_english_rag_fts")

        def stored_search_text() -> list[tuple[str, str]]:
            with engine.connect() as connection:
                rows = connection.execute(
                    select(chunks.c.chunk_id, chunks.c.search_text).order_by(
                        chunks.c.chunk_id
                    )
                ).all()
            return [(row.chunk_id, row.search_text) for row in rows]

        expected = [
            ("arrow", "compact groups map x math_to y"),
            ("nul", "a b"),
            ("set", "the integer set_integer form a ring"),
        ]
        assert stored_search_text() == expected

        command.downgrade(config, "0054_repair_observability_cost")
        command.upgrade(config, "0055_use_english_rag_fts")

        assert stored_search_text() == expected


def test_rag_bm25_migration_has_ordered_upgrade_and_rollback_ddl() -> None:
    migration = _load_migration_module("0058_cut_over_rag_keyword_to_bm25.py")
    recorder = _AlembicOpRecorder()
    migration.op = recorder

    migration.upgrade()

    assert [_compact_sql(operation[1]) for operation in recorder.operations] == [
        "CREATE EXTENSION IF NOT EXISTS pg_textsearch",
        (
            "CREATE INDEX "
            "ix_document_chunks_search_text_english_bm25 ON document_chunks "
            "USING bm25 (search_text) WITH (text_config='english')"
        ),
        "DROP INDEX ix_document_chunks_search_text_english_gin",
    ]

    downgrade_recorder = _AlembicOpRecorder()
    migration.op = downgrade_recorder

    migration.downgrade()

    assert [
        _compact_sql(operation[1]) for operation in downgrade_recorder.operations
    ] == [
        (
            "CREATE INDEX "
            "ix_document_chunks_search_text_english_gin ON document_chunks "
            "USING gin (to_tsvector('english', search_text))"
        ),
        "DROP INDEX ix_document_chunks_search_text_english_bm25",
        "DROP EXTENSION pg_textsearch",
    ]


def test_rag_bm25_migration_fails_before_writing_when_extension_not_preloaded() -> None:
    migration = _load_migration_module("0058_cut_over_rag_keyword_to_bm25.py")
    recorder = _AlembicOpRecorder()
    recorder.bind.shared_preload_libraries = "vector, other_library"
    migration.op = recorder

    with pytest.raises(
        RuntimeError,
        match=r"requires pg_textsearch in shared_preload_libraries",
    ):
        migration.upgrade()

    assert recorder.operations == []


def test_document_chunks_search_text_migration_backfills_existing_chunks(
    tmp_path: Path, monkeypatch
) -> None:
    with _migration_database(tmp_path, monkeypatch, "legacy-search-text.sqlite3") as (
        _,
        config,
        engine,
    ):
        command.upgrade(config, "0028_add_document_processing_progress")

        document_id = uuid4()
        documents = _documents_table_before_content_type_drop()
        chunks = sa.table(
            "document_chunks",
            sa.column("id", sa.Uuid()),
            sa.column("document_id", sa.Uuid()),
            sa.column("chunk_id", sa.String()),
            sa.column("text", sa.Text()),
        )
        with engine.begin() as connection:
            connection.execute(
                documents.insert().values(
                    id=document_id,
                    title="Legacy",
                    original_filename="legacy.pdf",
                    content_type="application/pdf",
                    file_size=1,
                    checksum_sha256="a" * 64,
                    status="indexed",
                )
            )
            connection.execute(
                chunks.insert(),
                [
                    {
                        "id": uuid4(),
                        "document_id": document_id,
                        "chunk_id": "chunk_001",
                        "text": "The rendered inequality α ≤ beta appears here.",
                    },
                    {
                        "id": uuid4(),
                        "document_id": document_id,
                        "chunk_id": "chunk_002",
                        "text": "The integers form a ring.",
                    },
                ],
            )

        command.upgrade(config, "head")

        upgraded_chunks = sa.table(
            "document_chunks",
            sa.column("chunk_id", sa.String()),
            sa.column("search_text", sa.Text()),
        )
        with engine.connect() as connection:
            rows = connection.execute(
                select(upgraded_chunks).order_by(upgraded_chunks.c.chunk_id)
            ).all()

        assert [(row.chunk_id, row.search_text) for row in rows] == [
            ("chunk_001", "the rendered inequality alpha le beta appears here"),
            ("chunk_002", "the integer set_integer form a ring"),
        ]


def test_extraction_pipeline_config_fk_cascades_on_document_delete(
    tmp_path: Path,
    monkeypatch,
) -> None:
    with _migration_database(tmp_path, monkeypatch, "migration-cascade.sqlite3") as (
        _,
        config,
        engine,
    ):
        command.upgrade(config, "head")

        document_id = uuid4().hex
        config_id = uuid4().hex
        with engine.connect() as connection:
            connection.exec_driver_sql("PRAGMA foreign_keys=ON")
            assert connection.exec_driver_sql("PRAGMA foreign_keys").scalar_one() == 1
            connection.commit()

            with connection.begin():
                connection.execute(
                    text(
                        """
                        INSERT INTO documents (
                            id,
                            title,
                            original_filename,
                            file_size,
                            checksum_sha256,
                            pipeline_generation_id,
                            status,
                            created_at,
                            updated_at
                        )
                        VALUES (
                            :document_id,
                            'Cascade Doc',
                            'cascade.pdf',
                            10,
                            :checksum,
                            :pipeline_generation_id,
                            'uploaded',
                            :now,
                            :now
                        )
                        """
                    ),
                    {
                        "document_id": document_id,
                        "checksum": "a" * 64,
                        "pipeline_generation_id": uuid4().hex,
                        "now": "2026-06-08 12:00:00",
                    },
                )
                connection.execute(
                    text(
                        """
                        INSERT INTO extraction_pipeline_configs (
                            id,
                            document_id,
                            source,
                            api_key,
                            model,
                            provider,
                            base_url,
                            chunk_limit,
                            expires_at
                        )
                        VALUES (
                            :config_id,
                            :document_id,
                            'request',
                            'request-key',
                            'request-model',
                            'openrouter',
                            'https://request.test/v1',
                            10000,
                            :expires_at
                        )
                        """
                    ),
                    {
                        "config_id": config_id,
                        "document_id": document_id,
                        "expires_at": "2026-06-08 13:00:00",
                    },
                )

                connection.execute(
                    text("DELETE FROM documents WHERE id = :document_id"),
                    {"document_id": document_id},
                )
                remaining = connection.scalar(
                    text(
                        """
                        SELECT COUNT(*)
                        FROM extraction_pipeline_configs
                        WHERE id = :config_id
                        """
                    ),
                    {"config_id": config_id},
                )

        assert remaining == 0


def test_extraction_pipeline_config_fk_added_after_old_0034_shape(
    tmp_path: Path,
    monkeypatch,
) -> None:
    with _migration_database(
        tmp_path, monkeypatch, "migration-old-0034-cascade.sqlite3"
    ) as (database_path, config, engine):
        command.upgrade(config, "0033_add_llm_usage_observability_metadata")

        document_id = uuid4().hex
        valid_config_id = uuid4().hex
        orphan_config_id = uuid4().hex
        orphan_document_id = uuid4().hex
        with engine.begin() as connection:
            connection.execute(
                text(
                    """
                    CREATE TABLE extraction_pipeline_configs (
                        id CHAR(32) NOT NULL PRIMARY KEY,
                        document_id CHAR(32) NOT NULL,
                        source VARCHAR(32) NOT NULL,
                        api_key TEXT,
                        model VARCHAR(255) NOT NULL,
                        provider VARCHAR(128) NOT NULL,
                        base_url TEXT NOT NULL,
                        chunk_limit INTEGER NOT NULL,
                        reasoning_effort VARCHAR(32),
                        created_at DATETIME DEFAULT CURRENT_TIMESTAMP NOT NULL,
                        expires_at DATETIME NOT NULL,
                        consumed_at DATETIME
                    )
                    """
                )
            )
            connection.execute(
                text(
                    """
                    CREATE INDEX ix_extraction_pipeline_configs_document_id
                    ON extraction_pipeline_configs (document_id)
                    """
                )
            )
            connection.execute(
                text(
                    """
                    CREATE INDEX ix_extraction_pipeline_configs_expires_at
                    ON extraction_pipeline_configs (expires_at)
                    """
                )
            )
            connection.execute(
                text(
                    """
                    INSERT INTO documents (
                        id,
                        title,
                        original_filename,
                        content_type,
                        file_size,
                        checksum_sha256,
                        status,
                        created_at,
                        updated_at
                    )
                    VALUES (
                        :document_id,
                        'Old 0034 Doc',
                        'old-0034.pdf',
                        'application/pdf',
                        10,
                        :checksum,
                        'uploaded',
                        :now,
                        :now
                    )
                    """
                ),
                {
                    "document_id": document_id,
                    "checksum": "a" * 64,
                    "now": "2026-06-08 12:00:00",
                },
            )
            connection.execute(
                text(
                    """
                    INSERT INTO extraction_pipeline_configs (
                        id,
                        document_id,
                        source,
                        api_key,
                        model,
                        provider,
                        base_url,
                        chunk_limit,
                        expires_at
                    )
                    VALUES
                        (
                            :valid_config_id,
                            :document_id,
                            'request',
                            'request-key',
                            'request-model',
                            'openrouter',
                            'https://request.test/v1',
                            10000,
                            :expires_at
                        ),
                        (
                            :orphan_config_id,
                            :orphan_document_id,
                            'request',
                            'orphan-key',
                            'orphan-model',
                            'openrouter',
                            'https://orphan.test/v1',
                            10000,
                            :expires_at
                        )
                    """
                ),
                {
                    "valid_config_id": valid_config_id,
                    "document_id": document_id,
                    "orphan_config_id": orphan_config_id,
                    "orphan_document_id": orphan_document_id,
                    "expires_at": "2026-06-08 13:00:00",
                },
            )

        command.stamp(config, "0034_add_extraction_pipeline_configs")
        command.upgrade(config, "head")

        reopened_engine = create_engine(f"sqlite:///{database_path}")
        try:
            inspector = inspect(reopened_engine)
            extraction_config_foreign_keys = inspector.get_foreign_keys(
                "extraction_pipeline_configs"
            )
            assert any(
                foreign_key["referred_table"] == "documents"
                and foreign_key["constrained_columns"] == ["document_id"]
                and foreign_key["referred_columns"] == ["id"]
                and foreign_key["options"].get("ondelete") == "CASCADE"
                for foreign_key in extraction_config_foreign_keys
            )

            with reopened_engine.connect() as connection:
                connection.exec_driver_sql("PRAGMA foreign_keys=ON")
                connection.commit()

                with connection.begin():
                    remaining_ids = {
                        row[0]
                        for row in connection.execute(
                            text("SELECT id FROM extraction_pipeline_configs")
                        )
                    }
                    assert remaining_ids == {valid_config_id}

                    connection.execute(
                        text("DELETE FROM documents WHERE id = :document_id"),
                        {"document_id": document_id},
                    )
                    remaining_count = connection.scalar(
                        text("SELECT COUNT(*) FROM extraction_pipeline_configs")
                    )
        finally:
            reopened_engine.dispose()

        assert remaining_count == 0


def test_document_content_type_migration_drops_column(
    tmp_path: Path,
    monkeypatch,
) -> None:
    with _migration_database(
        tmp_path, monkeypatch, "migration-drop-document-content-type.sqlite3"
    ) as (_, config, engine):
        command.upgrade(config, "0035_harden_extraction_config_document_fk")

        assert "content_type" in {
            column["name"] for column in inspect(engine).get_columns("documents")
        }

        command.upgrade(config, "0036_drop_document_content_type")
        assert "content_type" not in {
            column["name"] for column in inspect(engine).get_columns("documents")
        }

        command.downgrade(config, "0035_harden_extraction_config_document_fk")
        assert "content_type" in {
            column["name"] for column in inspect(engine).get_columns("documents")
        }
