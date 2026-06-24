from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType
from typing import Any
from uuid import uuid4

from alembic import command
from alembic.config import Config
import sqlalchemy as sa
from sqlalchemy import create_engine, inspect, select, text

from app.core.config import get_settings


def _load_migration_module(filename: str) -> ModuleType:
    path = Path("alembic/versions") / filename
    spec = importlib.util.spec_from_file_location(f"test_migration_{path.stem}", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _compact_sql(sql: object) -> str:
    return " ".join(str(sql).split())


class _EmptyResult:
    def all(self) -> list[Any]:
        return []


class _PostgresBind:
    def __init__(self, operations: list[tuple[str, Any]]) -> None:
        self.dialect = type("Dialect", (), {"name": "postgresql"})()
        self._operations = operations

    def execute(self, statement: Any) -> _EmptyResult:
        self._operations.append(("bind_execute", statement))
        return _EmptyResult()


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


def test_alembic_upgrade_creates_scaffold_tables(tmp_path: Path, monkeypatch) -> None:
    database_path = tmp_path / "migration.sqlite3"
    monkeypatch.setenv("SYNC_DATABASE_URL", f"sqlite:///{database_path}")
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{database_path}")
    get_settings.cache_clear()

    config = Config("alembic.ini")
    command.upgrade(config, "head")

    inspector = inspect(create_engine(f"sqlite:///{database_path}"))
    tables = set(inspector.get_table_names())
    assert {
        "projects",
        "documents",
        "project_documents",
        "document_artifacts",
        "document_chunks",
        "chat_threads",
        "chat_messages",
        "document_chat_anchors",
        "document_alignment_pages",
        "document_statements",
        "document_statement_labels",
        "observability_events",
        "llm_usage_events",
        "extraction_pipeline_configs",
    }.issubset(tables)
    extraction_config_columns = {
        column["name"]
        for column in inspector.get_columns("extraction_pipeline_configs")
    }
    assert {
        "id",
        "document_id",
        "source",
        "api_key",
        "model",
        "provider",
        "base_url",
        "chunk_limit",
        "reasoning_effort",
        "created_at",
        "expires_at",
        "consumed_at",
    }.issubset(extraction_config_columns)
    extraction_config_indexes = {
        index["name"] for index in inspector.get_indexes("extraction_pipeline_configs")
    }
    assert {
        "ix_extraction_pipeline_configs_document_id",
        "ix_extraction_pipeline_configs_expires_at",
    }.issubset(extraction_config_indexes)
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
    observability_columns = {
        column["name"] for column in inspector.get_columns("observability_events")
    }
    assert {
        "id",
        "created_at",
        "level",
        "event_type",
        "message",
        "request_id",
        "parent_request_id",
        "celery_task_id",
        "document_id",
        "project_id",
        "thread_id",
        "chat_message_id",
        "chat_turn_id",
        "pipeline_phase",
        "duration_ms",
        "payload_json",
    }.issubset(observability_columns)
    observability_indexes = {
        index["name"] for index in inspector.get_indexes("observability_events")
    }
    assert {
        "ix_observability_events_created_at",
        "ix_observability_events_event_type",
        "ix_observability_events_request_id",
        "ix_observability_events_document_id",
        "ix_observability_events_thread_id",
    }.issubset(observability_indexes)
    llm_usage_columns = {
        column["name"] for column in inspector.get_columns("llm_usage_events")
    }
    assert {
        "id",
        "created_at",
        "request_id",
        "parent_request_id",
        "llm_call_id",
        "operation",
        "provider",
        "model",
        "input_tokens",
        "cached_input_tokens",
        "output_tokens",
        "reasoning_tokens",
        "total_tokens",
        "cost_usd",
        "cost_source",
        "currency",
        "success",
        "raw_usage_json",
        "raw_response_metadata_json",
        "observability_metadata_json",
    }.issubset(llm_usage_columns)
    llm_usage_indexes = {
        index["name"] for index in inspector.get_indexes("llm_usage_events")
    }
    assert {
        "ix_llm_usage_events_created_at",
        "ix_llm_usage_events_request_id",
        "ix_llm_usage_events_llm_call_id",
        "ix_llm_usage_events_model_created_at",
    }.issubset(llm_usage_indexes)
    project_columns = {column["name"] for column in inspector.get_columns("projects")}
    assert "description" not in project_columns
    chat_thread_columns = {
        column["name"] for column in inspector.get_columns("chat_threads")
    }
    assert "document_ids_json" not in chat_thread_columns
    assert "metadata_json" in chat_thread_columns
    chat_message_columns = {
        column["name"] for column in inspector.get_columns("chat_messages")
    }
    assert "turn_id" in chat_message_columns
    assert {
        "is_generated_context",
        "context_event",
        "context_human_message_id",
    }.issubset(chat_message_columns)
    chat_message_indexes = {
        index["name"] for index in inspector.get_indexes("chat_messages")
    }
    assert "ix_chat_messages_turn_id" in chat_message_indexes
    assert {
        "ix_chat_messages_context_human",
        "ix_chat_messages_context_event",
    }.issubset(chat_message_indexes)
    artifact_columns = {
        column["name"] for column in inspector.get_columns("document_artifacts")
    }
    assert {
        "annotated_pdf",
        "annotated_pdf_sha256",
        "annotation_revision",
        "ocr_markdown_sha256",
        "ocr_blocks_sha256",
        "source_pdf_sha256",
    }.issubset(artifact_columns)
    assert {
        "selection_alignment_json",
        "statement_highlights_json",
        "artifact_version",
        "resolved_statements_json",
    }.isdisjoint(artifact_columns)
    document_columns = {column["name"] for column in inspector.get_columns("documents")}
    assert "processing_progress_json" in document_columns
    project_document_unique_constraints = {
        constraint["name"]
        for constraint in inspector.get_unique_constraints("project_documents")
    }
    assert "uq_project_document" not in project_document_unique_constraints
    chunk_indexes = {
        index["name"] for index in inspector.get_indexes("document_chunks")
    }
    assert "ix_document_chunks_document_id" not in chunk_indexes
    inspected_chunk_columns = inspector.get_columns("document_chunks")
    chunk_columns = {column["name"] for column in inspected_chunk_columns}
    assert {
        "markdown_start_offset",
        "markdown_end_offset",
        "markdown_start_line",
        "markdown_end_line",
        "page_start_index",
        "page_end_index",
        "page_indices_json",
        "pdf_regions_json",
        "line_regions_json",
        "statement_indices_json",
        "math_spans_json",
        "is_oversized",
        "source_ocr_markdown_sha256",
        "source_ocr_blocks_sha256",
        "source_pdf_sha256",
        "chunker_version",
        "chunker_config_json",
        "search_text",
    }.issubset(chunk_columns)
    search_text_column = next(
        column for column in inspected_chunk_columns if column["name"] == "search_text"
    )
    assert search_text_column["nullable"] is False
    assert "metadata_json" not in chunk_columns
    anchor_indexes = {
        index["name"] for index in inspector.get_indexes("document_chat_anchors")
    }
    assert {
        "ix_document_chat_anchors_document_id",
        "ix_document_chat_anchors_thread_id",
    }.issubset(anchor_indexes)
    anchor_columns = {
        column["name"] for column in inspector.get_columns("document_chat_anchors")
    }
    assert "project_id" not in anchor_columns
    alignment_page_columns = {
        column["name"] for column in inspector.get_columns("document_alignment_pages")
    }
    assert {
        "document_id",
        "page_index",
        "alignment_version",
        "alignment_json",
        "markdown_start_line",
        "markdown_end_line",
    }.issubset(alignment_page_columns)
    alignment_page_indexes = {
        index["name"] for index in inspector.get_indexes("document_alignment_pages")
    }
    assert {
        "ix_document_alignment_pages_document_id",
        "ix_document_alignment_pages_document_page",
    }.isdisjoint(alignment_page_indexes)
    statement_columns = {
        column["name"] for column in inspector.get_columns("document_statements")
    }
    assert {
        "document_id",
        "statement_index",
        "statement_text",
        "markdown_start_offset",
        "markdown_end_offset",
        "markdown_start_line",
        "markdown_end_line",
        "page_start_index",
        "page_end_index",
        "page_indices_json",
        "pdf_regions_json",
        "line_regions_json",
        "proof_markdown_start_offset",
        "proof_markdown_end_offset",
        "proof_markdown_start_line",
        "proof_markdown_end_line",
        "proof_page_start_index",
        "proof_page_end_index",
        "proof_page_indices_json",
        "proof_pdf_regions_json",
        "proof_line_regions_json",
        "equations",
        "references",
        "used_by",
        "source_resolved_statements_sha256",
    }.issubset(statement_columns)
    assert {
        "part_file",
        "part_statement_index",
        "source_chunk",
        "source_start_offset",
        "source_end_offset",
        "document_start_offset",
        "document_end_offset",
        "highlight_regions_json",
        "proof_source_start_offset",
        "proof_source_end_offset",
        "proof_document_start_offset",
        "proof_document_end_offset",
        "proof_highlight_regions_json",
        "equations_json",
        "references_json",
        "used_by_json",
        "programmatic_references_json",
        "reference_audit_json",
    }.isdisjoint(statement_columns)
    statement_indexes = {
        index["name"] for index in inspector.get_indexes("document_statements")
    }
    assert "ix_document_statements_markdown_offsets" in statement_indexes
    assert "ix_document_statements_document_offsets" not in statement_indexes
    assert {
        "ix_document_statements_document_id",
        "ix_document_statements_document_statement_index",
        "ix_document_statements_author_label",
        "ix_document_statements_system_number",
    }.isdisjoint(statement_indexes)
    statement_unique_constraints = {
        constraint["name"]
        for constraint in inspector.get_unique_constraints("document_statements")
    }
    assert (
        "uq_document_statements_document_statement_index"
        in statement_unique_constraints
    )
    label_columns = {
        column["name"] for column in inspector.get_columns("document_statement_labels")
    }
    assert {
        "document_statement_id",
        "document_id",
        "label_kind",
        "normalized_type",
        "normalized_label",
    }.issubset(label_columns)
    label_indexes = {
        index["name"] for index in inspector.get_indexes("document_statement_labels")
    }
    assert "ix_document_statement_labels_lookup" in label_indexes
    assert "ix_document_statement_labels_statement_id" not in label_indexes


def test_hnsw_inner_product_migration_uses_pgvector_ip_ops() -> None:
    migration = _load_migration_module("0006_add_hnsw_inner_product_index.py")
    recorder = _AlembicOpRecorder()
    migration.op = recorder

    migration.upgrade()

    assert len(recorder.operations) == 1
    assert recorder.operations[0][0] == "execute"
    create_sql = _compact_sql(recorder.operations[0][1])
    assert (
        "CREATE INDEX CONCURRENTLY ix_document_chunks_embedding_hnsw_ip" in create_sql
    )
    assert "ON document_chunks" in create_sql
    assert "USING hnsw (embedding vector_ip_ops)" in create_sql
    assert "WHERE embedding IS NOT NULL" in create_sql

    downgrade_recorder = _AlembicOpRecorder()
    migration.op = downgrade_recorder

    migration.downgrade()

    assert downgrade_recorder.operations == [
        (
            "execute",
            "DROP INDEX CONCURRENTLY IF EXISTS ix_document_chunks_embedding_hnsw_ip",
        )
    ]


def test_drop_artifact_resolved_statements_migration_backfills_statement_rows(
    tmp_path: Path, monkeypatch
) -> None:
    database_path = tmp_path / "legacy-statements.sqlite3"
    monkeypatch.setenv("SYNC_DATABASE_URL", f"sqlite:///{database_path}")
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{database_path}")
    get_settings.cache_clear()

    config = Config("alembic.ini")
    command.upgrade(config, "0021_remove_programmatic_reference_app_schema")

    engine = create_engine(f"sqlite:///{database_path}")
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
    documents = sa.table(
        "documents",
        sa.column("id", sa.Uuid()),
        sa.column("title", sa.String()),
        sa.column("original_filename", sa.String()),
        sa.column("content_type", sa.String()),
        sa.column("file_size", sa.Integer()),
        sa.column("checksum_sha256", sa.String()),
        sa.column("status", sa.String()),
    )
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
    database_path = tmp_path / "legacy-reference-pointers.sqlite3"
    monkeypatch.setenv("SYNC_DATABASE_URL", f"sqlite:///{database_path}")
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{database_path}")
    get_settings.cache_clear()

    config = Config("alembic.ini")
    command.upgrade(config, "0023_normalize_chat_generated_context_metadata")

    engine = create_engine(f"sqlite:///{database_path}")
    document_id = uuid4()
    documents = sa.table(
        "documents",
        sa.column("id", sa.Uuid()),
        sa.column("title", sa.String()),
        sa.column("original_filename", sa.String()),
        sa.column("content_type", sa.String()),
        sa.column("file_size", sa.Integer()),
        sa.column("checksum_sha256", sa.String()),
        sa.column("status", sa.String()),
    )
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
    database_path = tmp_path / "legacy-region-schema.sqlite3"
    monkeypatch.setenv("SYNC_DATABASE_URL", f"sqlite:///{database_path}")
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{database_path}")
    get_settings.cache_clear()

    config = Config("alembic.ini")
    command.upgrade(config, "0025_rename_statement_list_columns")

    engine = create_engine(f"sqlite:///{database_path}")
    document_id = uuid4()
    documents = sa.table(
        "documents",
        sa.column("id", sa.Uuid()),
        sa.column("title", sa.String()),
        sa.column("original_filename", sa.String()),
        sa.column("content_type", sa.String()),
        sa.column("file_size", sa.Integer()),
        sa.column("checksum_sha256", sa.String()),
        sa.column("status", sa.String()),
    )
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
                    {"page_index": 3, "global_line_index": 7, "source": "alignment"}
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
    database_path = tmp_path / "legacy-chat-context.sqlite3"
    monkeypatch.setenv("SYNC_DATABASE_URL", f"sqlite:///{database_path}")
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{database_path}")
    get_settings.cache_clear()

    config = Config("alembic.ini")
    command.upgrade(config, "0022_drop_artifact_resolved_statements_json")

    engine = create_engine(f"sqlite:///{database_path}")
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

    command.upgrade(config, "head")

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
                    migrated_messages.c.id.in_([linked_context_id, orphan_context_id])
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


def test_generated_context_metadata_canonicalization_migration(
    tmp_path: Path, monkeypatch
) -> None:
    database_path = tmp_path / "canonical-chat-context.sqlite3"
    monkeypatch.setenv("SYNC_DATABASE_URL", f"sqlite:///{database_path}")
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{database_path}")
    get_settings.cache_clear()

    config = Config("alembic.ini")
    command.upgrade(config, "0030_add_statement_extraction_parts")

    engine = create_engine(f"sqlite:///{database_path}")
    project_id = uuid4()
    thread_id = uuid4()
    human_id = uuid4()
    aggregate_context_id = uuid4()
    single_context_id = uuid4()
    malformed_project_context_id = uuid4()
    active_context_id = uuid4()
    valid_active_context_id = uuid4()
    reading_context_id = uuid4()
    reading_bool_page_context_id = uuid4()
    mentioned_context_id = uuid4()
    mentioned_line_context_id = uuid4()
    unknown_context_id = uuid4()
    manual_context_id = uuid4()
    first_document_id = str(uuid4())
    second_document_id = str(uuid4())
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
                {
                    "id": aggregate_context_id,
                    "thread_id": thread_id,
                    "role": "context",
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
                    "turn_id": None,
                    "is_generated_context": True,
                    "context_event": "project_document_added",
                    "context_human_message_id": human_id,
                },
                {
                    "id": single_context_id,
                    "thread_id": thread_id,
                    "role": "context",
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
                    "turn_id": None,
                    "is_generated_context": True,
                    "context_event": "project_document_changed",
                    "context_human_message_id": human_id,
                },
                {
                    "id": malformed_project_context_id,
                    "thread_id": thread_id,
                    "role": "context",
                    "content": "Malformed project documents",
                    "metadata_json": {
                        "project_documents": [
                            {
                                "id": str(uuid4()),
                                "status": "uploaded",
                            },
                            {
                                "id": str(uuid4()),
                                "title": "Missing status.pdf",
                            },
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
                            {
                                "id": str(uuid4()),
                                "status": "uploaded",
                            },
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
                    "turn_id": None,
                    "is_generated_context": True,
                    "context_event": "project_document_added",
                    "context_human_message_id": human_id,
                },
                {
                    "id": active_context_id,
                    "thread_id": thread_id,
                    "role": "context",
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
                    "turn_id": None,
                    "is_generated_context": True,
                    "context_event": "active_selection",
                    "context_human_message_id": human_id,
                },
                {
                    "id": valid_active_context_id,
                    "thread_id": thread_id,
                    "role": "context",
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
                    "turn_id": None,
                    "is_generated_context": True,
                    "context_event": "active_selection",
                    "context_human_message_id": human_id,
                },
                {
                    "id": reading_context_id,
                    "thread_id": thread_id,
                    "role": "context",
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
                    "turn_id": None,
                    "is_generated_context": True,
                    "context_event": "reading_position",
                    "context_human_message_id": human_id,
                },
                {
                    "id": reading_bool_page_context_id,
                    "thread_id": thread_id,
                    "role": "context",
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
                    "turn_id": None,
                    "is_generated_context": True,
                    "context_event": "reading_position",
                    "context_human_message_id": human_id,
                },
                {
                    "id": mentioned_context_id,
                    "thread_id": thread_id,
                    "role": "context",
                    "content": "Mentioned statements",
                    "metadata_json": {"mentioned_statements": "bad"},
                    "turn_id": None,
                    "is_generated_context": True,
                    "context_event": "mentioned_statements",
                    "context_human_message_id": human_id,
                },
                {
                    "id": mentioned_line_context_id,
                    "thread_id": thread_id,
                    "role": "context",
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
                    "turn_id": None,
                    "is_generated_context": True,
                    "context_event": "mentioned_statements",
                    "context_human_message_id": human_id,
                },
                {
                    "id": unknown_context_id,
                    "thread_id": thread_id,
                    "role": "context",
                    "content": "Unknown generated context",
                    "metadata_json": {
                        "generated_context": True,
                        "context_event": "unknown",
                        "human_message_id": str(human_id),
                        "note": "kept",
                    },
                    "turn_id": None,
                    "is_generated_context": True,
                    "context_event": "unknown",
                    "context_human_message_id": human_id,
                },
                {
                    "id": manual_context_id,
                    "thread_id": thread_id,
                    "role": "context",
                    "content": "Manual context",
                    "metadata_json": {
                        "generated_context": True,
                        "context_event": "active_selection",
                    },
                    "turn_id": None,
                    "is_generated_context": False,
                    "context_event": None,
                    "context_human_message_id": None,
                },
            ],
        )

    command.upgrade(config, "head")

    migrated_messages = sa.table(
        "chat_messages",
        sa.column("id", sa.Uuid()),
        sa.column("metadata_json", sa.JSON()),
    )
    with engine.connect() as connection:
        rows = {
            row.id: row.metadata_json
            for row in connection.execute(
                select(migrated_messages).where(
                    migrated_messages.c.id.in_(
                        [
                            aggregate_context_id,
                            single_context_id,
                            malformed_project_context_id,
                            active_context_id,
                            valid_active_context_id,
                            reading_context_id,
                            reading_bool_page_context_id,
                            mentioned_context_id,
                            mentioned_line_context_id,
                            unknown_context_id,
                            manual_context_id,
                        ]
                    )
                )
            )
        }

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
    assert "project_documents" not in rows[aggregate_context_id]
    assert "project_document_snapshots" not in rows[aggregate_context_id]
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
    database_path = tmp_path / "legacy-alignment-caches.sqlite3"
    monkeypatch.setenv("SYNC_DATABASE_URL", f"sqlite:///{database_path}")
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{database_path}")
    get_settings.cache_clear()

    config = Config("alembic.ini")
    command.upgrade(config, "0013_add_document_alignment_pages")

    engine = create_engine(f"sqlite:///{database_path}")
    document_id = uuid4()
    documents = sa.table(
        "documents",
        sa.column("id", sa.Uuid()),
        sa.column("title", sa.String()),
        sa.column("original_filename", sa.String()),
        sa.column("content_type", sa.String()),
        sa.column("file_size", sa.Integer()),
        sa.column("checksum_sha256", sa.String()),
        sa.column("status", sa.String()),
    )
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


def test_document_chunks_text_search_migration_uses_simple_gin_index() -> None:
    migration = _load_migration_module("0007_add_document_chunks_text_search_index.py")
    recorder = _AlembicOpRecorder()
    migration.op = recorder

    migration.upgrade()

    assert len(recorder.operations) == 1
    assert recorder.operations[0][0] == "execute"
    create_sql = _compact_sql(recorder.operations[0][1])
    assert "CREATE INDEX CONCURRENTLY ix_document_chunks_text_search_gin" in create_sql
    assert "ON document_chunks" in create_sql
    assert "USING gin (to_tsvector('simple', text))" in create_sql

    downgrade_recorder = _AlembicOpRecorder()
    migration.op = downgrade_recorder

    migration.downgrade()

    assert downgrade_recorder.operations == [
        (
            "execute",
            "DROP INDEX CONCURRENTLY IF EXISTS ix_document_chunks_text_search_gin",
        )
    ]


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

    create_sql = _compact_sql(recorder.operations[3][1])
    drop_sql = _compact_sql(recorder.operations[4][1])
    assert "CREATE INDEX CONCURRENTLY ix_document_chunks_search_text_gin" in create_sql
    assert "USING gin (to_tsvector('simple', search_text))" in create_sql
    assert "coalesce(search_text, text)" not in create_sql
    assert drop_sql == (
        "DROP INDEX CONCURRENTLY IF EXISTS ix_document_chunks_text_search_gin"
    )

    downgrade_recorder = _AlembicOpRecorder()
    migration.op = downgrade_recorder

    migration.downgrade()

    assert [operation[0] for operation in downgrade_recorder.operations] == [
        "execute",
        "execute",
        "batch_drop_column",
    ]
    recreate_sql = _compact_sql(downgrade_recorder.operations[0][1])
    drop_new_sql = _compact_sql(downgrade_recorder.operations[1][1])
    assert (
        "CREATE INDEX CONCURRENTLY ix_document_chunks_text_search_gin" in recreate_sql
    )
    assert "USING gin (to_tsvector('simple', text))" in recreate_sql
    assert drop_new_sql == (
        "DROP INDEX CONCURRENTLY IF EXISTS ix_document_chunks_search_text_gin"
    )
    assert downgrade_recorder.operations[2] == (
        "batch_drop_column",
        "document_chunks",
        "search_text",
    )


def test_document_chunks_search_text_migration_backfills_existing_chunks(
    tmp_path: Path, monkeypatch
) -> None:
    database_path = tmp_path / "legacy-search-text.sqlite3"
    monkeypatch.setenv("SYNC_DATABASE_URL", f"sqlite:///{database_path}")
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{database_path}")
    get_settings.cache_clear()

    config = Config("alembic.ini")
    command.upgrade(config, "0028_add_document_processing_progress")

    engine = create_engine(f"sqlite:///{database_path}")
    document_id = uuid4()
    documents = sa.table(
        "documents",
        sa.column("id", sa.Uuid()),
        sa.column("title", sa.String()),
        sa.column("original_filename", sa.String()),
        sa.column("content_type", sa.String()),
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
        ("chunk_002", "the integer form a ring"),
    ]


def test_extraction_pipeline_config_fk_cascades_on_document_delete(
    tmp_path: Path,
    monkeypatch,
) -> None:
    database_path = tmp_path / "migration-cascade.sqlite3"
    monkeypatch.setenv("SYNC_DATABASE_URL", f"sqlite:///{database_path}")
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{database_path}")
    get_settings.cache_clear()

    config = Config("alembic.ini")
    command.upgrade(config, "head")

    engine = create_engine(f"sqlite:///{database_path}")
    document_id = uuid4().hex
    config_id = uuid4().hex
    try:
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
    finally:
        engine.dispose()


def test_extraction_pipeline_config_fk_added_after_old_0034_shape(
    tmp_path: Path,
    monkeypatch,
) -> None:
    database_path = tmp_path / "migration-old-0034-cascade.sqlite3"
    monkeypatch.setenv("SYNC_DATABASE_URL", f"sqlite:///{database_path}")
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{database_path}")
    get_settings.cache_clear()

    config = Config("alembic.ini")
    command.upgrade(config, "0033_add_llm_usage_observability_metadata")

    engine = create_engine(f"sqlite:///{database_path}")
    document_id = uuid4().hex
    valid_config_id = uuid4().hex
    orphan_config_id = uuid4().hex
    orphan_document_id = uuid4().hex
    try:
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

        engine.dispose()

        engine = create_engine(f"sqlite:///{database_path}")
        inspector = inspect(engine)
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

        with engine.connect() as connection:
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

        assert remaining_count == 0
    finally:
        engine.dispose()


def test_document_content_type_migration_drops_column(
    tmp_path: Path,
    monkeypatch,
) -> None:
    database_path = tmp_path / "migration-drop-document-content-type.sqlite3"
    monkeypatch.setenv("SYNC_DATABASE_URL", f"sqlite:///{database_path}")
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{database_path}")
    get_settings.cache_clear()

    config = Config("alembic.ini")
    command.upgrade(config, "0035_harden_extraction_config_document_fk")

    engine = create_engine(f"sqlite:///{database_path}")
    try:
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
    finally:
        engine.dispose()
