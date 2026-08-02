from __future__ import annotations

from pathlib import Path
from uuid import UUID, uuid4

from alembic import command
import pytest
from sqlalchemy import inspect, text
from sqlalchemy.engine import Engine

from tests.app.db.migration_test_support import migration_database


def test_document_pipeline_generation_migration_backfills_distinct_generations(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with migration_database(
        tmp_path,
        monkeypatch,
        "migration-document-pipeline-generation.sqlite3",
    ) as (_, config, engine):
        command.upgrade(config, "0060_native_arxiv_source_magic")
        document_ids = _seed_documents(engine)
        columns_before = _column_names(engine)
        rows_before = _document_rows(engine, columns_before)

        command.upgrade(config, "0061_document_pipeline_generation")

        columns_after = _column_names(engine)
        assert columns_after == (*columns_before, "pipeline_generation_id")
        rows_after = _document_rows(engine, columns_before)
        assert rows_after == rows_before

        with engine.connect() as connection:
            generations = tuple(
                connection.execute(
                    text("SELECT id, pipeline_generation_id FROM documents ORDER BY id")
                )
            )
        assert tuple(row.id for row in generations) == tuple(sorted(document_ids))
        generation_ids = tuple(
            UUID(str(row.pipeline_generation_id)) for row in generations
        )
        assert len(set(generation_ids)) == len(document_ids)
        assert all(generation_id.version == 4 for generation_id in generation_ids)
        generation_column = next(
            column
            for column in inspect(engine).get_columns("documents")
            if column["name"] == "pipeline_generation_id"
        )
        assert generation_column["nullable"] is False

        command.downgrade(config, "0060_native_arxiv_source_magic")

        assert _column_names(engine) == columns_before
        assert _document_rows(engine, columns_before) == rows_before


def _seed_documents(engine: Engine) -> tuple[str, str]:
    document_ids = tuple(sorted((uuid4().hex, uuid4().hex)))
    with engine.begin() as connection:
        for index, document_id in enumerate(document_ids):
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
                        processing_progress_json,
                        created_at,
                        updated_at
                    ) VALUES (
                        :document_id,
                        :title,
                        :filename,
                        :file_size,
                        :checksum,
                        :status,
                        :progress,
                        :created_at,
                        :updated_at
                    )
                    """
                ),
                {
                    "document_id": document_id,
                    "title": f"Legacy document {index}",
                    "filename": f"legacy-{index}.pdf",
                    "file_size": 100 + index,
                    "checksum": str(index + 1) * 64,
                    "status": "statement_failed" if index else "ocr_ready",
                    "progress": '{"phase":"statement_extraction","completed":1}',
                    "created_at": f"2026-08-0{index + 1} 12:00:00",
                    "updated_at": f"2026-08-0{index + 1} 12:30:00",
                },
            )
    return document_ids


def _column_names(engine: Engine) -> tuple[str, ...]:
    return tuple(column["name"] for column in inspect(engine).get_columns("documents"))


def _document_rows(
    engine: Engine, columns: tuple[str, ...]
) -> tuple[tuple[object, ...], ...]:
    projection = ", ".join(columns)
    with engine.connect() as connection:
        return tuple(
            tuple(row)
            for row in connection.execute(
                text(f"SELECT {projection} FROM documents ORDER BY id")
            )
        )
