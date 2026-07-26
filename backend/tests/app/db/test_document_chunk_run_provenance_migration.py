from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import os
from pathlib import Path
from uuid import uuid4

from alembic import command
from alembic.config import Config
import pytest
import sqlalchemy as sa
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.engine import Engine, make_url

from app.core.config import get_settings
from tests.app.db.migration_test_support import migration_database


_DEFAULT_POSTGRES_TEST_DATABASE_URL = (
    "postgresql+asyncpg://postgres:postgres@localhost:5433/math_reader"
)
_REMOVED_PROVENANCE_COLUMNS = {
    "source_ocr_markdown_sha256",
    "source_ocr_blocks_sha256",
    "source_pdf_sha256",
    "chunker_version",
    "chunker_config_json",
}


def test_document_chunk_run_provenance_migration_preserves_chunk_rows(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with migration_database(
        tmp_path, monkeypatch, "migration-drop-chunk-run-provenance.sqlite3"
    ) as (_, config, engine):
        command.upgrade(config, "0039_collapse_current_pdf_context")
        chunk_id = _seed_representative_chunk(engine)

        command.upgrade(config, "head")

        _assert_chunk_survived_without_provenance(engine, chunk_id)


@pytest.mark.postgres
def test_document_chunk_run_provenance_migration_on_postgres(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _postgres_migration_database_or_skip(monkeypatch) as (config, engine):
        command.upgrade(config, "0039_collapse_current_pdf_context")
        chunk_id = _seed_representative_chunk(engine)

        command.upgrade(config, "head")

        _assert_chunk_survived_without_provenance(engine, chunk_id)


def _seed_representative_chunk(engine: Engine) -> str:
    document_id = uuid4().hex
    chunk_id = uuid4().hex
    with engine.begin() as connection:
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
                    'Chunk provenance migration',
                    'chunk.pdf',
                    10,
                    :checksum,
                    'indexed',
                    :now,
                    :now
                )
                """
            ),
            {
                "document_id": document_id,
                "checksum": "d" * 64,
                "now": "2026-07-18 12:00:00",
            },
        )
        connection.execute(
            text(
                """
                INSERT INTO document_chunks (
                    id,
                    document_id,
                    chunk_id,
                    text,
                    search_text,
                    is_oversized,
                    source_ocr_markdown_sha256,
                    source_ocr_blocks_sha256,
                    source_pdf_sha256,
                    chunker_version,
                    chunker_config_json,
                    created_at,
                    updated_at
                )
                VALUES (
                    :chunk_pk,
                    :document_id,
                    'chunk_001',
                    'Canonical chunk text.',
                    'canonical chunk text',
                    :is_oversized,
                    :markdown_hash,
                    :blocks_hash,
                    :pdf_hash,
                    '1',
                    '{"max_chars": 120, "min_chunk_chars": 0}',
                    :now,
                    :now
                )
                """
            ),
            {
                "chunk_pk": chunk_id,
                "document_id": document_id,
                "is_oversized": False,
                "markdown_hash": "a" * 64,
                "blocks_hash": "b" * 64,
                "pdf_hash": "c" * 64,
                "now": "2026-07-18 12:00:00",
            },
        )
    return chunk_id


def _assert_chunk_survived_without_provenance(engine: Engine, chunk_id: str) -> None:
    columns = {
        column["name"] for column in inspect(engine).get_columns("document_chunks")
    }
    assert _REMOVED_PROVENANCE_COLUMNS.isdisjoint(columns)
    with engine.connect() as connection:
        row = connection.execute(
            text(
                """
                SELECT chunk_id, text, search_text, is_oversized
                FROM document_chunks
                WHERE id = :chunk_pk
                """
            ),
            {"chunk_pk": chunk_id},
        ).one()

    assert tuple(row) == (
        "chunk_001",
        "Canonical chunk text.",
        "canonical chunk text",
        False,
    )


@contextmanager
def _postgres_migration_database_or_skip(
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[tuple[Config, Engine]]:
    configured_url = os.environ.get(
        "POSTGRES_TEST_DATABASE_URL",
        _DEFAULT_POSTGRES_TEST_DATABASE_URL,
    )
    admin_url = make_url(configured_url).set(drivername="postgresql+psycopg")
    admin_engine = create_engine(admin_url, connect_args={"connect_timeout": 1})
    database_name = f"math_reader_migration_test_{uuid4().hex}"
    quoted_database_name = admin_engine.dialect.identifier_preparer.quote(database_name)

    try:
        with admin_engine.connect().execution_options(
            isolation_level="AUTOCOMMIT"
        ) as connection:
            connection.execute(text("SELECT 1"))
            connection.execute(text(f"CREATE DATABASE {quoted_database_name}"))
    except Exception as exc:  # noqa: BLE001
        admin_engine.dispose()
        pytest.skip(f"Postgres test database is unavailable: {exc}")

    migration_url = admin_url.set(database=database_name)
    monkeypatch.setenv(
        "SYNC_DATABASE_URL",
        migration_url.render_as_string(hide_password=False),
    )
    get_settings.cache_clear()
    config = Config("alembic.ini")
    engine = create_engine(migration_url)
    try:
        _create_repository_width_alembic_version_table(engine)
        yield config, engine
    finally:
        engine.dispose()
        get_settings.cache_clear()
        try:
            with admin_engine.connect().execution_options(
                isolation_level="AUTOCOMMIT"
            ) as connection:
                connection.execute(text(f"DROP DATABASE {quoted_database_name}"))
        finally:
            admin_engine.dispose()


def _create_repository_width_alembic_version_table(engine: Engine) -> None:
    # This repository has historically used descriptive revision IDs longer than
    # Alembic's default VARCHAR(32). The isolated database is empty, so create its
    # version table at a width that accommodates the established revision scheme.
    metadata = sa.MetaData()
    sa.Table(
        "alembic_version",
        metadata,
        sa.Column("version_num", sa.String(length=255), nullable=False),
        sa.PrimaryKeyConstraint("version_num", name="alembic_version_pkc"),
    )
    metadata.create_all(engine)
