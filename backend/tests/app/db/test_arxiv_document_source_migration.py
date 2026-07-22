from __future__ import annotations

from pathlib import Path
from uuid import uuid4

from alembic import command
import pytest
from sqlalchemy import inspect, text

from tests.app.db.migration_test_support import migration_database


def test_arxiv_source_migration_upgrade_cascade_and_downgrade(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with migration_database(
        tmp_path,
        monkeypatch,
        "arxiv-document-source-migration.sqlite3",
    ) as (_, config, engine):
        command.upgrade(config, "0041_chat_context_snapshot_shapes")
        assert "arxiv_document_sources" not in inspect(engine).get_table_names()

        command.upgrade(config, "0042_add_arxiv_document_sources")
        inspector = inspect(engine)
        assert "arxiv_document_sources" in inspector.get_table_names()
        columns = {
            column["name"] for column in inspector.get_columns("arxiv_document_sources")
        }
        assert {
            "document_id",
            "base_id",
            "requested_version",
            "resolved_arxiv_id",
            "resolved_version",
            "abstract_url",
            "pdf_url",
            "source_url",
            "metadata_title",
            "license_uri",
            "source_fetch_status",
            "source_fetch_diagnostic",
            "source_archive",
            "source_size",
            "source_magic_type",
            "source_sha256",
            "tex_extraction_json",
            "tex_extraction_sha256",
            "tex_extractor_version",
            "aux_compilation_json",
            "aux_compilation_sha256",
            "aux_compiler_version",
            "reconciliation_json",
            "reconciliation_sha256",
            "matcher_version",
            "created_at",
            "updated_at",
        } == columns
        foreign_keys = inspector.get_foreign_keys("arxiv_document_sources")
        assert len(foreign_keys) == 1
        assert foreign_keys[0]["referred_table"] == "documents"
        assert foreign_keys[0]["options"] == {"ondelete": "CASCADE"}

        document_id = uuid4().hex
        with engine.begin() as connection:
            connection.execute(text("PRAGMA foreign_keys=ON"))
            connection.execute(
                text(
                    """
                    INSERT INTO documents (
                        id, title, original_filename, file_size,
                        checksum_sha256, status
                    ) VALUES (
                        :document_id, 'arXiv migration', 'paper.pdf', 10,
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
                        source_fetch_diagnostic
                    ) VALUES (
                        :document_id, '2012.40013', NULL,
                        '2012.40013v2', 2,
                        'https://arxiv.org/abs/2012.40013v2',
                        'https://arxiv.org/pdf/2012.40013v2.pdf',
                        'https://arxiv.org/e-print/2012.40013v2',
                        'unavailable', 'source_http_404'
                    )
                    """
                ),
                {"document_id": document_id},
            )
            connection.execute(
                text("DELETE FROM documents WHERE id = :document_id"),
                {"document_id": document_id},
            )
            remaining = connection.scalar(
                text("SELECT COUNT(*) FROM arxiv_document_sources")
            )
            assert remaining == 0

        command.downgrade(config, "0041_chat_context_snapshot_shapes")
        assert "arxiv_document_sources" not in inspect(engine).get_table_names()
