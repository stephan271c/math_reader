from __future__ import annotations

from pathlib import Path
from uuid import uuid4

from alembic import command
import pytest
from sqlalchemy import inspect, text
from sqlalchemy.exc import IntegrityError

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
        assert "statement_text_origin" not in {
            column["name"]
            for column in inspect(engine).get_columns("document_statements")
        }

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
            "created_at",
            "updated_at",
        } == columns
        foreign_keys = inspector.get_foreign_keys("arxiv_document_sources")
        assert len(foreign_keys) == 1
        assert foreign_keys[0]["referred_table"] == "documents"
        assert foreign_keys[0]["options"] == {"ondelete": "CASCADE"}
        statement_columns = {
            column["name"]: column
            for column in inspector.get_columns("document_statements")
        }
        assert {"statement_text_origin", "fidelity_json"}.issubset(statement_columns)
        assert statement_columns["statement_text_origin"]["nullable"] is False
        assert {
            constraint["name"]
            for constraint in inspector.get_check_constraints("document_statements")
        } >= {"ck_document_statements_text_origin"}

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
                        :document_id, '2012.34567', NULL,
                        '2012.34567v2', 2,
                        'https://arxiv.org/abs/2012.34567v2',
                        'https://arxiv.org/pdf/2012.34567v2.pdf',
                        'https://arxiv.org/e-print/2012.34567v2',
                        'unavailable', 'source_http_404'
                    )
                    """
                ),
                {"document_id": document_id},
            )
            connection.execute(
                text(
                    """
                    INSERT INTO document_statements (
                        id, document_id, statement_index, statement_type,
                        author_label, statement_text
                    ) VALUES (
                        :statement_id, :document_id, 0, 'Lemma', '1', 'Lemma 1.'
                    )
                    """
                ),
                {"statement_id": uuid4().hex, "document_id": document_id},
            )
            origin, fidelity = connection.execute(
                text(
                    """
                    SELECT statement_text_origin, fidelity_json
                    FROM document_statements
                    WHERE document_id = :document_id
                    """
                ),
                {"document_id": document_id},
            ).one()
            assert origin == "llm"
            assert fidelity is None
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
        assert {"statement_text_origin", "fidelity_json"}.isdisjoint(
            {
                column["name"]
                for column in inspect(engine).get_columns("document_statements")
            }
        )


def test_arxiv_source_invariant_migration_repairs_and_rejects_partial_payloads(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with migration_database(
        tmp_path,
        monkeypatch,
        "arxiv-source-invariant-migration.sqlite3",
    ) as (_, config, engine):
        command.upgrade(config, "0042_add_arxiv_document_sources")
        unavailable_document_id = uuid4().hex
        with engine.begin() as connection:
            connection.execute(
                text(
                    """
                    INSERT INTO documents (
                        id, title, original_filename, file_size,
                        checksum_sha256, status
                    ) VALUES (
                        :document_id, 'arXiv invariant', 'paper.pdf', 10,
                        :checksum, 'uploaded'
                    )
                    """
                ),
                {"document_id": unavailable_document_id, "checksum": "a" * 64},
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
                        'unavailable', 'source_http_404', :archive, 6,
                        'tex', :source_sha256
                    )
                    """
                ),
                {
                    "document_id": unavailable_document_id,
                    "archive": b"source",
                    "source_sha256": "b" * 64,
                },
            )

        command.upgrade(config, "0043_harden_arxiv_source_invariants")

        constraints = {
            constraint["name"]
            for constraint in inspect(engine).get_check_constraints(
                "arxiv_document_sources"
            )
        }
        assert "ck_arxiv_sources_complete_downloaded_payload" in constraints
        with engine.connect() as connection:
            repaired = connection.execute(
                text(
                    """
                    SELECT source_archive, source_size, source_magic_type, source_sha256
                    FROM arxiv_document_sources
                    WHERE document_id = :document_id
                    """
                ),
                {"document_id": unavailable_document_id},
            ).one()
        assert repaired == (None, None, None, None)

        downloaded_document_id = uuid4().hex
        with pytest.raises(IntegrityError):
            with engine.begin() as connection:
                connection.execute(
                    text(
                        """
                        INSERT INTO documents (
                            id, title, original_filename, file_size,
                            checksum_sha256, status
                        ) VALUES (
                            :document_id, 'arXiv invalid', 'paper.pdf', 10,
                            :checksum, 'uploaded'
                        )
                        """
                    ),
                    {"document_id": downloaded_document_id, "checksum": "c" * 64},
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
                            :document_id, '2012.34567', NULL,
                            '2012.34567v2', 2,
                            'https://arxiv.org/abs/2012.34567v2',
                            'https://arxiv.org/pdf/2012.34567v2.pdf',
                            'https://arxiv.org/e-print/2012.34567v2',
                            'downloaded', 'source_downloaded'
                        )
                        """
                    ),
                    {"document_id": downloaded_document_id},
                )
