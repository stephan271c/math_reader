from __future__ import annotations

from pathlib import Path
from uuid import uuid4

from alembic import command
import pytest
from sqlalchemy import inspect, text
from sqlalchemy.exc import IntegrityError

from tests.app.db.migration_test_support import migration_database


def test_statement_identity_migration_backfills_and_hardens_columns(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with migration_database(
        tmp_path,
        monkeypatch,
        "statement-identity-migration.sqlite3",
    ) as (_, config, engine):
        command.upgrade(config, "0044_add_pdf_line_index_artifact")
        document_id = uuid4().hex
        recovered_statement_id = uuid4().hex
        indexed_statement_id = uuid4().hex
        generic_statement_id = uuid4().hex
        with engine.begin() as connection:
            connection.execute(
                text(
                    """
                    INSERT INTO documents (
                        id, title, original_filename, file_size,
                        checksum_sha256, status
                    ) VALUES (
                        :document_id, 'Identity migration', 'paper.pdf', 10,
                        :checksum, 'statements_ready'
                    )
                    """
                ),
                {"document_id": document_id, "checksum": "a" * 64},
            )
            connection.execute(
                text(
                    """
                    INSERT INTO document_statements (
                        id, document_id, statement_index, statement_type,
                        system_number, statement_text
                    ) VALUES
                        (:recovered_id, :document_id, 0, NULL, NULL, 'Recovered.'),
                        (:indexed_id, :document_id, 1, ' Theorem ', ' ', 'Indexed.'),
                        (:generic_id, :document_id, 2, NULL, NULL, 'Generic.')
                    """
                ),
                {
                    "recovered_id": recovered_statement_id,
                    "indexed_id": indexed_statement_id,
                    "generic_id": generic_statement_id,
                    "document_id": document_id,
                },
            )
            connection.execute(
                text(
                    """
                    INSERT INTO document_statement_labels (
                        document_statement_id, label_kind, normalized_type,
                        normalized_label, document_id
                    ) VALUES (
                        :statement_id, 'author_label', 'lemma', 'A', :document_id
                    )
                    """
                ),
                {
                    "statement_id": recovered_statement_id,
                    "document_id": document_id,
                },
            )

        command.upgrade(config, "0045_harden_statement_identity")

        columns = {
            column["name"]: column
            for column in inspect(engine).get_columns("document_statements")
        }
        assert columns["statement_type"]["nullable"] is False
        assert columns["system_number"]["nullable"] is False
        checks = {
            check["name"]
            for check in inspect(engine).get_check_constraints("document_statements")
        }
        assert {
            "ck_document_statements_statement_type_nonempty",
            "ck_document_statements_system_number_nonempty",
            "ck_doc_statements_markdown_offsets",
            "ck_doc_statements_markdown_lines",
            "ck_doc_statements_page_bounds",
            "ck_doc_statements_proof_markdown_offsets",
            "ck_doc_statements_proof_markdown_lines",
            "ck_doc_statements_proof_page_bounds",
        }.issubset(checks)
        with engine.connect() as connection:
            rows = connection.execute(
                text(
                    """
                    SELECT statement_index, statement_type, system_number
                    FROM document_statements
                    ORDER BY statement_index
                    """
                )
            ).all()
        assert rows == [
            (0, "lemma", "1"),
            (1, "Theorem", "2"),
            (2, "Statement", "3"),
        ]

        with pytest.raises(IntegrityError):
            with engine.begin() as connection:
                connection.execute(
                    text(
                        """
                        INSERT INTO document_statements (
                            id, document_id, statement_index, statement_type,
                            system_number, statement_text
                        ) VALUES (
                            :id, :document_id, 3, 'Lemma', '', 'Invalid.'
                        )
                        """
                    ),
                    {"id": uuid4().hex, "document_id": document_id},
                )

        with pytest.raises(IntegrityError):
            with engine.begin() as connection:
                connection.execute(
                    text(
                        """
                        INSERT INTO document_statements (
                            id, document_id, statement_index, statement_type,
                            system_number, statement_text,
                            markdown_start_offset, markdown_end_offset
                        ) VALUES (
                            :id, :document_id, 4, 'Lemma', '5', 'Invalid span.',
                            0, 10
                        )
                        """
                    ),
                    {"id": uuid4().hex, "document_id": document_id},
                )

        with pytest.raises(IntegrityError):
            with engine.begin() as connection:
                connection.execute(
                    text(
                        """
                        INSERT INTO document_statements (
                            id, document_id, statement_index, statement_type,
                            system_number, statement_text, page_start_index
                        ) VALUES (
                            :id, :document_id, 5, 'Lemma', '6',
                            'Invalid page bounds.', 0
                        )
                        """
                    ),
                    {"id": uuid4().hex, "document_id": document_id},
                )

        command.downgrade(config, "0044_add_pdf_line_index_artifact")
        downgraded_columns = {
            column["name"]: column
            for column in inspect(engine).get_columns("document_statements")
        }
        assert downgraded_columns["statement_type"]["nullable"] is True
        assert downgraded_columns["system_number"]["nullable"] is True
