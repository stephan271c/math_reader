from __future__ import annotations

from pathlib import Path
from uuid import uuid4

from alembic import command
import pytest
from sqlalchemy import inspect, text

from tests.app.db.migration_test_support import migration_database


def test_statement_location_evidence_migration_is_nullable_and_reversible(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with migration_database(
        tmp_path,
        monkeypatch,
        "statement-location-evidence.sqlite3",
    ) as (_, config, engine):
        command.upgrade(config, "0045_harden_statement_identity")
        document_id = uuid4().hex
        statement_id = uuid4().hex
        with engine.begin() as connection:
            connection.execute(
                text(
                    """
                    INSERT INTO documents (
                        id, title, original_filename, file_size,
                        checksum_sha256, status
                    ) VALUES (
                        :document_id, 'Location migration', 'paper.pdf', 10,
                        :checksum, 'statements_ready'
                    )
                    """
                ),
                {"document_id": document_id, "checksum": "b" * 64},
            )
            connection.execute(
                text(
                    """
                    INSERT INTO document_statements (
                        id, document_id, statement_index, statement_type,
                        system_number, statement_text
                    ) VALUES (
                        :statement_id, :document_id, 0, 'Lemma', '1', 'Legacy.'
                    )
                    """
                ),
                {"statement_id": statement_id, "document_id": document_id},
            )

        command.upgrade(config, "0046_statement_location")
        columns = {
            column["name"]: column
            for column in inspect(engine).get_columns("document_statements")
        }
        assert columns["statement_location_json"]["nullable"] is True
        assert columns["proof_location_json"]["nullable"] is True
        with engine.connect() as connection:
            row = connection.execute(
                text(
                    """
                    SELECT statement_location_json, proof_location_json
                    FROM document_statements WHERE id = :statement_id
                    """
                ),
                {"statement_id": statement_id},
            ).one()
        assert row == (None, None)

        command.downgrade(config, "0045_harden_statement_identity")
        downgraded = {
            column["name"]
            for column in inspect(engine).get_columns("document_statements")
        }
        assert "statement_location_json" not in downgraded
        assert "proof_location_json" not in downgraded
