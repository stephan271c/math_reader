from __future__ import annotations

import json
from pathlib import Path
from uuid import uuid4

from alembic import command
import pytest
from sqlalchemy import inspect, text

from tests.app.db.migration_test_support import migration_database


def test_statement_body_repair_cutover_invalidates_only_derived_index(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with migration_database(
        tmp_path,
        monkeypatch,
        "statement-body-repair-cutover.sqlite3",
    ) as (_, config, engine):
        command.upgrade(config, "0050_remove_context_sidecars")
        project_id = uuid4().hex
        document_id = uuid4().hex
        statement_id = uuid4().hex
        legacy_fidelity = {
            "outcome": "accepted",
            "reason_codes": ["tex_fidelity"],
            "tex_statement_id": "statement:0",
        }
        with engine.begin() as connection:
            connection.execute(
                text("INSERT INTO projects (id, name) VALUES (:id, 'Research')"),
                {"id": project_id},
            )
            connection.execute(
                text(
                    """
                    INSERT INTO documents (
                        id, title, original_filename, file_size,
                        checksum_sha256, status
                    ) VALUES (
                        :id, 'Paper', 'paper.pdf', 10, :checksum, 'statements_ready'
                    )
                    """
                ),
                {"id": document_id, "checksum": "a" * 64},
            )
            connection.execute(
                text(
                    """
                    INSERT INTO project_documents (project_id, document_id)
                    VALUES (:project_id, :document_id)
                    """
                ),
                {"project_id": project_id, "document_id": document_id},
            )
            connection.execute(
                text(
                    """
                    UPDATE documents
                    SET processing_progress_json = :progress
                    WHERE id = :document_id
                    """
                ),
                {
                    "document_id": document_id,
                    "progress": json.dumps({"stage": "indexing"}),
                },
            )
            connection.execute(
                text(
                    """
                    INSERT INTO document_artifacts (
                        document_id, ocr_markdown, ocr_blocks_json,
                        rag_manifest_json
                    ) VALUES (:document_id, 'Legacy TeX body.', '[]', :manifest)
                    """
                ),
                {
                    "document_id": document_id,
                    "manifest": json.dumps({"schema_version": 1}),
                },
            )
            connection.execute(
                text(
                    """
                    INSERT INTO document_chunks (
                        id, document_id, chunk_id, text, search_text
                    ) VALUES (
                        :id, :document_id, 'chunk-0', 'Legacy TeX body.',
                        'Legacy TeX body.'
                    )
                    """
                ),
                {"id": uuid4().hex, "document_id": document_id},
            )
            connection.execute(
                text(
                    """
                    INSERT INTO document_statements (
                        id, document_id, statement_index, statement_type,
                        system_number, statement_text, statement_text_origin,
                        fidelity_json
                    ) VALUES (
                        :id, :document_id, 0, 'Lemma', '1', 'Legacy TeX body.',
                        'tex', :fidelity
                    )
                    """
                ),
                {
                    "id": statement_id,
                    "document_id": document_id,
                    "fidelity": json.dumps(legacy_fidelity),
                },
            )
            connection.execute(
                text(
                    """
                    INSERT INTO document_statement_labels (
                        document_statement_id, label_kind, normalized_type,
                        normalized_label, document_id
                    ) VALUES (
                        :statement_id, 'system_number', 'lemma', '1', :document_id
                    )
                    """
                ),
                {"statement_id": statement_id, "document_id": document_id},
            )

        command.upgrade(config, "0051_statement_body_repair")

        statement_columns = {
            column["name"]
            for column in inspect(engine).get_columns("document_statements")
        }
        assert "body_repair_json" in statement_columns
        assert "fidelity_json" not in statement_columns
        with engine.connect() as connection:
            assert (
                connection.scalar(text("SELECT COUNT(*) FROM document_statements")) == 0
            )
            assert (
                connection.scalar(
                    text("SELECT COUNT(*) FROM document_statement_labels")
                )
                == 0
            )
            assert (
                connection.scalar(
                    text("SELECT COUNT(*) FROM projects WHERE id = :id"),
                    {"id": project_id},
                )
                == 1
            )
            document_state = connection.execute(
                text(
                    """
                    SELECT status, processing_progress_json
                    FROM documents WHERE id = :id
                    """
                ),
                {"id": document_id},
            ).one()
            assert document_state == ("ocr_ready", None)
            assert (
                connection.scalar(
                    text(
                        "SELECT rag_manifest_json FROM document_artifacts "
                        "WHERE document_id = :id"
                    ),
                    {"id": document_id},
                )
                is None
            )
            assert connection.scalar(text("SELECT COUNT(*) FROM document_chunks")) == 0
            assert (
                connection.scalar(
                    text("SELECT COUNT(*) FROM documents WHERE id = :id"),
                    {"id": document_id},
                )
                == 1
            )
            assert (
                connection.scalar(
                    text(
                        """
                    SELECT COUNT(*) FROM project_documents
                    WHERE project_id = :project_id AND document_id = :document_id
                    """
                    ),
                    {"project_id": project_id, "document_id": document_id},
                )
                == 1
            )

        with engine.begin() as connection:
            connection.execute(
                text(
                    """
                    INSERT INTO document_statements (
                        id, document_id, statement_index, statement_type,
                        system_number, statement_text, statement_text_origin
                    ) VALUES (
                        :id, :document_id, 0, 'Lemma', '1', 'Recovered.', 'tex'
                    )
                    """
                ),
                {"id": uuid4().hex, "document_id": document_id},
            )
            assert (
                connection.scalar(
                    text(
                        "SELECT COUNT(*) FROM document_statements "
                        "WHERE statement_text_origin = 'tex'"
                    )
                )
                == 1
            )
