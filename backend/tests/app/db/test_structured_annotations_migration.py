from __future__ import annotations

import json
from pathlib import Path
from uuid import uuid4

from alembic import command
import pytest
from sqlalchemy import inspect, text

from tests.app.db.migration_test_support import migration_database


def test_structured_annotations_migration_discards_unreleased_pdf_copies(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with migration_database(
        tmp_path,
        monkeypatch,
        "structured-annotations.sqlite3",
    ) as (_, config, engine):
        command.upgrade(config, "0065_chat_canonical_indexes")
        blob_document_id = uuid4().hex
        empty_document_id = uuid4().hex
        with engine.begin() as connection:
            for document_id, annotated_pdf, revision in (
                (blob_document_id, b"%PDF-1.4 annotated", 7),
                (empty_document_id, None, 3),
            ):
                connection.execute(
                    text(
                        "INSERT INTO document_artifacts "
                        "(document_id, annotated_pdf, annotation_revision, ocr_revision) "
                        "VALUES (:document_id, :annotated_pdf, :revision, 0)"
                    ),
                    {
                        "document_id": document_id,
                        "annotated_pdf": annotated_pdf,
                        "revision": revision,
                    },
                )

        command.upgrade(config, "0066_structured_annotations")

        columns = {
            column["name"]: column
            for column in inspect(engine).get_columns("document_artifacts")
        }
        assert "annotated_pdf" not in columns
        assert columns["annotations_json"]["nullable"] is False
        with engine.begin() as connection:
            rows = connection.execute(
                text(
                    "SELECT annotations_json, annotation_revision "
                    "FROM document_artifacts ORDER BY document_id"
                )
            ).all()
        assert len(rows) == 2
        for annotations_json, revision in rows:
            assert json.loads(annotations_json) == {
                "version": 1,
                "annotations": [],
                "deleted_annotation_ids": [],
            }
            assert revision == 0

        command.downgrade(config, "0065_chat_canonical_indexes")
        downgraded_columns = {
            column["name"]
            for column in inspect(engine).get_columns("document_artifacts")
        }
        assert "annotated_pdf" in downgraded_columns
        assert "annotations_json" not in downgraded_columns
