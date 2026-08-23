from __future__ import annotations

import json
from copy import deepcopy

from alembic.migration import MigrationContext
from alembic.operations import Operations
import pytest
import sqlalchemy as sa

from tests.app.db.migration_test_support import load_migration_module


def _legacy_preflight_connection():
    engine = sa.create_engine("sqlite://")
    connection = engine.connect()
    for ddl in (
        "CREATE TABLE documents ("
        "id TEXT PRIMARY KEY, pipeline_generation_id TEXT NOT NULL)",
        "CREATE TABLE document_statements ("
        "id TEXT PRIMARY KEY, document_id TEXT NOT NULL, "
        "statement_index INTEGER NOT NULL, markdown_start_offset INTEGER, "
        "markdown_end_offset INTEGER, proof_markdown_start_offset INTEGER, "
        "proof_markdown_end_offset INTEGER, proof_text TEXT, "
        "statement_location_json JSON, proof_location_json JSON, "
        '"references" JSON, used_by JSON)',
        "CREATE TABLE document_statement_labels ("
        "document_statement_id TEXT NOT NULL, document_id TEXT NOT NULL)",
        "CREATE TABLE document_artifacts ("
        "document_id TEXT PRIMARY KEY, ocr_markdown TEXT, ocr_revision INTEGER, "
        "pdf_line_index_json JSON, pdf_line_index_version INTEGER)",
        "CREATE TABLE document_alignment_pages ("
        "document_id TEXT NOT NULL, page_index INTEGER NOT NULL, "
        "alignment_version INTEGER NOT NULL, pipeline_generation_id TEXT NOT NULL, "
        "ocr_revision INTEGER NOT NULL, alignment_build_id TEXT, "
        "alignment_json JSON NOT NULL)",
    ):
        connection.exec_driver_sql(ddl)
    connection.execute(
        sa.text(
            "INSERT INTO documents (id, pipeline_generation_id) "
            "VALUES ('doc-1', 'generation-1')"
        )
    )
    connection.execute(
        sa.text(
            "INSERT INTO document_artifacts "
            "(document_id, ocr_markdown, ocr_revision, pdf_line_index_json, "
            "pdf_line_index_version) VALUES "
            "('doc-1', 'first second', 3, :line_index, 2)"
        ),
        {
            "line_index": json.dumps(
                {
                    "pages": [{"page_index": 0, "width": 100.0, "height": 100.0}],
                    "lines": [
                        {
                            "page_index": 0,
                            "block_index": 0,
                            "line_index": 0,
                            "global_line_index": 0,
                            "bbox_2d": [1.0, 2.0, 90.0, 20.0],
                            "text": "first second",
                        }
                    ],
                }
            )
        },
    )
    connection.execute(
        sa.text(
            "INSERT INTO document_alignment_pages "
            "(document_id, page_index, alignment_version, pipeline_generation_id, "
            "ocr_revision, alignment_build_id, alignment_json) "
            "VALUES ('doc-1', 0, 10, 'generation-1', 3, 'build-1', :alignment)"
        ),
        {
            "alignment": json.dumps(
                {
                    "version": 6,
                    "mappings": [
                        {
                            "markdown_start": 0,
                            "markdown_end": 12,
                            "global_pdf_line_index": 0,
                        }
                    ],
                }
            )
        },
    )
    connection.execute(
        sa.text(
            "INSERT INTO document_statements VALUES "
            "('s0', 'doc-1', 0, 0, 5, NULL, NULL, NULL, NULL, NULL, :refs0, :used0), "
            "('s1', 'doc-1', 1, 6, 12, NULL, NULL, NULL, NULL, NULL, :refs1, :used1)"
        ),
        {
            "refs0": json.dumps([1]),
            "used0": json.dumps([]),
            "refs1": json.dumps([]),
            "used1": json.dumps([0]),
        },
    )
    connection.execute(
        sa.text(
            "INSERT INTO document_statement_labels "
            "(document_statement_id, document_id) VALUES ('s0', 'doc-1')"
        )
    )
    return engine, connection


def _create_populated_legacy_schema(connection) -> None:
    connection.exec_driver_sql(
        "CREATE TABLE documents (id TEXT PRIMARY KEY, "
        "pipeline_generation_id TEXT NOT NULL)"
    )
    connection.exec_driver_sql(
        "CREATE TABLE document_artifacts (document_id TEXT PRIMARY KEY, "
        "ocr_markdown TEXT, ocr_revision INTEGER NOT NULL, "
        "pdf_line_index_json JSON, pdf_line_index_version INTEGER)"
    )
    connection.exec_driver_sql(
        "CREATE TABLE document_alignment_pages (document_id TEXT NOT NULL, "
        "page_index INTEGER NOT NULL, alignment_version INTEGER NOT NULL, "
        "pipeline_generation_id TEXT NOT NULL, ocr_revision INTEGER NOT NULL, "
        "alignment_build_id TEXT NOT NULL, alignment_json JSON NOT NULL, "
        "PRIMARY KEY (document_id, page_index))"
    )
    connection.exec_driver_sql(
        "CREATE TABLE document_statements ("
        "id TEXT PRIMARY KEY, document_id TEXT NOT NULL, statement_index INTEGER "
        "NOT NULL, statement_type TEXT NOT NULL, author_label TEXT, system_number "
        "TEXT NOT NULL, statement_text TEXT NOT NULL, proof_text TEXT, "
        "markdown_start_offset INTEGER, markdown_end_offset INTEGER, "
        "proof_markdown_start_offset INTEGER, proof_markdown_end_offset INTEGER, "
        "statement_text_origin TEXT NOT NULL, body_repair_json JSON, "
        "markdown_start_line INTEGER, markdown_end_line INTEGER, "
        "page_start_index INTEGER, page_end_index INTEGER, page_indices_json JSON, "
        "pdf_regions_json JSON, line_regions_json JSON, statement_location_json JSON, "
        "proof_markdown_start_line INTEGER, proof_markdown_end_line INTEGER, "
        "proof_page_start_index INTEGER, proof_page_end_index INTEGER, "
        "proof_page_indices_json JSON, proof_pdf_regions_json JSON, "
        "proof_line_regions_json JSON, proof_location_json JSON, equations JSON, "
        '"references" JSON, used_by JSON, created_at DATETIME NOT NULL, '
        "updated_at DATETIME NOT NULL, "
        "CONSTRAINT ck_document_statements_text_origin CHECK "
        "(statement_text_origin IN ('llm', 'ocr', 'tex')), "
        "CONSTRAINT ck_doc_statements_markdown_offsets CHECK (1), "
        "CONSTRAINT ck_doc_statements_markdown_lines CHECK (1), "
        "CONSTRAINT ck_doc_statements_page_bounds CHECK (1), "
        "CONSTRAINT ck_doc_statements_proof_markdown_offsets CHECK (1), "
        "CONSTRAINT ck_doc_statements_proof_markdown_lines CHECK (1), "
        "CONSTRAINT ck_doc_statements_proof_page_bounds CHECK (1), "
        "UNIQUE (document_id, statement_index))"
    )
    connection.exec_driver_sql(
        "CREATE TABLE document_statement_labels (document_statement_id TEXT NOT "
        "NULL, document_id TEXT NOT NULL, label_kind TEXT NOT NULL, "
        "normalized_type TEXT NOT NULL, normalized_label TEXT NOT NULL, "
        "created_at DATETIME NOT NULL, updated_at DATETIME NOT NULL, "
        "PRIMARY KEY (document_statement_id, label_kind))"
    )
    connection.exec_driver_sql(
        "CREATE INDEX ix_document_statement_labels_lookup ON "
        "document_statement_labels (document_id, normalized_type, normalized_label)"
    )
    connection.exec_driver_sql("INSERT INTO documents VALUES ('doc-1', 'generation-1')")
    line_index = json.dumps(
        {
            "pages": [{"page_index": 0, "width": 100.0, "height": 100.0}],
            "lines": [
                {
                    "page_index": 0,
                    "block_index": 0,
                    "line_index": 0,
                    "global_line_index": 0,
                    "bbox_2d": [1.0, 2.0, 90.0, 20.0],
                    "text": "first",
                }
            ],
        }
    )
    connection.execute(
        sa.text(
            "INSERT INTO document_artifacts VALUES "
            "('doc-1', 'first\nproof', 3, :line_index, 2)"
        ),
        {"line_index": line_index},
    )
    connection.execute(
        sa.text(
            "INSERT INTO document_alignment_pages VALUES "
            "('doc-1', 0, 10, 'generation-1', 3, 'build-1', :alignment)"
        ),
        {
            "alignment": json.dumps(
                {
                    "version": 6,
                    "mappings": [
                        {
                            "markdown_start": 0,
                            "markdown_end": 11,
                            "global_pdf_line_index": 0,
                        }
                    ],
                }
            )
        },
    )
    connection.exec_driver_sql(
        "INSERT INTO document_statements VALUES ("
        "'s0', 'doc-1', 0, 'Lemma', NULL, '1', 'first', 'proof', 0, 5, 6, 11, "
        "'llm', NULL, 1, 1, NULL, NULL, NULL, NULL, NULL, NULL, 2, 2, NULL, "
        "NULL, NULL, NULL, NULL, NULL, NULL, '[]', '[]', CURRENT_TIMESTAMP, "
        "CURRENT_TIMESTAMP)"
    )
    connection.exec_driver_sql(
        "INSERT INTO document_statement_labels VALUES "
        "('s0', 'doc-1', 'system_number', 'lemma', '1', CURRENT_TIMESTAMP, "
        "CURRENT_TIMESTAMP)"
    )


def test_compact_statement_index_accepts_only_matching_canonical_range() -> None:
    migration = load_migration_module("0087_compact_statement_index.py")
    payload = {
        "schema_version": "statement-location-v5",
        "text_locations": [
            {
                "source_kind": "statement",
                "role": "canonical",
                "span": {"start_offset": 3, "end_offset": 9},
            }
        ],
        "geometry_slices": [],
    }

    assert migration._accepted_range(3, 9, payload, source_kind="statement") == (3, 9)
    with pytest.raises(ValueError, match="candidates disagree"):
        migration._accepted_range(4, 9, payload, source_kind="statement")
    with pytest.raises(ValueError, match="range is required"):
        migration._accepted_range(
            None, None, None, source_kind="statement", required=True
        )


def test_compact_statement_index_rejects_guessed_or_duplicate_edges() -> None:
    migration = load_migration_module("0087_compact_statement_index.py")

    assert migration._integer_list([3, 1], field="references") == [3, 1]
    with pytest.raises(ValueError, match="duplicate"):
        migration._integer_list([3, 3], field="references")
    with pytest.raises(ValueError, match="list of statement indices"):
        migration._integer_list([True], field="references")


def test_compact_statement_index_alignment_preflight_requires_nonblank_coverage() -> (
    None
):
    migration = load_migration_module("0087_compact_statement_index.py")

    assert migration._range_is_alignment_covered(
        "first\n\nsecond", [(0, 5), (7, 13)], (0, 13)
    )
    assert not migration._range_is_alignment_covered(
        "first\n\nsecond", [(0, 5)], (0, 13)
    )
    assert not migration._range_is_alignment_covered(" \n", [], (0, 2))
    assert migration._range_is_alignment_covered(" \n", [(0, 1)], (0, 2))


@pytest.mark.parametrize(
    ("section", "field", "value"),
    [
        ("pages", "width", "wide"),
        ("pages", "height", True),
        ("lines", "block_index", None),
        ("lines", "line_index", -1),
        ("lines", "text", 7),
        ("lines", "norm", 7),
    ],
)
def test_compact_statement_index_preflight_rejects_malformed_canonical_pdf_fields(
    section: str,
    field: str,
    value: object,
) -> None:
    migration = load_migration_module("0087_compact_statement_index.py")
    engine, connection = _legacy_preflight_connection()
    payload = {
        "pages": [{"page_index": 0, "width": 100.0, "height": 100.0}],
        "lines": [
            {
                "page_index": 0,
                "block_index": 0,
                "line_index": 0,
                "global_line_index": 0,
                "bbox_2d": [1.0, 2.0, 90.0, 20.0],
                "text": "first second",
                "norm": "first second",
            }
        ],
    }
    corrupted = deepcopy(payload)
    corrupted[section][0][field] = value
    try:
        connection.execute(
            sa.text(
                "UPDATE document_artifacts SET pdf_line_index_json = :payload "
                "WHERE document_id = 'doc-1'"
            ).bindparams(sa.bindparam("payload", type_=sa.JSON())),
            {"payload": corrupted},
        )
        with pytest.raises(migration.StatementIndexMigrationPreflightError):
            migration._preflight(connection)
    finally:
        connection.close()
        engine.dispose()


def test_compact_statement_index_preflight_rejects_whitespace_without_geometry() -> (
    None
):
    migration = load_migration_module("0087_compact_statement_index.py")
    engine, connection = _legacy_preflight_connection()
    try:
        connection.execute(
            sa.text(
                "UPDATE document_artifacts SET ocr_markdown = :markdown "
                "WHERE document_id = 'doc-1'"
            ),
            {"markdown": " " * 12},
        )
        connection.execute(
            sa.text(
                "UPDATE document_alignment_pages SET alignment_json = :payload "
                "WHERE document_id = 'doc-1'"
            ).bindparams(sa.bindparam("payload", type_=sa.JSON())),
            {"payload": {"version": 6, "mappings": []}},
        )
        with pytest.raises(migration.StatementIndexMigrationPreflightError):
            migration._preflight(connection)
    finally:
        connection.close()
        engine.dispose()


def test_compact_statement_index_preflight_builds_ordered_edges() -> None:
    migration = load_migration_module("0087_compact_statement_index.py")
    engine, connection = _legacy_preflight_connection()
    try:
        assert migration._preflight(connection) == [
            {
                "source_statement_id": "s0",
                "target_statement_id": "s1",
                "ordinal": 0,
            }
        ]
    finally:
        connection.close()
        engine.dispose()


def test_compact_statement_index_populated_upgrade_downgrades_with_line_backfill(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    migration = load_migration_module("0087_compact_statement_index.py")
    engine = sa.create_engine("sqlite://")
    with engine.connect() as connection:
        _create_populated_legacy_schema(connection)
        connection.commit()
        monkeypatch.setattr(
            migration,
            "op",
            Operations(MigrationContext.configure(connection)),
        )

        migration.upgrade()
        migration.downgrade()

        row = (
            connection.execute(
                sa.text(
                    "SELECT markdown_start_line, markdown_end_line, "
                    "proof_markdown_start_line, proof_markdown_end_line "
                    "FROM document_statements WHERE id = 's0'"
                )
            )
            .mappings()
            .one()
        )
        assert dict(row) == {
            "markdown_start_line": 1,
            "markdown_end_line": 1,
            "proof_markdown_start_line": 2,
            "proof_markdown_end_line": 2,
        }


@pytest.mark.parametrize(
    "corruption",
    [
        "UPDATE document_alignment_pages SET alignment_version = 9",
        "UPDATE document_alignment_pages SET pipeline_generation_id = 'stale'",
        "UPDATE document_alignment_pages SET ocr_revision = 2",
        "UPDATE document_alignment_pages SET alignment_build_id = NULL",
        "UPDATE document_alignment_pages SET page_index = 1",
        "UPDATE document_alignment_pages SET alignment_json = "
        '\'{"version": 6, "mappings": []}\'',
        "UPDATE document_alignment_pages SET alignment_json = "
        '\'{"version": 6, "mappings": [{"markdown_start": 0, '
        '"markdown_end": 12, "global_pdf_line_index": null, '
        '"page_index": 0, "inferred_bbox": [4, 4, 1, 1]}]}\'',
    ],
)
def test_compact_statement_index_preflight_rejects_unservable_alignment(
    corruption: str,
) -> None:
    migration = load_migration_module("0087_compact_statement_index.py")
    engine, connection = _legacy_preflight_connection()
    try:
        connection.exec_driver_sql(corruption)
        with pytest.raises(migration.StatementIndexMigrationPreflightError):
            migration._preflight(connection)
    finally:
        connection.close()
        engine.dispose()


@pytest.mark.parametrize(
    "corruption",
    [
        "UPDATE document_statements SET used_by = '[99]' WHERE id = 's1'",
        "UPDATE document_statement_labels SET document_id = 'doc-2'",
    ],
)
def test_compact_statement_index_preflight_aborts_on_inconsistent_authority(
    corruption: str,
) -> None:
    migration = load_migration_module("0087_compact_statement_index.py")
    engine, connection = _legacy_preflight_connection()
    try:
        connection.exec_driver_sql(corruption)
        with pytest.raises(migration.StatementIndexMigrationPreflightError):
            migration._preflight(connection)
    finally:
        connection.close()
        engine.dispose()
