from __future__ import annotations

from alembic import command
from alembic.config import Config
from alembic.script import ScriptDirectory
from hashlib import sha256
import json
from langchain_core.messages import AIMessage
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from pathlib import Path
import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Connection, Engine

from app.db import models as _models  # noqa: F401
from app.core.config import get_settings
from app.db.base import Base
from app.db.schema_ownership import SHARED_SCHEMA_TABLES
from app.db.types import PRODUCTION_EMBEDDING_DIMENSIONS
import tests.app.db.production_schema_contract as schema_contract
from tests.app.db.production_schema_contract import (
    CatalogMismatch,
    DROPPED_INDEX_RATIONALE,
    EXPECTED_PRODUCTION_EXTENSIONS,
    JSON_CONTRACTS,
    REPORT_PATH,
    TEST_EXPECTED_SHARED_TABLES,
    TABLE_AUTHORITIES,
    TIMESTAMP_BEHAVIORS,
    capture_postgres_catalog,
    compare_catalog,
    load_manifest,
    render_report,
    with_unexpected_object,
)
from tests.postgres_support import isolated_postgres_migration_url


@pytest.mark.parametrize(
    ("section", "marker", "row"),
    (
        (
            "extensions",
            "unexpected_schema_extension",
            {"name": "unexpected_schema_extension"},
        ),
        (
            "tables",
            "unexpected_schema_residue",
            {
                "name": "unexpected_schema_residue",
                "kind": "ordinary_table",
                "persistence": "p",
                "reloptions": [],
            },
        ),
        (
            "views",
            "unexpected_schema_view",
            {
                "name": "unexpected_schema_view",
                "persistence": "p",
                "reloptions": [],
            },
        ),
        (
            "materialized_views",
            "unexpected_schema_materialized_view",
            {
                "name": "unexpected_schema_materialized_view",
                "persistence": "p",
                "reloptions": [],
            },
        ),
        (
            "sequences",
            "unexpected_schema_sequence",
            {
                "name": "unexpected_schema_sequence",
                "persistence": "p",
                "reloptions": [],
            },
        ),
        (
            "foreign_tables",
            "unexpected_schema_foreign_table",
            {
                "name": "unexpected_schema_foreign_table",
                "persistence": "p",
                "reloptions": [],
            },
        ),
        (
            "constraints",
            "unexpected_schema_residue_check",
            {
                "table": "chat_messages",
                "name": "unexpected_schema_residue_check",
                "kind": "c",
                "definition": "CHECK (length(content) > 0)",
                "deferrable": False,
                "deferred": False,
                "validated": True,
            },
        ),
        (
            "indexes",
            "ix_unexpected_schema_residue",
            {
                "table": "chat_messages",
                "name": "ix_unexpected_schema_residue",
                "unique": False,
                "primary": False,
                "valid": True,
                "ready": True,
                "method": "btree",
                "predicate": None,
                "reloptions": [],
                "nulls_not_distinct": False,
                "elements": [
                    {
                        "expression": "content",
                        "included": False,
                        "direction": "asc",
                        "nulls": "last",
                        "opclass": "pg_catalog.text_ops",
                        "collation": "pg_catalog.default",
                    }
                ],
            },
        ),
        (
            "functions",
            "unexpected_schema_residue_fn",
            {
                "name": "unexpected_schema_residue_fn",
                "identity_arguments": "",
                "definition": "CREATE FUNCTION unexpected_schema_residue_fn() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN RETURN NEW; END $$",
            },
        ),
        (
            "triggers",
            "unexpected_schema_residue_trigger",
            {
                "table": "chat_messages",
                "name": "unexpected_schema_residue_trigger",
                "definition": "CREATE TRIGGER unexpected_schema_residue_trigger BEFORE INSERT ON chat_messages FOR EACH ROW EXECUTE FUNCTION unexpected_schema_residue_fn()",
            },
        ),
    ),
)
def test_manifest_negative_fixture_rejects_each_unexpected_application_object(
    section: str,
    marker: str,
    row: dict[str, object],
) -> None:
    manifest = load_manifest()

    with pytest.raises(CatalogMismatch) as exc_info:
        compare_catalog(
            manifest,
            with_unexpected_object(manifest, section=section, row=row),
        )
    diagnostic = str(exc_info.value)
    assert f"{section}: unexpected" in diagnostic
    assert marker in diagnostic


def test_shared_table_allowlist_is_exact_and_checkpoint_prefix_is_not_magic() -> None:
    manifest = load_manifest()
    table_names = {table["name"] for table in manifest["tables"]}

    assert TEST_EXPECTED_SHARED_TABLES == SHARED_SCHEMA_TABLES
    assert table_names.isdisjoint(SHARED_SCHEMA_TABLES)
    unowned_name = "checkpoint_unowned_application_residue"
    assert unowned_name not in SHARED_SCHEMA_TABLES
    with pytest.raises(CatalogMismatch, match=unowned_name):
        compare_catalog(
            manifest,
            with_unexpected_object(
                manifest,
                section="tables",
                row={
                    "name": unowned_name,
                    "kind": "ordinary_table",
                    "persistence": "p",
                    "reloptions": [],
                },
            ),
        )


def test_production_extension_allowlist_is_exact() -> None:
    assert {row["name"] for row in load_manifest()["extensions"]} == (
        EXPECTED_PRODUCTION_EXTENSIONS
    )


def test_manifest_comparison_preserves_constraint_multiplicity() -> None:
    constraint = {
        "table": "example",
        "name": "example_unique",
        "kind": "u",
        "definition": "UNIQUE (value)",
        "deferrable": False,
        "deferred": False,
        "validated": True,
    }
    manifest = {"constraints": [constraint]}
    duplicated = with_unexpected_object(
        manifest,
        section="constraints",
        row=constraint,
    )

    with pytest.raises(CatalogMismatch) as exc_info:
        compare_catalog(manifest, duplicated)

    diagnostic = str(exc_info.value)
    assert "constraints: unexpected" in diagnostic
    assert constraint["name"] in diagnostic


@pytest.mark.parametrize(
    ("expected_definition", "actual_definition"),
    (
        ("CHECK (value = 'a  b')", "CHECK (value = 'a b')"),
        ('CHECK ("CaseSensitive" > 0)', "CHECK (CaseSensitive > 0)"),
    ),
)
def test_manifest_comparison_preserves_sql_literals_and_quoted_identifiers(
    expected_definition: str,
    actual_definition: str,
) -> None:
    assert schema_contract._normalize_sql(f"\r\n {expected_definition} \r\n") == (
        expected_definition
    )
    assert schema_contract._normalize_sql(actual_definition) == actual_definition

    row = {
        "table": "example",
        "name": "example_check",
        "kind": "c",
        "definition": expected_definition,
        "deferrable": False,
        "deferred": False,
        "validated": True,
    }
    expected = {"constraints": [row]}
    actual = {"constraints": [row | {"definition": actual_definition}]}

    with pytest.raises(CatalogMismatch, match="constraints"):
        compare_catalog(expected, actual)


@pytest.mark.parametrize(
    ("section", "field", "identity"),
    (
        (
            "tables",
            "persistence",
            {"name": "external_source_projection_stale"},
        ),
        (
            "columns",
            "collation",
            {"table": "external_source_documents", "name": "title"},
        ),
        (
            "indexes",
            "nulls_not_distinct",
            {
                "table": "document_chat_anchors",
                "name": "uq_document_chat_anchors_submitted_selection_message_index",
            },
        ),
    ),
)
def test_manifest_comparison_rejects_missing_semantic_catalog_fields(
    section: str,
    field: str,
    identity: dict[str, object],
) -> None:
    expected = load_manifest()
    actual = json.loads(json.dumps(expected))
    row = next(
        row
        for row in actual[section]
        if all(row[key] == value for key, value in identity.items())
    )
    row.pop(field)

    with pytest.raises(CatalogMismatch, match=section):
        compare_catalog(expected, actual)


@pytest.mark.parametrize(
    ("section", "field", "incorrect_value", "identity"),
    (
        (
            "tables",
            "persistence",
            "u",
            {"name": "external_source_projection_stale"},
        ),
        (
            "columns",
            "collation",
            "private_schema.incorrect_collation",
            {"table": "external_source_documents", "name": "title"},
        ),
        (
            "indexes",
            "nulls_not_distinct",
            True,
            {
                "table": "document_chat_anchors",
                "name": "uq_document_chat_anchors_submitted_selection_message_index",
            },
        ),
    ),
)
def test_manifest_comparison_rejects_incorrect_semantic_catalog_fields(
    section: str,
    field: str,
    incorrect_value: object,
    identity: dict[str, object],
) -> None:
    expected = load_manifest()
    actual = json.loads(json.dumps(expected))
    row = next(
        row
        for row in actual[section]
        if all(row[key] == value for key, value in identity.items())
    )
    row[field] = incorrect_value

    with pytest.raises(CatalogMismatch, match=section):
        compare_catalog(expected, actual)


def test_checked_manifest_rows_require_semantic_catalog_fields() -> None:
    manifest = load_manifest()

    for section in (
        "tables",
        "views",
        "materialized_views",
        "sequences",
        "foreign_tables",
    ):
        assert all("persistence" in row for row in manifest[section])
    assert all("collation" in row for row in manifest["columns"])
    assert all("nulls_not_distinct" in row for row in manifest["indexes"])


def test_manifest_mismatch_diagnostics_are_identity_and_count_only() -> None:
    private_expected = "private document text and provider model secret"
    private_actual = "different private prompt and credential"
    expected = {
        "functions": [
            {
                "name": "example_schema_function",
                "identity_arguments": "text",
                "definition": private_expected,
            }
        ]
    }
    actual = {
        "functions": [
            {
                "name": "example_schema_function",
                "identity_arguments": "text",
                "definition": private_actual,
            }
        ]
    }

    with pytest.raises(CatalogMismatch) as exc_info:
        compare_catalog(expected, actual)

    diagnostic = str(exc_info.value)
    assert "example_schema_function" in diagnostic
    assert "x1" in diagnostic
    assert private_expected not in diagnostic
    assert private_actual not in diagnostic


def test_manifest_annotations_exactly_cover_tables_json_and_timestamps() -> None:
    manifest = load_manifest()
    tables = {table["name"] for table in manifest["tables"]}
    json_columns = {
        f"{column['table']}.{column['name']}"
        for column in manifest["columns"]
        if column["type"] == "jsonb"
    }
    timestamp_columns = {
        f"{column['table']}.{column['name']}"
        for column in manifest["columns"]
        if column["type"] == "timestamp with time zone"
    }

    assert set(TABLE_AUTHORITIES) == tables
    assert set(JSON_CONTRACTS) == json_columns
    assert set(TIMESTAMP_BEHAVIORS) == timestamp_columns


def test_production_schema_report_is_generated_byte_for_byte() -> None:
    assert REPORT_PATH.read_text(encoding="utf-8") == render_report(load_manifest())


def test_production_schema_report_renders_new_semantic_properties() -> None:
    report = render_report(load_manifest())

    assert "- Persistence: `p`." in report
    assert "collate `pg_catalog.default`" in report
    assert "unique NULLS DISTINCT" in report


def test_physical_embedding_columns_are_fixed_at_1024_in_manifest() -> None:
    assert PRODUCTION_EMBEDDING_DIMENSIONS == 1024
    embedding_types = {
        (column["table"], column["type"])
        for column in load_manifest()["columns"]
        if column["name"] == "embedding"
    }
    assert embedding_types == {
        ("document_chunks", "vector(1024)"),
        ("external_source_search_chunks", "vector(1024)"),
    }


def test_removed_chat_storage_tokens_are_confined_to_frozen_migration_code() -> None:
    chat_source_root = Path(__file__).resolve().parents[3] / "app" / "chat"
    allowed_files = {
        "raw_pdf_text": set(),
        "source_offsets": set(),
        "sentence_indices": set(),
        "selection_expansion": set(),
        "duration_seconds": {"context/assistant_metadata.py"},
        "turn_context_json": set(),
        "project_document_snapshot_ledger": set(),
        # Immutable revisions 0050/0056 still import these exact thin aliases;
        # their implementation is isolated under app.migration_compat.
        "chat_selections_from_storage_v1": {"context/selection_types.py"},
        "TurnContextSnapshotV1": {"context/turn_context_snapshot.py"},
    }

    python_sources = tuple(chat_source_root.rglob("*.py"))
    for token, expected_paths in allowed_files.items():
        actual_paths = {
            str(path.relative_to(chat_source_root))
            for path in python_sources
            if token in path.read_text(encoding="utf-8")
        }
        assert actual_paths == expected_paths, token

    compatibility_source = (
        Path(__file__).resolve().parents[3]
        / "app"
        / "migration_compat"
        / "chat_context_v1.py"
    ).read_text(encoding="utf-8")
    assert "from app." not in compatibility_source
    assert "import app." not in compatibility_source
    assert "pydantic" not in compatibility_source


def test_dropped_fk_indexes_are_covered_by_unique_leading_keys() -> None:
    indexes = {index["name"]: index for index in load_manifest()["indexes"]}
    assert set(DROPPED_INDEX_RATIONALE).isdisjoint(indexes)
    for replacement in (
        "uq_external_source_chunk_key",
        "uq_external_source_nlab_alias",
    ):
        index = indexes[replacement]
        assert index["unique"] is True
        assert index["elements"][0]["expression"] == "document_id"


pytestmark = pytest.mark.postgres


@pytest.fixture
def production_migration_database(monkeypatch: pytest.MonkeyPatch):
    with isolated_postgres_migration_url() as url:
        rendered = url.render_as_string(hide_password=False)
        monkeypatch.setenv("SYNC_DATABASE_URL", rendered)
        monkeypatch.setenv(
            "DATABASE_URL",
            url.set(drivername="postgresql+asyncpg").render_as_string(
                hide_password=False
            ),
        )
        monkeypatch.setenv(
            "APP_EXTRACTION_LEGACY_HANDOFF_DISPOSITION",
            "drained",
        )
        get_settings.cache_clear()
        engine = create_engine(url)
        try:
            yield Config("alembic.ini"), engine
        finally:
            engine.dispose()
            get_settings.cache_clear()


def test_fresh_head_catalog_is_the_exact_manifest(
    production_migration_database,
) -> None:
    config, engine = production_migration_database
    command.upgrade(config, "head")
    with engine.connect() as connection:
        compare_catalog(load_manifest(), capture_postgres_catalog(connection))


def test_metadata_create_all_catalog_is_the_exact_manifest(
    production_migration_database,
) -> None:
    _config, engine = production_migration_database
    with engine.begin() as connection:
        connection.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        connection.execute(text("CREATE EXTENSION IF NOT EXISTS pg_textsearch"))
        Base.metadata.create_all(connection)
    with engine.connect() as connection:
        compare_catalog(load_manifest(), capture_postgres_catalog(connection))


def _install_representative_checkpoint_store(
    engine: Engine, ids: dict[str, str]
) -> None:
    checkpoint_url = engine.url.set(drivername="postgresql").render_as_string(
        hide_password=False
    )
    with PostgresSaver.from_conn_string(checkpoint_url) as checkpointer:
        checkpointer.setup()

    legacy_model_ref = {
        "schema_version": 2,
        "provider_id": "10000000-0000-4000-8000-000000000041",
        "model_id": "10000000-0000-4000-8000-000000000042",
        "remote_model_id": "fixture-model",
        "adapter_family": "openai_compatible",
        "compatibility_version": None,
        "reasoning_mode": None,
        "compatibility": {
            "adapter_family": "openai_compatible",
            "adapter_version": 2,
            "reasoning_effort": "medium",
            "thinking_mode": None,
            "preserve_thinking": False,
        },
    }
    checkpoint_snapshot = {
        "version": 3,
        "frozen_model_context": None,
        "selections": [],
        "project_documents_added": [],
        "project_documents_changed": [],
        "mentioned_statements": [],
        "emitted_reading_position": None,
        "last_announced_reading_position": None,
        "requested_model_route": legacy_model_ref,
    }
    serializer = JsonPlusSerializer()
    blob_type, blob = serializer.dumps_typed(
        [
            AIMessage(
                content="fixture",
                response_metadata={
                    "math_reader_model_execution_ref": legacy_model_ref,
                },
            ),
            checkpoint_snapshot,
        ]
    )
    thread_key = f"pdf_chat_agent_v2:{ids['thread_id']}"
    with engine.begin() as connection:
        connection.execute(
            text(
                "INSERT INTO checkpoints (thread_id, checkpoint_ns, checkpoint_id, "
                "type, checkpoint, metadata) VALUES "
                "(:thread_id, '', :checkpoint_id, 'json', '{}'::jsonb, '{}'::jsonb)"
            ),
            {"thread_id": thread_key, "checkpoint_id": ids["checkpoint_id"]},
        )
        connection.execute(
            text(
                "INSERT INTO checkpoint_blobs (thread_id, checkpoint_ns, channel, "
                "version, type, blob) VALUES "
                "(:thread_id, '', 'messages', '1', :type, :blob)"
            ),
            {"thread_id": thread_key, "type": blob_type, "blob": blob},
        )


def _artifact_values(markdown: str) -> dict[str, object]:
    bbox = [10, 10, 90, 20]
    canonical_line = {
        "page_index": 0,
        "block_index": 0,
        "line_index": 0,
        "global_line_index": 0,
        "bbox_2d": bbox,
        "text": markdown,
    }
    return {
        "markdown": markdown,
        "blocks": json.dumps(
            [
                [
                    {
                        "index": 0,
                        "label": "text",
                        "native_label": "paragraph",
                        "content": markdown,
                        "bbox_2d": bbox,
                        "polygon": [
                            [10, 10],
                            [90, 10],
                            [90, 20],
                            [10, 20],
                        ],
                    }
                ]
            ]
        ),
        "pdf_lines": json.dumps(
            {
                "pages": [{"page_index": 0, "width": 100.0, "height": 100.0}],
                "lines": [canonical_line],
            }
        ),
        "alignment": json.dumps(
            {
                "lines": [
                    {
                        **canonical_line,
                        "markdown_fragments": [
                            {"markdown_offsets": {"start": 0, "end": len(markdown)}}
                        ],
                    }
                ]
            }
        ),
        "pdf_regions": json.dumps([{"page_index": 0, "bbox_2d": bbox}]),
        "line_regions": json.dumps(
            [
                {
                    "page_index": 0,
                    "bbox_2d": bbox,
                    "global_line_index": 0,
                    "block_index": 0,
                    "line_index": 0,
                }
            ]
        ),
    }


def _seed_representative_0080_database(engine: Engine) -> dict[str, str]:
    ids = {
        "project_id": "10000000-0000-4000-8000-000000000001",
        "indexed_document_id": "10000000-0000-4000-8000-000000000002",
        "active_document_id": "10000000-0000-4000-8000-000000000003",
        "generation_id": "10000000-0000-4000-8000-000000000004",
        "active_generation_id": "10000000-0000-4000-8000-000000000005",
        "thread_id": "10000000-0000-4000-8000-000000000006",
        "turn_id": "10000000-0000-4000-8000-000000000007",
        "human_message_id": "10000000-0000-4000-8000-000000000008",
        "assistant_message_id": "10000000-0000-4000-8000-000000000009",
        "checkpoint_id": "fixture-checkpoint",
        "statement_id": "10000000-0000-4000-8000-000000000010",
        "target_statement_id": "10000000-0000-4000-8000-000000000011",
        "external_document_id": "10000000-0000-4000-8000-000000000012",
    }
    _install_representative_checkpoint_store(engine, ids)
    indexed_markdown = "Alpha. Beta."
    active_markdown = "Active source."
    indexed = _artifact_values(indexed_markdown)
    active = _artifact_values(active_markdown)
    vector = "[" + ",".join(["0"] * 1024) + "]"
    selection = {
        "document_id": ids["indexed_document_id"],
        "document_title": "Fixture",
        "text": "Alpha.",
        "pages": [
            {
                "page_index": 0,
                "rects": [{"x0": 10, "y0": 10, "x1": 90, "y1": 20}],
            }
        ],
    }
    with engine.begin() as connection:
        connection.execute(
            text("INSERT INTO projects (id, name) VALUES (:id, 'schema fixture')"),
            {"id": ids["project_id"]},
        )
        for document_id, generation_id, status, markdown in (
            (
                ids["indexed_document_id"],
                ids["generation_id"],
                "indexed",
                indexed_markdown,
            ),
            (
                ids["active_document_id"],
                ids["active_generation_id"],
                "statements_pending",
                active_markdown,
            ),
        ):
            connection.execute(
                text(
                    "INSERT INTO documents (id, title, original_filename, file_size, "
                    "checksum_sha256, status, pipeline_generation_id, "
                    "rag_indexing_state, rag_indexing_run_token, "
                    "rag_embedding_plan_key, processing_progress_json, "
                    "statement_extraction_config_reference_json) VALUES "
                    "(:id, 'Fixture', 'fixture.pdf', 1, :checksum, :status, "
                    ":generation_id, :rag_state, :run_token, :plan_key, "
                    "CAST(:progress AS jsonb), CAST(:config_ref AS jsonb))"
                ),
                {
                    "id": document_id,
                    "checksum": sha256(document_id.encode()).hexdigest(),
                    "status": status,
                    "generation_id": generation_id,
                    "rag_state": "completed" if status == "indexed" else None,
                    "run_token": generation_id if status == "indexed" else None,
                    "plan_key": "f" * 64 if status == "indexed" else None,
                    "progress": json.dumps(
                        {"phase": "statement_extraction", "completed": 1, "total": 2}
                    ),
                    "config_ref": json.dumps(
                        {
                            "provider_slug": "openai-compatible",
                            "remote_model_id": "fixture-model",
                            "reasoning_effort": "medium",
                            "chunk_limit": 100,
                        }
                    )
                    if status == "statements_pending"
                    else None,
                },
            )
            connection.execute(
                text(
                    "INSERT INTO project_documents (project_id, document_id) "
                    "VALUES (:project_id, :document_id)"
                ),
                {"project_id": ids["project_id"], "document_id": document_id},
            )
            artifact = indexed if status == "indexed" else active
            connection.execute(
                text(
                    "INSERT INTO document_artifacts (document_id, source_pdf, "
                    "ocr_markdown, ocr_blocks_json, annotation_revision, "
                    "pdf_line_index_json, pdf_line_index_version, ocr_revision, "
                    "annotations_json) VALUES (:document_id, :pdf, :markdown, "
                    "CAST(:blocks AS jsonb), 0, CAST(:pdf_lines AS jsonb), 2, 1, "
                    "CAST(:annotations AS jsonb))"
                ),
                {
                    "document_id": document_id,
                    "pdf": b"%PDF fixture",
                    "markdown": markdown,
                    "blocks": artifact["blocks"],
                    "pdf_lines": artifact["pdf_lines"],
                    "annotations": json.dumps(
                        {
                            "version": 1,
                            "annotations": [],
                            "deleted_annotation_ids": [],
                        }
                    ),
                },
            )
            connection.execute(
                text(
                    "INSERT INTO document_alignment_pages (document_id, page_index, "
                    "alignment_version, alignment_json, pipeline_generation_id, "
                    "pdf_line_count, mapped_line_count, markdown_start_offset, "
                    "markdown_end_offset, markdown_start_line, markdown_end_line, "
                    "confidence) VALUES (:document_id, 0, 9, "
                    "CAST(:alignment AS jsonb), :generation_id, 1, 1, 0, "
                    ":markdown_end, 1, 1, 'high')"
                ),
                {
                    "document_id": document_id,
                    "generation_id": generation_id,
                    "alignment": artifact["alignment"],
                    "markdown_end": len(markdown),
                },
            )

        connection.execute(
            text(
                "INSERT INTO chat_threads (id, project_id, title) "
                "VALUES (:id, :project_id, 'Fixture thread')"
            ),
            {"id": ids["thread_id"], "project_id": ids["project_id"]},
        )
        connection.execute(
            text(
                "INSERT INTO chat_messages (id, thread_id, role, content, "
                "metadata_json, turn_context_json, turn_id, canonical_index) VALUES "
                "(:id, :thread_id, 'human', 'fixture', CAST(:metadata AS jsonb), "
                "CAST(:context AS jsonb), :turn_id, 0)"
            ),
            {
                "id": ids["human_message_id"],
                "thread_id": ids["thread_id"],
                "turn_id": ids["turn_id"],
                "metadata": json.dumps({"selections": [selection]}),
                "context": json.dumps({"selections": [selection]}),
            },
        )
        connection.execute(
            text(
                "INSERT INTO chat_messages (id, thread_id, role, content, "
                "metadata_json, turn_id, canonical_index) VALUES "
                "(:id, :thread_id, 'ai', 'fixture', CAST(:metadata AS jsonb), "
                ":turn_id, 1)"
            ),
            {
                "id": ids["assistant_message_id"],
                "thread_id": ids["thread_id"],
                "turn_id": ids["turn_id"],
                "metadata": json.dumps(
                    {
                        "checkpoint_id": ids["checkpoint_id"],
                        "ui_parts": [
                            {"type": "text", "text": "fixture", "state": "done"}
                        ],
                    }
                ),
            },
        )
        connection.execute(
            text(
                "INSERT INTO document_chat_anchors (id, document_id, thread_id, "
                "message_id, selected_text, pages_json, source, selection_index) "
                "VALUES ('10000000-0000-4000-8000-000000000013', :document_id, "
                ":thread_id, :message_id, 'Alpha.', CAST(:pages AS jsonb), "
                "'submitted_selection', 0)"
            ),
            {
                "document_id": ids["indexed_document_id"],
                "thread_id": ids["thread_id"],
                "message_id": ids["human_message_id"],
                "pages": json.dumps(selection["pages"]),
            },
        )

        for statement_id, statement_index, start, end, references, used_by in (
            (ids["statement_id"], 0, 0, 6, [1], []),
            (ids["target_statement_id"], 1, 7, 12, [], [0]),
        ):
            connection.execute(
                text(
                    "INSERT INTO document_statements (id, document_id, "
                    "statement_index, statement_type, system_number, statement_text, "
                    "markdown_start_offset, markdown_end_offset, markdown_start_line, "
                    "markdown_end_line, page_start_index, page_end_index, "
                    "page_indices_json, pdf_regions_json, line_regions_json, "
                    '"references", used_by) VALUES (:id, :document_id, '
                    ":statement_index, 'theorem', :number, 'fixture', :start, :end, "
                    "1, 1, 0, 0, '[0]'::jsonb, CAST(:pdf_regions AS jsonb), "
                    "CAST(:line_regions AS jsonb), :references, :used_by)"
                ),
                {
                    "id": statement_id,
                    "document_id": ids["indexed_document_id"],
                    "statement_index": statement_index,
                    "number": str(statement_index + 1),
                    "start": start,
                    "end": end,
                    "pdf_regions": indexed["pdf_regions"],
                    "line_regions": indexed["line_regions"],
                    "references": references,
                    "used_by": used_by,
                },
            )
        connection.execute(
            text(
                "INSERT INTO document_statement_labels (document_statement_id, "
                "label_kind, normalized_type, normalized_label, document_id) VALUES "
                "(:statement_id, 'author', 'theorem', 'fixture', :document_id)"
            ),
            {
                "statement_id": ids["statement_id"],
                "document_id": ids["indexed_document_id"],
            },
        )
        connection.execute(
            text(
                "INSERT INTO document_chunks (id, document_id, chunk_id, text, "
                "source_offsets, embedding, markdown_start_offset, "
                "markdown_end_offset, markdown_start_line, markdown_end_line, "
                "page_start_index, page_end_index, page_indices_json, "
                "pdf_regions_json, line_regions_json, statement_indices_json, "
                "statement_part_memberships_json, search_text) VALUES "
                "('10000000-0000-4000-8000-000000000014', :document_id, "
                "'fixture', :markdown, CAST(:source AS jsonb), CAST(:embedding AS vector), "
                "0, :markdown_end, 1, 1, 0, 0, '[0]'::jsonb, "
                "CAST(:pdf_regions AS jsonb), CAST(:line_regions AS jsonb), "
                "'[0, 1]'::jsonb, CAST(:memberships AS jsonb), 'fixture')"
            ),
            {
                "document_id": ids["indexed_document_id"],
                "markdown": indexed_markdown,
                "source": json.dumps({"start": 0, "end": len(indexed_markdown)}),
                "embedding": vector,
                "markdown_end": len(indexed_markdown),
                "pdf_regions": indexed["pdf_regions"],
                "line_regions": indexed["line_regions"],
                "memberships": json.dumps(
                    [
                        {"statement_index": 0, "parts": ["statement"]},
                        {"statement_index": 1, "parts": ["statement"]},
                    ]
                ),
            },
        )

        source_archive = b"fixture source"
        exact_arxiv_id = "2012.40071v2"
        connection.execute(
            text(
                "INSERT INTO arxiv_document_sources (document_id, base_id, "
                "requested_version, resolved_arxiv_id, resolved_version, abstract_url, "
                "pdf_url, source_url, source_fetch_status, source_fetch_diagnostic, "
                "source_archive, source_size, source_magic_type, source_sha256) VALUES "
                "(:document_id, '2012.40071', 2, :exact_id, 2, :abstract_url, "
                ":pdf_url, :source_url, 'downloaded', 'source_downloaded', :archive, "
                ":source_size, 'tex', :source_sha256)"
            ),
            {
                "document_id": ids["active_document_id"],
                "exact_id": exact_arxiv_id,
                "abstract_url": f"https://arxiv.org/abs/{exact_arxiv_id}",
                "pdf_url": f"https://arxiv.org/pdf/{exact_arxiv_id}.pdf",
                "source_url": f"https://arxiv.org/e-print/{exact_arxiv_id}",
                "archive": source_archive,
                "source_size": len(source_archive),
                "source_sha256": sha256(source_archive).hexdigest(),
            },
        )
        connection.execute(
            text(
                "INSERT INTO document_statement_extraction_parts (document_id, "
                "run_key, chunk_id, source_start, source_end, payload_json) VALUES "
                "(:document_id, :run_key, 'fixture', 0, :source_end, "
                "'{\"response\": []}'::jsonb)"
            ),
            {
                "document_id": ids["active_document_id"],
                "run_key": "a" * 64,
                "source_end": len(active_markdown),
            },
        )

        external_markdown = "External fixture."
        connection.execute(
            text(
                "INSERT INTO external_source_documents (id, source, source_key, title, "
                "normalized_title, canonical_url, raw_source, markdown, public_id, "
                "content_hash, upstream_revision, parser_version, chunker_version, "
                "embedding_fingerprint) VALUES (:id, 'nlab', 'fixture', 'Fixture', "
                "'fixture', 'https://example.invalid/fixture', 'fixture', :markdown, "
                "'fixture-public-id', :content_hash, 'fixture-revision', "
                "'external-source-parser-v1', 'external-source-chunker-v1', :fingerprint)"
            ),
            {
                "id": ids["external_document_id"],
                "markdown": external_markdown,
                "content_hash": sha256(external_markdown.encode()).hexdigest(),
                "fingerprint": "e" * 64,
            },
        )
        connection.execute(
            text(
                "INSERT INTO external_source_sections (id, document_id, source, "
                "section_key, kind, heading_path, ordinal, start_offset, end_offset, "
                "content, linked_section_keys) VALUES "
                "('10000000-0000-4000-8000-000000000015', :document_id, 'nlab', "
                "'root', 'section', '{}', 0, 0, :end_offset, :content, '{}')"
            ),
            {
                "document_id": ids["external_document_id"],
                "end_offset": len(external_markdown),
                "content": external_markdown,
            },
        )
        reference = [
            {
                "source": "stacks",
                "article": "fixture-algebra.tex",
                "title": "Fixture",
                "section_key": "tag:Z001",
            }
        ]
        connection.execute(
            text(
                "INSERT INTO external_source_search_chunks (id, document_id, source, "
                "chunk_key, represented_section_keys, kind, heading_path, "
                "canonical_text, search_text, diagnostics, embedding, model_text, "
                "start_offset, end_offset, references_json) VALUES "
                "('10000000-0000-4000-8000-000000000016', :document_id, 'nlab', "
                "'fixture', '{root}', 'section', '{}', :content, 'fixture', '{}', "
                "CAST(:embedding AS vector), 'fixture', 0, :end_offset, "
                "CAST(:references AS jsonb))"
            ),
            {
                "document_id": ids["external_document_id"],
                "content": external_markdown,
                "embedding": vector,
                "end_offset": len(external_markdown),
                "references": json.dumps(reference),
            },
        )
        connection.execute(
            text(
                "INSERT INTO external_source_link_occurrences (id, document_id, "
                "source, ordinal, start_offset, end_offset, syntax, relation, "
                "raw_target, display_text, resolution_status, target_source, "
                "target_title, target_source_key, target_section_key) VALUES "
                "('10000000-0000-4000-8000-000000000017', :document_id, 'nlab', "
                "0, 0, 8, 'wiki', 'reference', 'fixture', 'fixture', 'resolved', "
                "'stacks', 'Fixture', 'fixture-algebra.tex', 'tag:Z001')"
            ),
            {"document_id": ids["external_document_id"]},
        )
        connection.execute(
            text(
                "UPDATE external_source_settings SET enabled = true, "
                "preference_version = preference_version + 1 WHERE source = 'nlab'"
            )
        )

        connection.execute(
            text(
                "INSERT INTO llm_provider_connections (provider_slug, "
                "base_url_override, api_key_ciphertext) VALUES "
                "('openai-compatible', 'https://example.invalid/v1', "
                "'fixture-ciphertext')"
            )
        )
        capability_hints = json.dumps({"schema_version": 1, "reasoning_control": None})
        connection.execute(
            text(
                "INSERT INTO llm_provider_models (provider_slug, remote_model_id, "
                "display_name, capability_hints, discovery_source) VALUES "
                "('openai-compatible', 'fixture-model', 'Fixture', "
                "CAST(:hints AS jsonb), 'manual'), "
                "('openai-compatible', 'fixture-current', 'Fixture current', "
                "CAST(:hints AS jsonb), 'remote')"
            ),
            {"hints": capability_hints},
        )
        connection.execute(
            text(
                "INSERT INTO llm_task_selections (task_kind, provider_slug, "
                "remote_model_id, reasoning_effort) VALUES "
                "('statement_extraction', 'openai-compatible', 'fixture-model', 'medium')"
            )
        )
    return ids


def _canonical_fixture_sha256(value: object) -> str:
    return sha256(
        json.dumps(
            value,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()


def _assert_representative_0080_facts(
    connection: Connection,
    ids: dict[str, str],
) -> None:
    active_markdown = "Active source."
    source_archive = b"fixture source"
    source_sha256 = sha256(source_archive).hexdigest()
    parameters: dict[str, object] = {
        **ids,
        "part_fingerprint": _canonical_fixture_sha256(
            {
                "schema_version": 1,
                "chunk_text": active_markdown,
                "source_start": 0,
                "source_end": len(active_markdown),
                "extraction_config_fingerprint": "a" * 64,
            }
        ),
        "tex_fingerprint": _canonical_fixture_sha256(
            {
                "source_magic_type": "tex",
                "source_sha256": source_sha256,
            }
        ),
        "source_archive": source_archive,
    }
    facts = (
        connection.execute(
            text(
                """
            SELECT
              EXISTS (
                SELECT 1 FROM projects p
                JOIN project_documents pd ON pd.project_id = p.id
                JOIN documents d ON d.id = pd.document_id
                WHERE p.id = :project_id
                GROUP BY p.id
                HAVING count(*) FILTER (
                  WHERE (
                    d.id = :indexed_document_id
                    AND d.pipeline_generation_id = :generation_id
                    AND d.status = 'indexed'
                  ) OR (
                    d.id = :active_document_id
                    AND d.pipeline_generation_id = :active_generation_id
                    AND d.status = 'statements_pending'
                  )
                ) = 2
              ) AS project_document_chain,
              EXISTS (
                SELECT 1 FROM document_artifacts a
                JOIN document_alignment_pages ap ON ap.document_id = a.document_id
                WHERE a.document_id = :indexed_document_id
                  AND a.ocr_markdown = 'Alpha. Beta.'
                  AND a.source_pdf = CAST('%PDF fixture' AS bytea)
                  AND a.ocr_revision = 1
                  AND ap.page_index = 0
                  AND ap.alignment_version = 10
                  AND ap.pipeline_generation_id = :generation_id
                  AND ap.ocr_revision = a.ocr_revision
                  AND jsonb_array_length(ap.alignment_json->'mappings') = 1
              ) AS indexed_artifact_alignment,
              EXISTS (
                SELECT 1 FROM document_artifacts a
                JOIN document_alignment_pages ap ON ap.document_id = a.document_id
                WHERE a.document_id = :active_document_id
                  AND a.ocr_markdown = 'Active source.'
                  AND a.ocr_revision = 1
                  AND ap.page_index = 0
                  AND ap.alignment_version = 10
                  AND ap.pipeline_generation_id = :active_generation_id
                  AND ap.ocr_revision = a.ocr_revision
                  AND jsonb_array_length(ap.alignment_json->'mappings') = 1
              ) AS active_artifact_alignment,
              EXISTS (
                SELECT 1 FROM chat_threads t
                JOIN chat_messages m ON m.thread_id = t.id
                JOIN chat_messages assistant ON assistant.thread_id = t.id
                JOIN checkpoints checkpoint
                  ON checkpoint.thread_id =
                    'pdf_chat_agent_v2:' || CAST(t.id AS text)
                WHERE t.id = :thread_id AND t.project_id = :project_id
                  AND m.id = :human_message_id
                  AND m.turn_id = :turn_id
                  AND m.canonical_index = 0
                  AND m.metadata_json->'selections'->0->>'document_id'
                      = CAST(:indexed_document_id AS text)
                  AND m.metadata_json->'selections'->0->>'selected_text' = 'Alpha.'
                  AND assistant.id = :assistant_message_id
                  AND assistant.turn_id = :turn_id
                  AND assistant.canonical_index = 1
                  AND assistant.content = ''
                  AND assistant.metadata_json->>'checkpoint_id' = :checkpoint_id
                  AND checkpoint.checkpoint_ns = ''
                  AND checkpoint.checkpoint_id = :checkpoint_id
              ) AS chat_checkpoint_context,
              EXISTS (
                SELECT 1 FROM document_chat_anchors
                WHERE thread_id = :thread_id
                  AND document_id = :indexed_document_id
                  AND message_id = :human_message_id
                  AND source = 'submitted_selection'
                  AND selection_index = 0
                  AND selected_text IS NULL
                  AND pages_json->0->>'page_index' = '0'
              ) AS submitted_anchor,
              EXISTS (
                SELECT 1 FROM document_statement_extraction_parts
                WHERE document_id = :active_document_id
                  AND pipeline_generation_id = :active_generation_id
                  AND chunk_id = 'fixture'
                  AND input_fingerprint = :part_fingerprint
                  AND normalized_result_json = '{"response": []}'::jsonb
              ) AS extraction_checkpoint,
              EXISTS (
                SELECT 1 FROM document_tex_source_checkpoints
                WHERE document_id = :active_document_id
                  AND pipeline_generation_id = :active_generation_id
                  AND input_fingerprint = :tex_fingerprint
                  AND source_archive = :source_archive
                  AND source_magic_type = 'tex'
              ) AS tex_checkpoint,
              EXISTS (
                SELECT 1 FROM arxiv_document_sources
                WHERE document_id = :active_document_id
                  AND arxiv_id = '2012.40071v2'
              ) AS arxiv_identity,
              EXISTS (
                SELECT 1 FROM document_statements first
                JOIN document_statements second
                  ON second.document_id = first.document_id
                 AND second.id = :target_statement_id
                JOIN document_statement_edges edge
                  ON edge.source_statement_id = first.id
                 AND edge.target_statement_id = second.id
                JOIN document_statement_labels label
                  ON label.document_statement_id = first.id
                WHERE first.id = :statement_id
                  AND first.document_id = :indexed_document_id
                  AND first.statement_index = 0
                  AND first.markdown_start_offset = 0
                  AND first.markdown_end_offset = 6
                  AND second.statement_index = 1
                  AND second.markdown_start_offset = 7
                  AND second.markdown_end_offset = 12
                  AND edge.ordinal = 0
                  AND label.label_kind = 'author'
                  AND label.normalized_type = 'theorem'
                  AND label.normalized_label = 'fixture'
              ) AS statement_graph,
              EXISTS (
                SELECT 1 FROM document_chunks
                WHERE document_id = :indexed_document_id
                  AND chunk_id = 'fixture'
                  AND markdown_start_offset = 0
                  AND markdown_end_offset = 12
                  AND statement_part_memberships_json =
                    '[{"parts": ["statement"], "statement_index": 0},
                      {"parts": ["statement"], "statement_index": 1}]'::jsonb
              ) AS rag_chunk,
              EXISTS (
                SELECT 1 FROM external_source_documents d
                JOIN external_source_sections s ON s.document_id = d.id
                JOIN external_source_search_chunks c ON c.document_id = d.id
                JOIN external_source_reference_edges e ON e.document_id = d.id
                WHERE d.id = :external_document_id
                  AND d.source = 'nlab' AND d.source_key = 'fixture'
                  AND s.section_key = 'root'
                  AND s.start_offset = 0 AND s.end_offset = 17
                  AND c.chunk_key = 'fixture'
                  AND c.represented_section_keys = ARRAY['root']::text[]
                  AND c.start_offset = 0 AND c.end_offset = 17
                  AND e.target_source = 'stacks'
                  AND e.target_source_key = 'fixture-algebra.tex'
                  AND e.target_section_key = 'tag:Z001'
              ) AS external_snapshot,
              EXISTS (
                SELECT 1 FROM external_source_settings settings
                JOIN external_source_sync_states state
                  ON state.source = settings.source
                WHERE settings.source = 'nlab'
                  AND settings.enabled
                  AND settings.preference_version > 1
                  AND state.upstream_commit IS NULL
                  AND state.reconciliation_incomplete
              ) AS external_source_state,
              EXISTS (
                SELECT 1 FROM llm_provider_connections
                WHERE provider_slug = 'openai-compatible'
                  AND base_url_override = 'https://example.invalid/v1'
                  AND api_key_ciphertext = 'fixture-ciphertext'
                  AND enabled
              ) AS provider_connection,
              EXISTS (
                SELECT 1 FROM llm_provider_models manual
                JOIN llm_provider_models remote
                  ON remote.provider_slug = manual.provider_slug
                WHERE manual.provider_slug = 'openai-compatible'
                  AND manual.remote_model_id = 'fixture-model'
                  AND manual.discovery_source = 'manual'
                  AND remote.remote_model_id = 'fixture-current'
                  AND remote.discovery_source = 'remote'
              ) AS model_catalog,
              EXISTS (
                SELECT 1 FROM llm_task_selections
                WHERE task_kind = 'statement_extraction'
                  AND provider_slug = 'openai-compatible'
                  AND remote_model_id = 'fixture-model'
                  AND reasoning_effort = 'medium'
              ) AS task_selection
            """
            ),
            parameters,
        )
        .mappings()
        .one()
    )
    assert dict(facts) == {name: True for name in facts}


def test_representative_0080_upgrade_catalog_is_the_exact_manifest(
    production_migration_database,
) -> None:
    config, engine = production_migration_database
    command.upgrade(config, "0080_chunk_part_membership")
    ids = _seed_representative_0080_database(engine)
    command.upgrade(config, "head")
    with engine.connect() as connection:
        compare_catalog(load_manifest(), capture_postgres_catalog(connection))
        _assert_representative_0080_facts(connection, ids)
        retained_counts = connection.execute(
            text(
                "SELECT "
                "(SELECT count(*) FROM projects WHERE id = :project_id), "
                "(SELECT count(*) FROM documents WHERE id IN "
                "(:indexed_document_id, :active_document_id)), "
                "(SELECT count(*) FROM project_documents WHERE project_id = :project_id), "
                "(SELECT count(*) FROM chat_messages WHERE thread_id = :thread_id), "
                "(SELECT count(*) FROM document_chat_anchors WHERE thread_id = :thread_id), "
                "(SELECT count(*) FROM document_alignment_pages WHERE document_id IN "
                "(:indexed_document_id, :active_document_id)), "
                "(SELECT count(*) FROM document_statement_extraction_parts "
                "WHERE document_id = :active_document_id), "
                "(SELECT count(*) FROM document_tex_source_checkpoints "
                "WHERE document_id = :active_document_id), "
                "(SELECT count(*) FROM arxiv_document_sources "
                "WHERE document_id = :active_document_id), "
                "(SELECT count(*) FROM document_statements "
                "WHERE document_id = :indexed_document_id), "
                "(SELECT count(*) FROM document_statement_edges), "
                "(SELECT count(*) FROM document_chunks "
                "WHERE document_id = :indexed_document_id), "
                "(SELECT count(*) FROM external_source_documents "
                "WHERE id = :external_document_id), "
                "(SELECT count(*) FROM external_source_sections "
                "WHERE document_id = :external_document_id), "
                "(SELECT count(*) FROM external_source_search_chunks "
                "WHERE document_id = :external_document_id), "
                "(SELECT count(*) FROM external_source_reference_edges "
                "WHERE document_id = :external_document_id), "
                "(SELECT count(*) FROM llm_provider_connections), "
                "(SELECT count(*) FROM llm_provider_models), "
                "(SELECT count(*) FROM llm_task_selections)"
            ),
            ids,
        ).one()
        assert retained_counts == (
            1,
            2,
            2,
            2,
            1,
            2,
            1,
            1,
            1,
            2,
            1,
            1,
            1,
            1,
            1,
            1,
            1,
            2,
            1,
        )
        message_facts = (
            connection.execute(
                text(
                    "SELECT role, content, metadata_json FROM chat_messages "
                    "WHERE thread_id = :thread_id ORDER BY canonical_index"
                ),
                ids,
            )
            .mappings()
            .all()
        )
        assert [row["role"] for row in message_facts] == ["human", "ai"]
        assert message_facts[0]["metadata_json"] is not None
        assert message_facts[1]["content"] == ""
        assert set(message_facts[1]["metadata_json"]) == {"checkpoint_id", "ui_parts"}

        checkpoint_row = connection.execute(
            text(
                "SELECT type, blob FROM checkpoint_blobs WHERE thread_id = :thread_id"
            ),
            {"thread_id": f"pdf_chat_agent_v2:{ids['thread_id']}"},
        ).one()
        decoded = JsonPlusSerializer().loads_typed(
            (checkpoint_row.type, bytes(checkpoint_row.blob))
        )
        assert isinstance(decoded, list) and len(decoded) == 2
        assert isinstance(decoded[0], AIMessage)
        model_ref = decoded[0].response_metadata["math_reader_model_execution_ref"]
        assert set(model_ref) == {
            "schema_version",
            "provider_slug",
            "remote_model_id",
            "compatibility",
        }
        checkpoint_identity_facts = {
            "current_schema": model_ref["schema_version"] == 3,
            "provider_preserved": model_ref["provider_slug"] == "openai-compatible",
            "model_preserved": model_ref["remote_model_id"] == "fixture-model",
            "adapter_preserved": (
                model_ref["compatibility"]["adapter_family"] == "openai_compatible"
            ),
        }
        assert checkpoint_identity_facts == {
            name: True for name in checkpoint_identity_facts
        }
        assert set(decoded[1]) == {
            "version",
            "frozen_model_context",
            "selections",
            "project_documents_added",
            "project_documents_changed",
            "mentioned_statements",
            "emitted_reading_position",
            "last_announced_reading_position",
        }
        assert decoded[1]["version"] == 4


def test_symbolic_llm_manifest_has_no_unshipped_registry_residue() -> None:
    manifest = load_manifest()
    table_names = {table["name"] for table in manifest["tables"]}
    assert table_names.isdisjoint(
        {
            "llm_task_authorities",
            "llm_model_routes",
            "llm_model_revisions",
            "llm_catalog_refresh_state",
            "llm_catalog_scheduler_state",
        }
    )
    llm_columns = {
        (column["table"], column["name"])
        for column in manifest["columns"]
        if column["table"].startswith("llm_")
    }
    assert not {
        column
        for column in llm_columns
        if column[1]
        in {
            "id",
            "provider_id",
            "model_id",
            "route_fingerprint",
            "model_fingerprint",
            "model_revision",
            "catalog_generation",
            "next_refresh_at",
            "context_limit",
            "output_limit",
            "available",
        }
    }
    assert not any(
        "llm_provider_models" in constraint["definition"] and constraint["kind"] == "f"
        for constraint in manifest["constraints"]
    )
    frozen_snapshot = (
        Path(__file__).resolve().parents[3]
        / "tests"
        / "fixtures"
        / "litellm_1_83_reasoning_controls.json"
    )
    assert not frozen_snapshot.exists()


@pytest.mark.parametrize(
    ("statements", "expected_diagnostics"),
    [
        (
            ("CREATE EXTENSION hstore",),
            (("extensions", "hstore"),),
        ),
        (
            ("CREATE VIEW unexpected_app_view AS SELECT 1 AS value",),
            (("views", "unexpected_app_view"),),
        ),
        (
            (
                "CREATE MATERIALIZED VIEW unexpected_app_materialized_view "
                "AS SELECT 1 AS value",
            ),
            (("materialized_views", "unexpected_app_materialized_view"),),
        ),
        (
            ("CREATE SEQUENCE unexpected_app_orphan_sequence",),
            (("sequences", "unexpected_app_orphan_sequence"),),
        ),
        (
            (
                "CREATE TABLE checkpoint_unowned_capture_v2 ("
                "value integer, CONSTRAINT unexpected_app_constraint_v2 "
                "CHECK (value > 0))",
            ),
            (
                ("tables", "checkpoint_unowned_capture_v2"),
                ("constraints", "unexpected_app_constraint_v2"),
            ),
        ),
        (
            ("CREATE TYPE unexpected_app_enum AS ENUM ('a  b', 'Case')",),
            (("enums", "unexpected_app_enum"),),
        ),
        (
            (
                """
                CREATE FUNCTION unexpected_app_trigger_fn() RETURNS trigger
                LANGUAGE plpgsql AS $$
                BEGIN
                    NEW.content := replace(NEW.content, 'a  b', 'a  b');
                    RETURN NEW;
                END
                $$
                """,
                """
                CREATE TRIGGER unexpected_app_trigger
                BEFORE INSERT ON chat_messages
                FOR EACH ROW EXECUTE FUNCTION unexpected_app_trigger_fn()
                """,
            ),
            (
                ("functions", "unexpected_app_trigger_fn"),
                ("triggers", "unexpected_app_trigger"),
            ),
        ),
    ],
)
def test_live_catalog_capture_rejects_unexpected_application_objects(
    production_migration_database,
    statements: tuple[str, ...],
    expected_diagnostics: tuple[tuple[str, str], ...],
) -> None:
    config, engine = production_migration_database
    command.upgrade(config, "head")
    with engine.begin() as connection:
        for statement in statements:
            connection.execute(text(statement))

    with engine.connect() as connection:
        actual = capture_postgres_catalog(connection)
    manifest = load_manifest()
    if expected_diagnostics == (("extensions", "hstore"),):
        compare_catalog(
            manifest,
            {**actual, "extensions": manifest["extensions"]},
        )
    with pytest.raises(CatalogMismatch) as exc_info:
        compare_catalog(manifest, actual)

    diagnostic = str(exc_info.value)
    for section, marker in expected_diagnostics:
        assert f"{section}: unexpected" in diagnostic
        assert marker in diagnostic


@pytest.mark.parametrize(
    "statement",
    (
        "ALTER SEQUENCE external_source_projection_generations_id_seq "
        "INCREMENT BY 2 CACHE 7",
        "ALTER SEQUENCE external_source_projection_generations_id_seq OWNED BY NONE",
    ),
)
def test_live_catalog_capture_rejects_sequence_contract_mutation(
    production_migration_database,
    statement: str,
) -> None:
    config, engine = production_migration_database
    command.upgrade(config, "head")
    with engine.begin() as connection:
        connection.execute(text(statement))

    with engine.connect() as connection:
        actual = capture_postgres_catalog(connection)
    with pytest.raises(
        CatalogMismatch,
        match="external_source_projection_generations_id_seq",
    ):
        compare_catalog(load_manifest(), actual)


@pytest.mark.parametrize(
    ("statements", "section", "marker"),
    (
        (
            ("ALTER TABLE external_source_projection_stale SET UNLOGGED",),
            "tables",
            "external_source_projection_stale",
        ),
        (
            (
                "ALTER TABLE external_source_documents "
                'ALTER COLUMN title TYPE text COLLATE "C"',
            ),
            "columns",
            "title",
        ),
        (
            (
                "DROP INDEX uq_document_chat_anchors_submitted_selection_message_index",
                "CREATE UNIQUE INDEX "
                "uq_document_chat_anchors_submitted_selection_message_index "
                "ON document_chat_anchors "
                "(thread_id, message_id, selection_index) "
                "NULLS NOT DISTINCT "
                "WHERE source::text = 'submitted_selection'::text "
                "AND message_id IS NOT NULL",
            ),
            "indexes",
            "uq_document_chat_anchors_submitted_selection_message_index",
        ),
    ),
)
def test_live_catalog_capture_rejects_semantic_catalog_mutation(
    production_migration_database,
    statements: tuple[str, ...],
    section: str,
    marker: str,
) -> None:
    config, engine = production_migration_database
    command.upgrade(config, "head")
    with engine.connect() as connection:
        expected = capture_postgres_catalog(connection)
    with engine.begin() as connection:
        for statement in statements:
            connection.execute(text(statement))

    with engine.connect() as connection:
        actual = capture_postgres_catalog(connection)
    with pytest.raises(CatalogMismatch) as exc_info:
        compare_catalog(expected, actual)

    diagnostic = str(exc_info.value)
    assert f"{section}: missing" in diagnostic
    assert f"{section}: unexpected" in diagnostic
    assert marker in diagnostic
    assert all(line.startswith(f"{section}:") for line in diagnostic.splitlines()[1:])


def test_0090_rejects_duplicate_memberships_before_schema_mutation(
    production_migration_database,
) -> None:
    config, engine = production_migration_database
    command.upgrade(config, "0089_symbolic_model_routes")
    with engine.begin() as connection:
        connection.execute(
            text(
                "INSERT INTO projects (id, name) VALUES "
                "('50000000-0000-4000-8000-000000000001', 'duplicate audit')"
            )
        )
        connection.execute(
            text(
                """
                INSERT INTO documents (
                    id, title, original_filename, media_type,
                    pipeline_generation_id, status
                ) VALUES (
                    '50000000-0000-4000-8000-000000000002', 'Duplicate audit',
                    'duplicate.pdf', 'application/pdf',
                    '50000000-0000-4000-8000-000000000003', 'uploaded'
                )
                """
            )
        )
        connection.execute(
            text(
                """
                INSERT INTO project_documents (project_id, document_id)
                VALUES
                    ('50000000-0000-4000-8000-000000000001',
                     '50000000-0000-4000-8000-000000000002'),
                    ('50000000-0000-4000-8000-000000000001',
                     '50000000-0000-4000-8000-000000000002')
                """
            )
        )

    with pytest.raises(RuntimeError, match="1 duplicate project-document"):
        command.upgrade(config, "head")

    with engine.connect() as connection:
        assert connection.scalar(text("SELECT version_num FROM alembic_version")) == (
            "0089_symbolic_model_routes"
        )
        assert connection.scalar(
            text(
                """
                SELECT EXISTS (
                    SELECT 1 FROM information_schema.columns
                    WHERE table_schema = current_schema()
                      AND table_name = 'document_artifacts'
                      AND column_name = 'created_at'
                )
                """
            )
        )


def test_0090_rejects_non_1024_vectors_before_schema_mutation(
    production_migration_database,
) -> None:
    config, engine = production_migration_database
    command.upgrade(config, "0089_symbolic_model_routes")
    private_chunk_text = "private vector rebuild source"
    with engine.begin() as connection:
        connection.execute(
            text(
                "ALTER TABLE document_chunks ALTER COLUMN embedding "
                "TYPE vector(3) USING embedding::vector(3)"
            )
        )
        connection.execute(
            text(
                """
                INSERT INTO documents (
                    id, title, original_filename, media_type,
                    pipeline_generation_id, status
                ) VALUES (
                    '51000000-0000-4000-8000-000000000001', 'Vector audit',
                    'vector.pdf', 'application/pdf',
                    '51000000-0000-4000-8000-000000000002', 'uploaded'
                )
                """
            )
        )
        connection.execute(
            text(
                """
                INSERT INTO document_chunks (
                    id, document_id, chunk_id, text, embedding,
                    markdown_start_offset, markdown_end_offset, search_text,
                    statement_part_memberships_json
                ) VALUES (
                    '51000000-0000-4000-8000-000000000003',
                    '51000000-0000-4000-8000-000000000001', 'chunk-1',
                    :chunk_text, '[1,2,3]'::vector, 0, 1, 'private', '[]'::jsonb
                )
                """
            ),
            {"chunk_text": private_chunk_text},
        )

    with pytest.raises(RuntimeError) as exc_info:
        command.upgrade(config, "head")

    diagnostic = str(exc_info.value)
    assert "1 document_chunks embedding row" in diagnostic
    assert private_chunk_text not in diagnostic
    with engine.connect() as connection:
        assert connection.scalar(text("SELECT version_num FROM alembic_version")) == (
            "0089_symbolic_model_routes"
        )
        assert connection.scalar(
            text(
                """
                SELECT EXISTS (
                    SELECT 1 FROM information_schema.columns
                    WHERE table_schema = current_schema()
                      AND table_name = 'chat_threads'
                      AND column_name = 'created_at'
                )
                """
            )
        )


def test_0090_does_not_rename_shared_checkpoint_constraints(
    production_migration_database,
) -> None:
    config, engine = production_migration_database
    command.upgrade(config, "0089_symbolic_model_routes")
    shared_constraint = "checkpoint_shared_v2_marker"
    with engine.begin() as connection:
        connection.execute(text("CREATE TABLE checkpoints (thread_id text NOT NULL)"))
        connection.execute(
            text(
                f"ALTER TABLE checkpoints ADD CONSTRAINT {shared_constraint} "
                "CHECK (length(thread_id) >= 0)"
            )
        )

    command.upgrade(config, "head")

    with engine.connect() as connection:
        names = set(
            connection.scalars(
                text(
                    "SELECT conname FROM pg_constraint "
                    "WHERE conrelid = 'checkpoints'::regclass"
                )
            )
        )
    assert shared_constraint in names
    assert "checkpoint_shared_marker" not in names


def test_alembic_has_one_head_and_autogenerate_is_clean(
    production_migration_database,
) -> None:
    config, _engine = production_migration_database
    command.upgrade(config, "head")
    assert len(ScriptDirectory.from_config(config).get_heads()) == 1
    command.check(config)
