from __future__ import annotations

from alembic import command
from alembic.config import Config
from alembic.script import ScriptDirectory
import json
from pathlib import Path
import pytest
from sqlalchemy import create_engine, text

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
    assert all(
        isinstance(row.get("nulls_not_distinct"), bool) for row in manifest["indexes"]
    )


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

    assert (
        "sequence `external_source_projection_generations_id_seq` "
        "(persistence `p`)" in report
    )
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


def test_alembic_has_one_head_and_autogenerate_is_clean(
    production_migration_database,
) -> None:
    config, _engine = production_migration_database
    command.upgrade(config, "head")
    assert len(ScriptDirectory.from_config(config).get_heads()) == 1
    command.check(config)
