from __future__ import annotations

from alembic import command
from alembic.config import Config
from alembic.script import ScriptDirectory
from pathlib import Path
import pytest
from sqlalchemy import create_engine, text

from app.db import models as _models  # noqa: F401
from app.core.config import get_settings
from app.db.base import Base
from app.db.schema_ownership import SHARED_SCHEMA_TABLES
from app.db.types import PRODUCTION_EMBEDDING_DIMENSIONS
from app.llm_registry.models import canonical_model_route_fingerprint
import tests.app.db.production_schema_contract as schema_contract
from tests.app.db.production_schema_contract import (
    CatalogMismatch,
    DROPPED_INDEX_RATIONALE,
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
            "tables",
            "unexpected_schema_residue",
            {"name": "unexpected_schema_residue", "reloptions": []},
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
                row={"name": unowned_name, "reloptions": []},
            ),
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


def test_representative_0080_upgrade_catalog_is_the_exact_manifest(
    production_migration_database,
) -> None:
    config, engine = production_migration_database
    command.upgrade(config, "0080_chunk_part_membership")
    with engine.begin() as connection:
        project_id = "10000000-0000-4000-8000-000000000001"
        document_id = "10000000-0000-4000-8000-000000000002"
        connection.execute(
            text(
                "INSERT INTO projects (id, name) VALUES (:id, 'schema representative')"
            ),
            {"id": project_id},
        )
        connection.execute(
            text(
                """
                INSERT INTO documents (
                    id, title, original_filename, file_size, checksum_sha256,
                    status, pipeline_generation_id
                ) VALUES (
                    :id, 'Schema representative', 'schema.pdf', 1, :checksum,
                    'uploaded', '10000000-0000-4000-8000-000000000003'
                )
                """
            ),
            {"id": document_id, "checksum": "1" * 64},
        )
        connection.execute(
            text(
                "INSERT INTO project_documents (project_id, document_id) "
                "VALUES (:project_id, :document_id)"
            ),
            {"project_id": project_id, "document_id": document_id},
        )
    command.upgrade(config, "head")
    with engine.connect() as connection:
        compare_catalog(load_manifest(), capture_postgres_catalog(connection))


@pytest.mark.parametrize(
    ("statements", "expected_diagnostics"),
    [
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
    with pytest.raises(CatalogMismatch) as exc_info:
        compare_catalog(load_manifest(), actual)

    diagnostic = str(exc_info.value)
    for section, marker in expected_diagnostics:
        assert f"{section}: unexpected" in diagnostic
        assert marker in diagnostic


def test_0090_rejects_duplicate_memberships_before_schema_mutation(
    production_migration_database,
) -> None:
    config, engine = production_migration_database
    command.upgrade(config, "0089_immutable_model_routes")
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
            "0089_immutable_model_routes"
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
    command.upgrade(config, "0089_immutable_model_routes")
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
            "0089_immutable_model_routes"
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


def test_0090_freezes_canonical_model_execution_facts(
    production_migration_database,
) -> None:
    config, engine = production_migration_database
    command.upgrade(config, "0089_immutable_model_routes")
    model_id = "60000000-0000-4000-8000-000000000001"
    with engine.begin() as connection:
        provider = (
            connection.execute(
                text(
                    "SELECT id, adapter_family, default_base_url FROM llm_providers "
                    "WHERE slug = 'zai'"
                )
            )
            .mappings()
            .one()
        )
        connection.execute(
            text(
                """
                INSERT INTO llm_provider_models (
                    id, provider_id, route_fingerprint, remote_model_id,
                    provider_slug, adapter_family, base_url, display_name,
                    capability_hints, context_limit, output_limit,
                    discovery_source, available
                ) VALUES (
                    :id, :provider_id, :fingerprint, 'glm-5.3', 'zai',
                    :adapter_family, :base_url, 'GLM 5.3',
                    CAST(:hints AS jsonb), 131072, 8192, 'remote', true
                )
                """
            ),
            {
                "id": model_id,
                "provider_id": provider["id"],
                "fingerprint": "a" * 64,
                "adapter_family": provider["adapter_family"],
                "base_url": provider["default_base_url"],
                "hints": '{"vision":true,"mutable_provider_note":{"x":1}}',
            },
        )

    command.upgrade(config, "head")

    expected_facts = {
        "schema_version": 1,
        "reasoning_control": {
            "kind": "effort",
            "options": ["low", "high", "max"],
            "default": "max",
        },
    }
    with engine.connect() as connection:
        row = (
            connection.execute(
                text(
                    "SELECT capability_hints, route_fingerprint "
                    "FROM llm_provider_models WHERE id = :id"
                ),
                {"id": model_id},
            )
            .mappings()
            .one()
        )
    assert row["capability_hints"] == expected_facts
    assert row["route_fingerprint"] == canonical_model_route_fingerprint(
        provider_slug="zai",
        adapter_family=provider["adapter_family"],
        base_url=provider["default_base_url"],
        remote_model_id="glm-5.3",
        capability_hints=expected_facts,
        context_limit=131072,
        output_limit=8192,
    )


def test_0090_rejects_malformed_model_facts_with_identity_only_diagnostics(
    production_migration_database,
) -> None:
    config, engine = production_migration_database
    command.upgrade(config, "0089_immutable_model_routes")
    model_id = "70000000-0000-4000-8000-000000000001"
    remote_model_id = "sensitive-model-name"
    with engine.begin() as connection:
        provider = (
            connection.execute(
                text(
                    "SELECT id, adapter_family, default_base_url FROM llm_providers "
                    "WHERE slug = 'zai'"
                )
            )
            .mappings()
            .one()
        )
        connection.execute(
            text(
                """
                INSERT INTO llm_provider_models (
                    id, provider_id, route_fingerprint, remote_model_id,
                    provider_slug, adapter_family, base_url, display_name,
                    capability_hints, discovery_source, available
                ) VALUES (
                    :id, :provider_id, :fingerprint, :remote_model_id, 'zai',
                    :adapter_family, :base_url, 'Hidden display',
                    '42'::jsonb, 'remote', true
                )
                """
            ),
            {
                "id": model_id,
                "provider_id": provider["id"],
                "fingerprint": "b" * 64,
                "remote_model_id": remote_model_id,
                "adapter_family": provider["adapter_family"],
                "base_url": provider["default_base_url"],
            },
        )

    with pytest.raises(RuntimeError) as exc_info:
        command.upgrade(config, "head")

    diagnostic = str(exc_info.value)
    assert model_id in diagnostic
    assert remote_model_id not in diagnostic
    assert "Hidden display" not in diagnostic
    with engine.connect() as connection:
        assert connection.scalar(text("SELECT version_num FROM alembic_version")) == (
            "0089_immutable_model_routes"
        )
        assert (
            connection.scalar(
                text("SELECT capability_hints FROM llm_provider_models WHERE id = :id"),
                {"id": model_id},
            )
            == 42
        )


def test_0090_does_not_rename_shared_checkpoint_constraints(
    production_migration_database,
) -> None:
    config, engine = production_migration_database
    command.upgrade(config, "0089_immutable_model_routes")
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
