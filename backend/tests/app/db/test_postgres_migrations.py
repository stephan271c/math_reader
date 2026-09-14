from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

from alembic import command
from alembic.config import Config
from alembic.script import ScriptDirectory
import pytest
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import IntegrityError

from app.core.config import get_settings
from app.db import models as _db_models  # noqa: F401
from app.db.base import Base
from app.llm_registry.provider_catalog import provider_descriptors
from tests.postgres_support import isolated_postgres_migration_url


pytestmark = pytest.mark.migration


@contextmanager
def _migrated_database(
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[tuple[Config, Engine]]:
    with isolated_postgres_migration_url() as migration_url:
        with monkeypatch.context() as migration_env:
            rendered = migration_url.render_as_string(hide_password=False)
            migration_env.setenv("SYNC_DATABASE_URL", rendered)
            migration_env.setenv(
                "DATABASE_URL",
                migration_url.set(drivername="postgresql+asyncpg").render_as_string(
                    hide_password=False
                ),
            )
            get_settings.cache_clear()
            engine = create_engine(migration_url)
            try:
                yield Config("alembic.ini"), engine
            finally:
                engine.dispose()
                get_settings.cache_clear()


def test_alembic_history_has_only_current_schema_baseline() -> None:
    script = ScriptDirectory.from_config(Config("alembic.ini"))

    revisions = list(script.walk_revisions())

    assert script.get_heads() == ["0001_current_schema"]
    assert [revision.revision for revision in revisions] == ["0001_current_schema"]
    assert revisions[0].down_revision is None


def test_schema_baseline_rejects_non_postgresql_connections(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = Config("alembic.ini")
    revision = ScriptDirectory.from_config(config).get_revision("0001_current_schema")
    assert revision is not None

    class UnsupportedBind:
        class dialect:
            name = "sqlite"

    monkeypatch.setattr(revision.module.op, "get_bind", lambda: UnsupportedBind())

    with pytest.raises(RuntimeError, match="baseline requires PostgreSQL"):
        revision.module.upgrade()


def test_source_scheduling_baseline_keeps_unknown_history_and_checks_ownership(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _migrated_database(monkeypatch) as (config, engine):
        command.upgrade(config, "head")
        with engine.begin() as connection:
            state = connection.execute(
                text(
                    "INSERT INTO external_source_sync_states "
                    "(source, reconciliation_incomplete) VALUES ('nlab', false) "
                    "RETURNING last_successful_check_at, last_attempt_started_at, "
                    "ownership_kind, admission_preference_version"
                )
            ).one()
            assert tuple(state) == (None, None, None, None)
            for ownership_kind in ("queued", "running", None):
                connection.execute(
                    text(
                        "UPDATE external_source_sync_states "
                        "SET ownership_kind = :kind WHERE source = 'nlab'"
                    ),
                    {"kind": ownership_kind},
                )
            with pytest.raises(IntegrityError, match="ownership_kind"):
                with connection.begin_nested():
                    connection.execute(
                        text(
                            "UPDATE external_source_sync_states "
                            "SET ownership_kind = 'invalid' WHERE source = 'nlab'"
                        )
                    )


def test_postgres_empty_database_to_current_head_matches_current_contracts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _migrated_database(monkeypatch) as (config, engine):
        command.upgrade(config, "head")

        inspector = inspect(engine)
        assert set(Base.metadata.tables).issubset(inspector.get_table_names())
        raw_column = next(
            c
            for c in inspector.get_columns("document_artifacts")
            if c["name"] == "ocr_raw_result"
        )
        assert raw_column["nullable"] is True
        assert str(raw_column["type"]) == "TEXT"
        assert {
            (tuple(constraint["column_names"]), constraint["name"])
            for constraint in inspector.get_unique_constraints("project_documents")
        } == {(("project_id", "original_filename"), "uq_project_documents_filename")}
        membership_foreign_key = next(
            constraint
            for constraint in inspector.get_foreign_keys("project_documents")
            if constraint["name"] == "fk_project_documents_document_filename"
        )
        assert membership_foreign_key["constrained_columns"] == [
            "document_id",
            "original_filename",
        ]
        assert membership_foreign_key["referred_columns"] == ["id", "original_filename"]
        assert membership_foreign_key["options"] == {
            "onupdate": "CASCADE",
            "ondelete": "CASCADE",
        }
        assert any(
            index["name"] == "uq_external_source_nlab_canonical_url" and index["unique"]
            for index in inspector.get_indexes("external_source_documents")
        )
        with engine.connect() as connection:
            assert (
                connection.scalar(text("SELECT version_num FROM alembic_version"))
                == "0001_current_schema"
            )
            assert set(
                connection.scalars(
                    text(
                        "SELECT extname FROM pg_extension WHERE extname IN "
                        "('vector', 'pg_textsearch')"
                    )
                )
            ) == {"vector", "pg_textsearch"}
            assert (
                connection.scalar(text("SELECT count(*) FROM llm_provider_models")) == 0
            )
            assert (
                connection.scalar(text("SELECT count(*) FROM external_source_settings"))
                == 4
            )
            assert (
                connection.scalar(
                    text(
                        "SELECT generation FROM external_source_projection_generations"
                    )
                )
                == 0
            )

            stored_providers = {
                row.slug: row
                for row in connection.execute(
                    text(
                        "SELECT slug, display_name, adapter_family, default_base_url, "
                        "discovery_capability FROM llm_providers"
                    )
                ).mappings()
            }
            descriptors = {item.slug: item for item in provider_descriptors()}
            assert set(stored_providers) == set(descriptors)
            for slug, descriptor in descriptors.items():
                stored = stored_providers[slug]
                assert stored.display_name == descriptor.display_name
                assert stored.adapter_family == descriptor.adapter_family
                assert stored.default_base_url == descriptor.default_base_url
                assert stored.discovery_capability == (
                    "manual" if descriptor.catalog_strategy == "manual" else "remote"
                )

        command.upgrade(config, "head")


def test_current_baseline_creates_final_columns_constraints_and_search_index(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _migrated_database(monkeypatch) as (config, engine):
        command.upgrade(config, "head")

        inspector = inspect(engine)
        assert [
            column["name"] for column in inspector.get_columns("chat_messages")
        ] == [
            "thread_id",
            "role",
            "canonical_index",
            "metadata_json",
            "input_checkpoint_id",
            "turn_id",
            "id",
            "parts_json",
            "search_text",
        ]
        assert [
            column["name"]
            for column in inspector.get_columns("llm_provider_connections")
        ][-1] == "discovery_overlay_json"
        assert [
            column["name"] for column in inspector.get_columns("llm_provider_models")
        ][-2:] == ["api_protocol", "enabled"]
        assert [column["name"] for column in inspector.get_columns("documents")][
            -1
        ] == "statement_extraction_protocol"

        with engine.connect() as connection:
            indexes = {
                row.relname: (row.amname, row.definition)
                for row in connection.execute(
                    text(
                        "SELECT index_class.relname, access_method.amname, "
                        "pg_get_indexdef(index_class.oid) AS definition "
                        "FROM pg_class AS index_class "
                        "JOIN pg_index ON pg_index.indexrelid = index_class.oid "
                        "JOIN pg_class AS table_class "
                        "ON table_class.oid = pg_index.indrelid "
                        "JOIN pg_am AS access_method "
                        "ON access_method.oid = index_class.relam "
                        "WHERE table_class.relname IN "
                        "('chat_messages', 'document_chunks')"
                    )
                )
            }
            assert indexes["ix_chat_messages_search_text_simple_fts_gin"] == (
                "gin",
                "CREATE INDEX ix_chat_messages_search_text_simple_fts_gin "
                "ON public.chat_messages USING gin "
                "(to_tsvector('simple'::regconfig, search_text))",
            )
            assert {
                name
                for name in indexes
                if name.startswith("ix_chat_messages_search_text_")
            } == {"ix_chat_messages_search_text_simple_fts_gin"}
            assert indexes["ix_document_chunks_search_text_english_bm25"][0] == "bm25"

            with pytest.raises(IntegrityError):
                connection.execute(
                    text(
                        "INSERT INTO documents "
                        "(id, title, original_filename, pipeline_generation_id, "
                        "status, statement_extraction_protocol) VALUES "
                        "(gen_random_uuid(), 'title', 'paper.pdf', "
                        "gen_random_uuid(), 'uploaded', 'unsupported')"
                    )
                )
            connection.rollback()

            with pytest.raises(IntegrityError):
                connection.execute(
                    text(
                        "INSERT INTO llm_provider_models "
                        "(provider_slug, remote_model_id, display_name, "
                        "capability_hints, discovery_source, api_protocol) "
                        "VALUES ('openai', 'invalid', 'Invalid', '{}'::jsonb, "
                        "'manual', 'unsupported')"
                    )
                )
