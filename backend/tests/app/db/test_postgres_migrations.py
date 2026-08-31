from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import json
from uuid import uuid4

from alembic import command
from alembic.config import Config
from alembic.script import ScriptDirectory
import pytest
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.engine import Engine

from app.core.config import get_settings
from app.db import models as _db_models  # noqa: F401
from app.db.base import Base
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


def test_postgres_empty_database_to_current_head_matches_application_schema(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _migrated_database(monkeypatch) as (config, engine):
        command.upgrade(config, "head")

        inspector = inspect(engine)
        assert set(Base.metadata.tables).issubset(inspector.get_table_names())
        with engine.connect() as connection:
            assert connection.scalar(
                text("SELECT version_num FROM alembic_version")
            ) == (ScriptDirectory.from_config(config).get_current_head())
            assert connection.scalar(text("SELECT count(*) FROM llm_providers")) == 5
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

        command.upgrade(config, "head")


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


def _seed_legacy_chat_rows(
    engine: Engine,
    *,
    malformed: bool = False,
    malformed_data: bool = False,
) -> tuple[str, str]:
    project_id = str(uuid4())
    thread_id = str(uuid4())
    human_id = str(uuid4())
    assistant_id = str(uuid4())
    assistant_parts = [
        {"type": "text", "text": "First $x^2$", "state": "done"},
        {
            "type": "reasoning",
            "text": "Check it",
            "state": "done",
            "duration_ms": 3,
        },
        {
            "type": "tool-read_file",
            "toolCallId": "call-1",
            "state": "output-available",
            "title": "Read file",
            "input": {"summary": "Lines 1–2"},
        },
        {"type": "text", "text": "Second", "state": "done"},
        {
            "type": "data-statement-mention-annotations",
            "data": {
                "occurrences": [
                    {
                        "text_part_index": 3,
                        "start_utf16": 0,
                        "end_utf16": 6,
                        "overlap_group": None,
                        "statement_index": 1,
                        "statement_name": "Lemma 1",
                    }
                ]
            },
        },
    ]
    if malformed:
        assistant_parts[0].pop("text")
    if malformed_data:
        assistant_parts[-1] = {
            "type": "data-rag-sources",
            "id": "malformed-rag",
            "data": {},
        }
    with engine.begin() as connection:
        connection.execute(
            text("INSERT INTO projects (id, name) VALUES (:id, :name)"),
            {"id": project_id, "name": f"Migration {project_id}"},
        )
        connection.execute(
            text(
                "INSERT INTO chat_threads (id, project_id, title) "
                "VALUES (:id, :project_id, 'Migration thread')"
            ),
            {"id": thread_id, "project_id": project_id},
        )
        connection.execute(
            text(
                "INSERT INTO chat_messages "
                "(id, thread_id, role, content, canonical_index, metadata_json) "
                "VALUES (:id, :thread_id, 'human', :content, 0, NULL)"
            ),
            {"id": human_id, "thread_id": thread_id, "content": "  $x$\r\n"},
        )
        connection.execute(
            text(
                "INSERT INTO chat_messages "
                "(id, thread_id, role, content, canonical_index, metadata_json) "
                "VALUES (:id, :thread_id, 'ai', '', 1, CAST(:metadata AS jsonb))"
            ),
            {
                "id": assistant_id,
                "thread_id": thread_id,
                "metadata": json.dumps(
                    {"checkpoint_id": "cp-1", "ui_parts": assistant_parts}
                ),
            },
        )
    return human_id, assistant_id


def test_ordered_chat_parts_migration_backfills_and_remaps_without_loss(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _migrated_database(monkeypatch) as (config, engine):
        command.upgrade(config, "0001_current_schema")
        human_id, assistant_id = _seed_legacy_chat_rows(engine)

        command.upgrade(config, "0002_promote_chat_message_parts")

        with engine.connect() as connection:
            rows = {
                str(row.id): row
                for row in connection.execute(
                    text(
                        "SELECT id, parts_json, metadata_json FROM chat_messages "
                        "ORDER BY canonical_index"
                    )
                ).mappings()
            }
            human = rows[human_id]
            assistant = rows[assistant_id]
            assert human.parts_json["parts"][0]["text"] == "  $x$\r\n"
            assert [part["type"] for part in assistant.parts_json["parts"]] == [
                "text",
                "reasoning",
                "tool-read_file",
                "text",
                "data-statement-mention-annotations",
            ]
            text_id = assistant.parts_json["parts"][3]["id"]
            occurrence = assistant.parts_json["parts"][-1]["data"]["occurrences"][0]
            assert occurrence["text_part_id"] == text_id
            assert assistant.parts_json["parts"][2]["tool_call_id"] == "call-1"
            assert assistant.metadata_json == {"checkpoint_id": "cp-1"}
            assert "content" not in {
                column["name"]
                for column in inspect(engine).get_columns("chat_messages")
            }


def test_chat_message_search_migration_backfills_canonical_text_and_bm25_index(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _migrated_database(monkeypatch) as (config, engine):
        command.upgrade(config, "0001_current_schema")
        human_id, assistant_id = _seed_legacy_chat_rows(engine)
        command.upgrade(config, "0002_promote_chat_message_parts")

        command.upgrade(config, "0003_chat_message_search")

        with engine.connect() as connection:
            rows = {
                str(row.id): row.search_text
                for row in connection.execute(
                    text("SELECT id, search_text FROM chat_messages")
                )
            }
            assert rows == {
                human_id: "x",
                assistant_id: "first x 2 second",
            }
            index = connection.execute(
                text(
                    "SELECT access_method.amname, index_class.reloptions "
                    "FROM pg_class AS index_class "
                    "JOIN pg_am AS access_method "
                    "ON access_method.oid = index_class.relam "
                    "WHERE index_class.relname = "
                    "'ix_chat_messages_search_text_english_bm25'"
                )
            ).one()
            assert index.amname == "bm25"
            assert index.reloptions == ["text_config=english"]
            assert (
                next(
                    column
                    for column in inspect(engine).get_columns("chat_messages")
                    if column["name"] == "search_text"
                )["nullable"]
                is False
            )


def test_chat_message_search_migration_replays_frozen_v1_projection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.chat import search_projection
    from doc_processing.retrieval import search_normalization

    def changed_runtime_projection(*args: object, **kwargs: object) -> object:
        raise AssertionError("migration called the later runtime chat projection")

    monkeypatch.setattr(
        search_projection,
        "project_stored_chat_message_search",
        changed_runtime_projection,
    )
    monkeypatch.setattr(
        search_normalization,
        "normalize_search_text",
        lambda _text: "changed-runtime-normalization",
    )

    with _migrated_database(monkeypatch) as (config, engine):
        revision = ScriptDirectory.from_config(config).get_revision(
            "0003_chat_message_search"
        )
        assert revision is not None
        assert "project_stored_chat_message_search" not in vars(revision.module)
        assert "normalize_search_text" not in vars(revision.module)
        command.upgrade(config, "0001_current_schema")
        human_id, assistant_id = _seed_legacy_chat_rows(engine)
        command.upgrade(config, "0002_promote_chat_message_parts")

        command.upgrade(config, "0003_chat_message_search")

        with engine.connect() as connection:
            rows = {
                str(row.id): row.search_text
                for row in connection.execute(
                    text("SELECT id, search_text FROM chat_messages")
                )
            }
    assert rows == {
        human_id: "x",
        assistant_id: "first x 2 second",
    }


def test_sparse_llm_enablement_migration_preserves_rows_and_downgrades_cleanly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _migrated_database(monkeypatch) as (config, engine):
        command.upgrade(config, "0004_llm_model_api_protocol")
        with engine.begin() as connection:
            connection.execute(
                text(
                    "INSERT INTO llm_provider_models "
                    "(provider_slug, remote_model_id, display_name, "
                    "capability_hints, discovery_source, api_protocol) "
                    "VALUES ('openai', 'legacy-enabled', 'Legacy', "
                    "CAST(:facts AS jsonb), 'remote', 'chat_completions')"
                ),
                {"facts": '{"schema_version":1,"reasoning_control":null}'},
            )
            connection.execute(
                text(
                    "INSERT INTO llm_provider_models "
                    "(provider_slug, remote_model_id, display_name, "
                    "capability_hints, discovery_source, api_protocol) "
                    "VALUES ('openai', 'gpt-5-pro', 'GPT-5 Pro', "
                    "CAST(:facts AS jsonb), 'remote', 'chat_completions')"
                ),
                {"facts": '{"schema_version":1,"reasoning_control":null}'},
            )
            connection.execute(
                text(
                    "INSERT INTO llm_task_selections "
                    "(task_kind, provider_slug, remote_model_id, reasoning_effort) "
                    "VALUES ('agent_chat', 'deepseek', 'deepseek-chat', NULL)"
                )
            )

        command.upgrade(config, "0005_llm_model_enablement")
        with engine.connect() as connection:
            assert (
                connection.scalar(
                    text(
                        "SELECT enabled FROM llm_provider_models "
                        "WHERE provider_slug = 'openai' "
                        "AND remote_model_id = 'legacy-enabled'"
                    )
                )
                is True
            )
            assert (
                connection.scalar(
                    text(
                        "SELECT api_protocol FROM llm_provider_models "
                        "WHERE provider_slug = 'openai' "
                        "AND remote_model_id = 'gpt-5-pro'"
                    )
                )
                == "responses"
            )
            assert set(
                connection.scalars(
                    text(
                        "SELECT slug FROM llm_providers WHERE slug IN "
                        "('deepseek', 'xai', 'groq', 'mistral', "
                        "'together_ai', 'cerebras')"
                    )
                )
            ) == {
                "deepseek",
                "xai",
                "groq",
                "mistral",
                "together_ai",
                "cerebras",
            }
            retained = connection.execute(
                text(
                    "SELECT discovery_source, enabled FROM llm_provider_models "
                    "WHERE provider_slug = 'deepseek' "
                    "AND remote_model_id = 'deepseek-chat'"
                )
            ).one()
            assert tuple(retained) == ("retained", True)

        command.downgrade(config, "0004_llm_model_api_protocol")
        with engine.connect() as connection:
            assert (
                connection.scalar(
                    text(
                        "SELECT count(*) FROM llm_task_selections "
                        "WHERE provider_slug = 'deepseek'"
                    )
                )
                == 0
            )
            assert (
                connection.scalar(
                    text("SELECT count(*) FROM llm_providers WHERE slug = 'deepseek'")
                )
                == 0
            )
            assert "enabled" not in {
                column["name"]
                for column in inspect(engine).get_columns("llm_provider_models")
            }
            assert "discovery_overlay_json" not in {
                column["name"]
                for column in inspect(engine).get_columns("llm_provider_connections")
            }


def test_llm_model_protocol_migration_preserves_model_and_task_selection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _migrated_database(monkeypatch) as (config, engine):
        command.upgrade(config, "0003_chat_message_search")
        with engine.begin() as connection:
            connection.execute(
                text(
                    "INSERT INTO llm_provider_models "
                    "(provider_slug, remote_model_id, display_name, "
                    "capability_hints, discovery_source) "
                    "VALUES ('openai', 'migration-model', 'Migration model', "
                    "CAST(:hints AS jsonb), 'manual')"
                ),
                {"hints": json.dumps({"schema_version": 1, "reasoning_control": None})},
            )
            connection.execute(
                text(
                    "INSERT INTO llm_task_selections "
                    "(task_kind, provider_slug, remote_model_id, reasoning_effort) "
                    "VALUES ('agent_chat', 'openai', 'migration-model', NULL)"
                )
            )

        command.upgrade(config, "0004_llm_model_api_protocol")

        with engine.connect() as connection:
            model = connection.execute(
                text(
                    "SELECT provider_slug, remote_model_id, api_protocol "
                    "FROM llm_provider_models WHERE remote_model_id='migration-model'"
                )
            ).one()
            selection = connection.execute(
                text(
                    "SELECT provider_slug, remote_model_id FROM llm_task_selections "
                    "WHERE task_kind='agent_chat'"
                )
            ).one()

        assert tuple(model) == ("openai", "migration-model", "chat_completions")
        assert tuple(selection) == ("openai", "migration-model")


def test_ordered_chat_parts_migration_aborts_on_malformed_legacy_part(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _migrated_database(monkeypatch) as (config, engine):
        command.upgrade(config, "0001_current_schema")
        _seed_legacy_chat_rows(engine, malformed=True)

        with pytest.raises(RuntimeError, match="non-string text"):
            command.upgrade(config, "0002_promote_chat_message_parts")


def test_ordered_chat_parts_migration_aborts_on_malformed_nested_data(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _migrated_database(monkeypatch) as (config, engine):
        command.upgrade(config, "0001_current_schema")
        _seed_legacy_chat_rows(engine, malformed_data=True)

        with pytest.raises(RuntimeError, match="admitted deep codec"):
            command.upgrade(config, "0002_promote_chat_message_parts")


def test_ordered_chat_parts_migration_downgrade_restores_legacy_spelling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _migrated_database(monkeypatch) as (config, engine):
        command.upgrade(config, "0001_current_schema")
        human_id, assistant_id = _seed_legacy_chat_rows(engine)
        command.upgrade(config, "0002_promote_chat_message_parts")

        command.downgrade(config, "0001_current_schema")

        with engine.connect() as connection:
            rows = {
                str(row.id): row
                for row in connection.execute(
                    text(
                        "SELECT id, content, metadata_json FROM chat_messages "
                        "ORDER BY canonical_index"
                    )
                ).mappings()
            }
        assert rows[human_id].content == "  $x$\r\n"
        restored = rows[assistant_id].metadata_json["ui_parts"]
        assert restored[0]["state"] == "done"
        assert restored[2]["state"] == "output-available"
        assert restored[2]["toolCallId"] == "call-1"
        assert "tool_call_id" not in restored[2]
        assert restored[-1]["data"]["occurrences"][0]["text_part_index"] == 3
        assert "id" not in restored[-1]
