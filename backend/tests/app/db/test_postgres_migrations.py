from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from copy import deepcopy
import json
from uuid import UUID, uuid4

from alembic import command
from alembic.config import Config
from alembic.script import ScriptDirectory
import pytest
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.engine import Engine

from app.core.config import get_settings
from app.chat.context.assistant_metadata import assistant_metadata_from_storage
from app.chat.message_parts import (
    message_parts_from_storage,
    message_parts_to_storage,
    validate_assistant_message_parts,
    validate_human_message_parts,
)
from app.chat.public_metadata import project_public_message_parts
from app.chat.search_projection import project_stored_chat_message_search
from app.db import models as _db_models  # noqa: F401
from app.db.base import Base
from tests.postgres_support import isolated_postgres_migration_url


pytestmark = pytest.mark.migration

_OPAQUE_PROVIDER_CALL_ID = "provider/call:" + ("x" * 600)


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
        assert "_alembic_0006_chat_message_parts_v1" in inspector.get_table_names()
        with engine.connect() as connection:
            assert connection.scalar(
                text("SELECT version_num FROM alembic_version")
            ) == (ScriptDirectory.from_config(config).get_current_head())
            # The baseline owns five providers and 0005 adds six sparse-catalog
            # providers at the current head.
            assert connection.scalar(text("SELECT count(*) FROM llm_providers")) == 11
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
    legacy_corruption: str | None = None,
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
            "toolCallId": _OPAQUE_PROVIDER_CALL_ID,
            "state": "output-available",
            "title": "Read file",
            "input": {"summary": "Lines 1–2"},
        },
        {
            "type": "tool-statement_search",
            "toolCallId": "opaque/provider-error:2",
            "state": "output-error",
            "title": "Search statements",
            "errorText": "Search failed",
            "input": {"summary": "Find Lemma 1"},
        },
        {
            "id": "legacy-provider-shaped-statement-source",
            "type": "data-statement-search-source",
            "data": {
                "citationId": "citation-statement",
                "documentId": "document-1",
                "title": "Topology",
                "statementIndex": 4,
                "name": "Theorem 4",
                "target": {
                    "kind": "pdf",
                    "pageIndices": [2],
                    "regions": [{"page_index": 2, "bbox_2d": [1.0, 2.0, 3.0, 4.0]}],
                },
                "snippet": "Statement source",
            },
        },
        {
            "id": "legacy-rag-source",
            "type": "data-rag-sources",
            "data": {
                "sources": [
                    {
                        "citationId": "citation-rag",
                        "sourceRef": "chunk-1",
                        "documentId": "document-1",
                        "title": "Topology",
                        "chunkId": "chunk-1",
                        "target": None,
                        "snippet": "RAG source",
                    }
                ]
            },
        },
        {
            "id": "legacy-read-source",
            "type": "data-read-file-result",
            "data": {
                "document_title": "Topology",
                "show_document_label": False,
                "requested_offset": 1,
                "requested_limit": 1,
                "start_line": 1,
                "end_line": 1,
                "total_lines": 1,
                "preview": "00001 | Source",
                "source": None,
            },
        },
        {
            "id": "legacy-project-source",
            "type": "data-project-documents-result",
            "data": {
                "document_count": 1,
                "documents": [{"title": "Topology", "status": "fully_indexed"}],
                "omitted_count": 0,
                "truncated": False,
            },
        },
        {
            "id": "legacy-external-source",
            "type": "data-external-source-tool-result",
            "data": {
                "result_kind": "fetch",
                "source_statuses": [],
                "entries": [
                    {
                        "source": "wikipedia",
                        "article_id": "wikipedia:fixture-topology",
                        "upstream_source_key": "Topology",
                        "title": "Topology",
                        "canonical_url": "https://en.wikipedia.org/wiki/Fixture_Topology_Article",
                        "section_label_or_tag": None,
                        "exact_model_visible_text": "Exact source",
                        "canonical_text": "Exact source",
                        "display_markdown": "Exact source",
                        "result_kind": "fetch",
                    }
                ],
            },
        },
        {"type": "text", "text": "Second", "state": "done"},
        {
            "type": "data-statement-mention-annotations",
            "data": {
                "occurrences": [
                    {
                        "text_part_index": 9,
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
    if legacy_corruption == "incomplete-tool":
        assistant_parts[2]["state"] = "input-available"
    elif legacy_corruption == "invalid-annotation-index":
        assistant_parts[-1]["data"]["occurrences"][0]["text_part_index"] = 999
    assistant_metadata: object = {
        "checkpoint_id": "cp-1",
        "citation_context": {"current_pdf_document_id": str(uuid4())},
        "activity_duration_ms": 3,
        "ui_parts": assistant_parts,
    }
    if legacy_corruption == "missing-ui-parts":
        assert isinstance(assistant_metadata, dict)
        assistant_metadata.pop("ui_parts")
    elif legacy_corruption == "malformed-metadata":
        assistant_metadata = ["not", "an", "object"]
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
                "VALUES (:id, :thread_id, 'human', :content, 0, "
                "CAST(:metadata AS jsonb))"
            ),
            {
                "id": human_id,
                "thread_id": thread_id,
                "content": "  **Prompt** $x$\r\n\U0001f9ee  ",
                "metadata": json.dumps(
                    {
                        "selections": [
                            {
                                "document_id": str(uuid4()),
                                "document_title": "Topology notes",
                                "selected_text": "Selected theorem",
                                "pages": [
                                    {
                                        "page_index": 2,
                                        "rects": [{"x0": 1, "y0": 2, "x1": 3, "y1": 4}],
                                    }
                                ],
                            }
                        ]
                    }
                ),
            },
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
                "metadata": json.dumps(assistant_metadata),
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
            assert human.parts_json["parts"][0]["text"] == (
                "  **Prompt** $x$\r\n\U0001f9ee  "
            )
            assert [part["type"] for part in assistant.parts_json["parts"]] == [
                "text",
                "reasoning",
                "tool-read_file",
                "tool-statement_search",
                "data-statement-search-source",
                "data-rag-sources",
                "data-read-file-result",
                "data-project-documents-result",
                "data-external-source-tool-result",
                "text",
                "data-statement-mention-annotations",
            ]
            text_id = assistant.parts_json["parts"][9]["id"]
            occurrence = assistant.parts_json["parts"][-1]["data"]["occurrences"][0]
            assert occurrence["text_part_id"] == text_id
            assert (
                assistant.parts_json["parts"][2]["tool_call_id"]
                == _OPAQUE_PROVIDER_CALL_ID
            )
            assert assistant.metadata_json["checkpoint_id"] == "cp-1"
            assert assistant.metadata_json["activity_duration_ms"] == 3
            assert "ui_parts" not in assistant.metadata_json
            assert "content" not in {
                column["name"]
                for column in inspect(engine).get_columns("chat_messages")
            }


def test_legacy_chat_rows_reach_current_head_as_runtime_v2_documents(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _migrated_database(monkeypatch) as (config, engine):
        command.upgrade(config, "0001_current_schema")
        human_id, assistant_id = _seed_legacy_chat_rows(engine)

        command.upgrade(config, "head")

        with engine.connect() as connection:
            rows = {
                str(row.id): row
                for row in connection.execute(
                    text(
                        "SELECT id, role, parts_json, metadata_json, search_text "
                        "FROM chat_messages ORDER BY canonical_index"
                    )
                ).mappings()
            }

        for message_id, row in rows.items():
            assert row.parts_json["schema_version"] == 2
            assert not isinstance(row.metadata_json, dict) or (
                "ui_parts" not in row.metadata_json
            )
            decoded = message_parts_from_storage(
                row.parts_json,
                message_id=UUID(message_id),
            )
            assert message_parts_to_storage(decoded) == row.parts_json
            assert [part.id for part in decoded.parts] == [
                f"part-{message_id}-{ordinal}" for ordinal in range(len(decoded.parts))
            ]
            assert len(project_public_message_parts(decoded)) == len(decoded.parts)
            assert (
                project_stored_chat_message_search(
                    row.parts_json,
                    message_id=UUID(message_id),
                ).search_text
                == row.search_text
            )
            if row.role == "human":
                validate_human_message_parts(decoded)
            else:
                metadata = assistant_metadata_from_storage(
                    row.metadata_json,
                    message_id=UUID(message_id),
                )
                validate_assistant_message_parts(
                    decoded,
                    current_pdf_document_id=(
                        metadata.citation_context.current_pdf_document_id
                        if metadata.citation_context is not None
                        else None
                    ),
                    activity_duration_ms=metadata.activity_duration_ms,
                )

        human = rows[human_id]
        assistant = rows[assistant_id]
        assert human.parts_json["parts"][0]["text"] == (
            "  **Prompt** $x$\r\n\U0001f9ee  "
        )
        assert (
            assistant.parts_json["parts"][2]["tool_call_id"] == _OPAQUE_PROVIDER_CALL_ID
        )
        assert assistant.parts_json["parts"][3]["tool_call_id"] == (
            "opaque/provider-error:2"
        )
        assert assistant.parts_json["parts"][3]["state"] == "failed"
        assert assistant.parts_json["parts"][3]["error_text"] == "Search failed"
        for data_part in assistant.parts_json["parts"][4:9]:
            assert "toolCallId" not in data_part["data"]
        assert (
            assistant.parts_json["parts"][-1]["data"]["occurrences"][0]["text_part_id"]
            == f"part-{assistant_id}-9"
        )
        assert assistant.metadata_json["checkpoint_id"] == "cp-1"


def test_message_parts_v2_migration_preserves_mixed_current_v2_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _migrated_database(monkeypatch) as (config, engine):
        command.upgrade(config, "0001_current_schema")
        human_id, assistant_id = _seed_legacy_chat_rows(engine)
        command.upgrade(config, "0005_llm_model_enablement")
        with engine.begin() as connection:
            previous = {
                str(row.id): row.parts_json
                for row in connection.execute(
                    text("SELECT id, parts_json FROM chat_messages")
                ).mappings()
            }
            revision = ScriptDirectory.from_config(config).get_revision(
                "0006_chat_message_parts_v2"
            )
            assert revision is not None
            current_assistant = revision.module._migrate_v1_document(  # noqa: SLF001
                previous[assistant_id],
                message_id=UUID(assistant_id),
                role="ai",
            )
            assert (
                message_parts_to_storage(
                    message_parts_from_storage(
                        current_assistant,
                        message_id=UUID(assistant_id),
                    )
                )
                == current_assistant
            )
            connection.execute(
                text(
                    "UPDATE chat_messages SET parts_json=CAST(:parts AS jsonb) "
                    "WHERE id=:id"
                ),
                {"id": assistant_id, "parts": json.dumps(current_assistant)},
            )

        command.upgrade(config, "0006_chat_message_parts_v2")

        with engine.connect() as connection:
            assert (
                connection.scalar(
                    text("SELECT parts_json FROM chat_messages WHERE id=:id"),
                    {"id": assistant_id},
                )
                == current_assistant
            )
            assert set(
                connection.scalars(
                    text("SELECT message_id FROM _alembic_0006_chat_message_parts_v1")
                )
            ) == {UUID(human_id)}

        command.downgrade(config, "0005_llm_model_enablement")

        with engine.connect() as connection:
            assert (
                connection.scalar(
                    text("SELECT parts_json FROM chat_messages WHERE id=:id"),
                    {"id": human_id},
                )
                == previous[human_id]
            )
            assert (
                connection.scalar(
                    text("SELECT parts_json FROM chat_messages WHERE id=:id"),
                    {"id": assistant_id},
                )
                == current_assistant
            )
            assert (
                "_alembic_0006_chat_message_parts_v1"
                not in inspect(engine).get_table_names()
            )


def test_message_parts_v2_migration_processes_bounded_keyset_batches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _migrated_database(monkeypatch) as (config, engine):
        command.upgrade(config, "0001_current_schema")
        _seed_legacy_chat_rows(engine)
        command.upgrade(config, "0005_llm_model_enablement")
        revision = ScriptDirectory.from_config(config).get_revision(
            "0006_chat_message_parts_v2"
        )
        assert revision is not None
        monkeypatch.setattr(revision.module, "_BACKFILL_BATCH_SIZE", 1)

        command.upgrade(config, "0006_chat_message_parts_v2")

        with engine.connect() as connection:
            assert (
                connection.scalar(
                    text("SELECT count(*) FROM _alembic_0006_chat_message_parts_v1")
                )
                == 2
            )
            assert (
                connection.scalar(
                    text(
                        "SELECT count(*) FROM chat_messages "
                        "WHERE parts_json->>'schema_version' = '2'"
                    )
                )
                == 2
            )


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
                human_id: "prompt x",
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
        human_id: "prompt x",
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


@pytest.mark.parametrize(
    ("corruption", "detail"),
    [
        ("malformed-metadata", "metadata is not an object"),
        ("missing-ui-parts", "metadata has no ui_parts"),
        ("incomplete-tool", "tool part 2 is incomplete"),
        ("invalid-annotation-index", "annotation does not reference text"),
    ],
)
def test_ordered_chat_parts_migration_aborts_contextually_on_invalid_old_layout(
    monkeypatch: pytest.MonkeyPatch,
    corruption: str,
    detail: str,
) -> None:
    with _migrated_database(monkeypatch) as (config, engine):
        command.upgrade(config, "0001_current_schema")
        _, assistant_id = _seed_legacy_chat_rows(
            engine,
            legacy_corruption=corruption,
        )

        with pytest.raises(RuntimeError, match=rf"{assistant_id}.*{detail}"):
            command.upgrade(config, "0002_promote_chat_message_parts")


@pytest.mark.parametrize(
    "corruption",
    [
        "duplicate-part-id",
        "unsupported-version",
        "missing-annotation-reference",
        "malformed-source-geometry",
        "incomplete-line-identity",
        "non-strict-nested-integer",
        "metadata-ui-parts",
        "citation-parts-mismatch",
        "reasoning-duration-no-aggregate",
        "reasoning-duration-exceeds-aggregate",
        "timed-reasoning-missing-duration",
        "aggregate-without-activity",
        "canonical-v2-citation-mismatch",
    ],
)
def test_message_parts_v2_forward_migration_aborts_atomically_and_contextually(
    monkeypatch: pytest.MonkeyPatch,
    corruption: str,
) -> None:
    with _migrated_database(monkeypatch) as (config, engine):
        command.upgrade(config, "0001_current_schema")
        human_id, assistant_id = _seed_legacy_chat_rows(engine)
        command.upgrade(config, "0005_llm_model_enablement")

        with engine.begin() as connection:
            row = (
                connection.execute(
                    text(
                        "SELECT parts_json, metadata_json FROM chat_messages "
                        "WHERE id=:id"
                    ),
                    {"id": assistant_id},
                )
                .mappings()
                .one()
            )
            parts = deepcopy(row.parts_json)
            metadata = deepcopy(row.metadata_json)
            if corruption == "duplicate-part-id":
                parts["parts"][1]["id"] = parts["parts"][0]["id"]
            elif corruption == "unsupported-version":
                parts["schema_version"] = 99
            elif corruption == "missing-annotation-reference":
                parts["parts"][-1]["data"]["occurrences"][0]["text_part_id"] = (
                    "missing-text-part"
                )
            elif corruption == "malformed-source-geometry":
                parts["parts"][4]["data"]["target"]["regions"][0]["bbox_2d"] = [
                    1.0,
                    2.0,
                    1.0,
                    4.0,
                ]
            elif corruption == "incomplete-line-identity":
                parts["parts"][4]["data"]["target"] = {
                    "kind": "lines",
                    "regions": [
                        {
                            "page_index": 2,
                            "bbox_2d": [1.0, 2.0, 3.0, 4.0],
                            "line_index": 1,
                        }
                    ],
                }
            elif corruption == "non-strict-nested-integer":
                parts["parts"][4]["data"]["statementIndex"] = 4.0
            elif corruption == "metadata-ui-parts":
                metadata["ui_parts"] = []
            elif corruption == "citation-parts-mismatch":
                metadata.pop("citation_context")
            elif corruption == "reasoning-duration-no-aggregate":
                metadata.pop("activity_duration_ms")
            elif corruption == "reasoning-duration-exceeds-aggregate":
                metadata["activity_duration_ms"] = 2
            elif corruption == "timed-reasoning-missing-duration":
                parts["parts"][1].pop("duration_ms")
            elif corruption == "aggregate-without-activity":
                parts = {
                    "schema_version": 1,
                    "parts": [
                        {
                            "id": f"part-{assistant_id}-0",
                            "type": "text",
                            "text": "No activity",
                            "state": "completed",
                        }
                    ],
                }
                metadata = {"activity_duration_ms": 3}
            else:
                revision = ScriptDirectory.from_config(config).get_revision(
                    "0006_chat_message_parts_v2"
                )
                assert revision is not None
                parts = revision.module._migrate_v1_document(  # noqa: SLF001
                    parts,
                    message_id=UUID(assistant_id),
                    role="ai",
                )
                metadata.pop("citation_context")
            connection.execute(
                text(
                    "UPDATE chat_messages SET parts_json=CAST(:parts AS jsonb), "
                    "metadata_json=CAST(:metadata AS jsonb) WHERE id=:id"
                ),
                {
                    "id": assistant_id,
                    "parts": json.dumps(parts),
                    "metadata": json.dumps(metadata),
                },
            )

        with pytest.raises(RuntimeError, match=assistant_id):
            command.upgrade(config, "0006_chat_message_parts_v2")

        with engine.connect() as connection:
            assert (
                connection.scalar(text("SELECT version_num FROM alembic_version"))
                == "0005_llm_model_enablement"
            )
            expected_v2_rows = (
                1 if corruption == "canonical-v2-citation-mismatch" else 0
            )
            assert (
                connection.scalar(
                    text(
                        "SELECT count(*) FROM chat_messages "
                        "WHERE parts_json->>'schema_version' = '2'"
                    )
                )
                == expected_v2_rows
            )


def test_message_parts_v2_downgrade_restores_provably_lossless_v1_documents(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _migrated_database(monkeypatch) as (config, engine):
        command.upgrade(config, "0001_current_schema")
        human_id, assistant_id = _seed_legacy_chat_rows(engine)
        command.upgrade(config, "0005_llm_model_enablement")
        assistant_v1 = {
            "schema_version": 1,
            "parts": [
                {
                    "id": f"part-{assistant_id}-0",
                    "type": "text",
                    "text": "Lossless assistant",
                    "state": "completed",
                }
            ],
        }
        with engine.begin() as connection:
            connection.execute(
                text(
                    "UPDATE chat_messages SET parts_json=CAST(:parts AS jsonb), "
                    "metadata_json=CAST(:metadata AS jsonb) WHERE id=:id"
                ),
                {
                    "id": assistant_id,
                    "parts": json.dumps(assistant_v1),
                    "metadata": json.dumps({"checkpoint_id": "cp-1"}),
                },
            )
            original = {
                str(row.id): row.parts_json
                for row in connection.execute(
                    text("SELECT id, parts_json FROM chat_messages")
                ).mappings()
            }

        command.upgrade(config, "0006_chat_message_parts_v2")
        command.downgrade(config, "0005_llm_model_enablement")

        with engine.connect() as connection:
            restored = {
                str(row.id): row.parts_json
                for row in connection.execute(
                    text("SELECT id, parts_json FROM chat_messages")
                ).mappings()
            }
        assert restored == original
        assert restored[human_id]["schema_version"] == 1
        assert restored[assistant_id] == assistant_v1


def test_message_parts_v2_downgrade_rejects_changed_converted_document(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _migrated_database(monkeypatch) as (config, engine):
        command.upgrade(config, "0001_current_schema")
        human_id, assistant_id = _seed_legacy_chat_rows(engine)
        command.upgrade(config, "0006_chat_message_parts_v2")
        with engine.begin() as connection:
            current = connection.scalar(
                text("SELECT parts_json FROM chat_messages WHERE id=:id"),
                {"id": assistant_id},
            )
            current["parts"][0]["text"] = "Changed after migration"
            connection.execute(
                text(
                    "UPDATE chat_messages SET parts_json=CAST(:parts AS jsonb) "
                    "WHERE id=:id"
                ),
                {"id": assistant_id, "parts": json.dumps(current)},
            )

        with pytest.raises(RuntimeError, match=rf"{assistant_id}.*changed after"):
            command.downgrade(config, "0005_llm_model_enablement")

        with engine.connect() as connection:
            assert (
                connection.scalar(text("SELECT version_num FROM alembic_version"))
                == "0006_chat_message_parts_v2"
            )
            assert (
                connection.scalar(
                    text(
                        "SELECT parts_json->>'schema_version' FROM chat_messages "
                        "WHERE id=:id"
                    ),
                    {"id": assistant_id},
                )
                == "2"
            )
            assert set(
                connection.scalars(
                    text("SELECT message_id FROM _alembic_0006_chat_message_parts_v1")
                )
            ) == {UUID(human_id), UUID(assistant_id)}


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
        assert rows[human_id].content == "  **Prompt** $x$\r\n\U0001f9ee  "
        restored = rows[assistant_id].metadata_json["ui_parts"]
        assert restored[0]["state"] == "done"
        assert restored[2]["state"] == "output-available"
        assert restored[2]["toolCallId"] == _OPAQUE_PROVIDER_CALL_ID
        assert "tool_call_id" not in restored[2]
        assert restored[-1]["data"]["occurrences"][0]["text_part_index"] == 9
        assert "id" not in restored[-1]
