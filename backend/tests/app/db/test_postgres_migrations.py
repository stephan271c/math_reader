from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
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
from tests.app.db.production_schema_contract import capture_postgres_catalog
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
        assert "_alembic_0006_chat_message_parts_v1" not in inspector.get_table_names()
        with engine.connect() as connection:
            assert connection.scalar(
                text("SELECT version_num FROM alembic_version")
            ) == (ScriptDirectory.from_config(config).get_current_head())
            # The baseline owns five providers and 0003 adds six sparse-catalog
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


def test_fresh_head_and_explicit_0001_to_head_catalogs_are_identical(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _migrated_database(monkeypatch) as (config, engine):
        command.upgrade(config, "head")
        with engine.connect() as connection:
            fresh_head = capture_postgres_catalog(connection)

    with _migrated_database(monkeypatch) as (config, engine):
        command.upgrade(config, "0001_current_schema")
        command.upgrade(config, "head")
        with engine.connect() as connection:
            upgraded_0001 = capture_postgres_catalog(connection)

    assert upgraded_0001 == fresh_head


def _seed_legacy_chat_rows(
    engine: Engine,
    *,
    malformed: bool = False,
    malformed_data: bool = False,
    legacy_corruption: str | None = None,
    legacy_terminal_compaction: bool = False,
) -> tuple[str, str]:
    project_id = str(uuid4())
    thread_id = str(uuid4())
    # Keep the valid human row ahead of the corruptible assistant row so abort
    # tests exercise rollback after at least one row update was attempted.
    human_id = "00000000-0000-4000-8000-000000000001"
    assistant_id = "ffffffff-ffff-4fff-bfff-ffffffffffff"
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
                "toolCallId": "source-call-statement",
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
                "toolCallId": "source-call-read",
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
                "toolCallId": "source-call-external",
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
    elif legacy_corruption == "duplicate-part-id":
        assistant_parts[5]["id"] = assistant_parts[4]["id"]
    elif legacy_corruption == "invalid-data-correlation":
        assistant_parts[4]["data"]["toolCallId"] = ""
    elif legacy_corruption == "empty-annotation-interval":
        assistant_parts[-1]["data"]["occurrences"][0]["end_utf16"] = 0
    elif legacy_corruption == "reversed-annotation-interval":
        assistant_parts[-1]["data"]["occurrences"][0]["start_utf16"] = 5
        assistant_parts[-1]["data"]["occurrences"][0]["end_utf16"] = 4
    elif legacy_corruption == "integral-float-annotation-offset":
        assistant_parts[-1]["data"]["occurrences"][0]["start_utf16"] = 0.0
    elif legacy_corruption == "integral-float-page-index":
        assistant_parts[4]["data"]["target"]["pageIndices"][0] = 2.0
    assistant_metadata: object = {
        "checkpoint_id": "cp-1",
        "citation_context": {"current_pdf_document_id": str(uuid4())},
        "activity_duration_ms": 3,
        "context_snapshot": {
            "thread_id": thread_id,
            "canonical_revision": 1,
            "provider_slug": "openai",
            "remote_model_id": "migration-model",
            "context_limit_tokens": 100_000,
            "used_tokens": 25,
            "remaining_tokens": 99_975,
            "effective_compaction_threshold_tokens": 90_000,
            "compaction_threshold_source": "default",
            "breakdown": {
                "input_tokens": 20,
                "reasoning_tokens": 0,
                "tool_call_tokens": 0,
                "output_tokens": 5,
            },
            "accounting_provenance": "authoritative",
            "updated_at": "2026-09-01T12:00:00Z",
        },
        "ui_parts": assistant_parts,
    }
    assert isinstance(assistant_metadata, dict)
    context_snapshot = assistant_metadata["context_snapshot"]
    assert isinstance(context_snapshot, dict)
    if legacy_terminal_compaction:
        context_snapshot["last_compaction"] = {
            "status": "succeeded",
            "before_tokens": 80,
            "after_tokens": 25,
            "generation": 7,
            "updated_at": "2026-09-01T11:59:00Z",
        }
    if legacy_corruption == "inconsistent-context-accounting":
        breakdown = context_snapshot["breakdown"]
        assert isinstance(breakdown, dict)
        breakdown["output_tokens"] = 4
    elif legacy_corruption == "invalid-context-remainder":
        context_snapshot["remaining_tokens"] = 99_974
    elif legacy_corruption == "invalid-context-threshold":
        context_snapshot["effective_compaction_threshold_tokens"] = 100_001
    elif legacy_corruption == "non-strict-context-integer":
        context_snapshot["used_tokens"] = 25.0
    elif legacy_corruption == "integral-float-activity-duration":
        assistant_metadata["activity_duration_ms"] = 3.0
    elif legacy_corruption == "nonintegral-float-activity-duration":
        assistant_metadata["activity_duration_ms"] = 3.5
    elif legacy_corruption == "boolean-activity-duration":
        assistant_metadata["activity_duration_ms"] = True
    if legacy_corruption == "missing-ui-parts":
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

        command.upgrade(config, "0002_chat_message_parts_v2")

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
            assert human.parts_json["schema_version"] == 2
            assert assistant.parts_json["schema_version"] == 2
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
            assert assistant.metadata_json["context_snapshot"]["provider_slug"] == (
                "openai"
            )
            assert "ui_parts" not in assistant.metadata_json
            assert "content" not in {
                column["name"]
                for column in inspect(engine).get_columns("chat_messages")
            }
            for message_id, row in rows.items():
                message_parts_from_storage(
                    row.parts_json,
                    message_id=UUID(message_id),
                )
            assistant_metadata_from_storage(
                assistant.metadata_json,
                message_id=UUID(assistant_id),
            )


def test_ordered_chat_parts_migration_normalizes_legacy_terminal_compaction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _migrated_database(monkeypatch) as (config, engine):
        command.upgrade(config, "0001_current_schema")
        _, assistant_id = _seed_legacy_chat_rows(
            engine,
            legacy_terminal_compaction=True,
        )

        command.upgrade(config, "0002_chat_message_parts_v2")

        with engine.connect() as connection:
            metadata = connection.scalar(
                text("SELECT metadata_json FROM chat_messages WHERE id=:id"),
                {"id": assistant_id},
            )
        assert metadata["context_snapshot"]["last_compaction"] == {
            "before_tokens": 80,
            "after_tokens": 25,
            "updated_at": "2026-09-01T11:59:00Z",
        }
        decoded = assistant_metadata_from_storage(
            metadata,
            message_id=UUID(assistant_id),
        )
        assert decoded.context_snapshot is not None
        assert decoded.context_snapshot.last_compaction is not None
        assert decoded.context_snapshot.last_compaction.before_tokens == 80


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
        assert assistant.parts_json["parts"][4]["data"]["toolCallId"] == (
            "source-call-statement"
        )
        assert "toolCallId" not in assistant.parts_json["parts"][5]["data"]
        assert assistant.parts_json["parts"][6]["data"]["toolCallId"] == (
            "source-call-read"
        )
        assert "toolCallId" not in assistant.parts_json["parts"][7]["data"]
        assert assistant.parts_json["parts"][8]["data"]["toolCallId"] == (
            "source-call-external"
        )
        assert (
            assistant.parts_json["parts"][-1]["data"]["occurrences"][0]["text_part_id"]
            == f"part-{assistant_id}-9"
        )
        assert assistant.metadata_json["checkpoint_id"] == "cp-1"


def test_chat_message_search_migration_backfills_canonical_text_and_bm25_index(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _migrated_database(monkeypatch) as (config, engine):
        command.upgrade(config, "0001_current_schema")
        human_id, assistant_id = _seed_legacy_chat_rows(engine)
        command.upgrade(config, "0002_chat_message_parts_v2")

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


def test_chat_message_search_migration_replays_frozen_v2_projection(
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
            "0002_chat_message_parts_v2"
        )
        assert revision is not None
        assert "project_stored_chat_message_search" not in vars(revision.module)
        assert "normalize_search_text" not in vars(revision.module)
        command.upgrade(config, "0001_current_schema")
        human_id, assistant_id = _seed_legacy_chat_rows(engine)
        command.upgrade(config, "0002_chat_message_parts_v2")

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
        command.upgrade(config, "0002_chat_message_parts_v2")
        with engine.begin() as connection:
            connection.execute(
                text(
                    "INSERT INTO llm_provider_models "
                    "(provider_slug, remote_model_id, display_name, "
                    "capability_hints, discovery_source) "
                    "VALUES ('openai', 'legacy-enabled', 'Legacy', "
                    "CAST(:facts AS jsonb), 'remote')"
                ),
                {"facts": '{"schema_version":1,"reasoning_control":null}'},
            )
            connection.execute(
                text(
                    "INSERT INTO llm_provider_models "
                    "(provider_slug, remote_model_id, display_name, "
                    "capability_hints, discovery_source) "
                    "VALUES ('openai', 'gpt-5-pro', 'GPT-5 Pro', "
                    "CAST(:facts AS jsonb), 'remote')"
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
            connection.execute(
                text(
                    "INSERT INTO llm_task_selections "
                    "(task_kind, provider_slug, remote_model_id, reasoning_effort) "
                    "VALUES ('subagent_default', 'openai', 'legacy-enabled', 'high')"
                )
            )
            selections_before = [
                tuple(row)
                for row in connection.execute(
                    text(
                        "SELECT task_kind, provider_slug, remote_model_id, "
                        "reasoning_effort FROM llm_task_selections "
                        "ORDER BY task_kind"
                    )
                )
            ]
            provider_before = tuple(
                connection.execute(
                    text(
                        "SELECT slug, display_name, adapter_family, "
                        "default_base_url, discovery_capability "
                        "FROM llm_providers WHERE slug = 'openai'"
                    )
                ).one()
            )
            model_before = tuple(
                connection.execute(
                    text(
                        "SELECT provider_slug, remote_model_id, display_name, "
                        "capability_hints, discovery_source "
                        "FROM llm_provider_models WHERE provider_slug = 'openai' "
                        "AND remote_model_id = 'legacy-enabled'"
                    )
                ).one()
            )

        command.upgrade(config, "0003_llm_model_catalog")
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
            assert (
                connection.scalar(
                    text(
                        "SELECT count(*) FROM llm_provider_models "
                        "WHERE provider_slug = 'deepseek' "
                        "AND remote_model_id = 'deepseek-chat'"
                    )
                )
                == 1
            )
            assert (
                tuple(
                    connection.execute(
                        text(
                            "SELECT slug, display_name, adapter_family, "
                            "default_base_url, discovery_capability "
                            "FROM llm_providers WHERE slug = 'openai'"
                        )
                    ).one()
                )
                == provider_before
            )
            assert (
                tuple(
                    connection.execute(
                        text(
                            "SELECT provider_slug, remote_model_id, display_name, "
                            "capability_hints, discovery_source "
                            "FROM llm_provider_models WHERE provider_slug = 'openai' "
                            "AND remote_model_id = 'legacy-enabled'"
                        )
                    ).one()
                )
                == model_before
            )
            assert [
                tuple(row)
                for row in connection.execute(
                    text(
                        "SELECT task_kind, provider_slug, remote_model_id, "
                        "reasoning_effort FROM llm_task_selections "
                        "ORDER BY task_kind"
                    )
                )
            ] == selections_before

        command.downgrade(config, "0002_chat_message_parts_v2")
        with engine.connect() as connection:
            assert [
                tuple(row)
                for row in connection.execute(
                    text(
                        "SELECT task_kind, provider_slug, remote_model_id, "
                        "reasoning_effort FROM llm_task_selections "
                        "ORDER BY task_kind"
                    )
                )
            ] == selections_before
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
            assert "api_protocol" not in {
                column["name"]
                for column in inspect(engine).get_columns("llm_provider_models")
            }
            assert (
                connection.scalar(
                    text(
                        "SELECT count(*) FROM llm_provider_models "
                        "WHERE provider_slug = 'deepseek'"
                    )
                )
                == 0
            )
            assert (
                connection.scalar(
                    text(
                        "SELECT count(*) FROM llm_provider_models "
                        "WHERE provider_slug = 'openai' "
                        "AND remote_model_id = 'legacy-enabled'"
                    )
                )
                == 1
            )
            assert (
                tuple(
                    connection.execute(
                        text(
                            "SELECT slug, display_name, adapter_family, "
                            "default_base_url, discovery_capability "
                            "FROM llm_providers WHERE slug = 'openai'"
                        )
                    ).one()
                )
                == provider_before
            )
            assert (
                tuple(
                    connection.execute(
                        text(
                            "SELECT provider_slug, remote_model_id, display_name, "
                            "capability_hints, discovery_source "
                            "FROM llm_provider_models WHERE provider_slug = 'openai' "
                            "AND remote_model_id = 'legacy-enabled'"
                        )
                    ).one()
                )
                == model_before
            )

        command.upgrade(config, "0003_llm_model_catalog")
        with engine.connect() as connection:
            assert [
                tuple(row)
                for row in connection.execute(
                    text(
                        "SELECT task_kind, provider_slug, remote_model_id, "
                        "reasoning_effort FROM llm_task_selections "
                        "ORDER BY task_kind"
                    )
                )
            ] == selections_before
            assert (
                connection.scalar(
                    text(
                        "SELECT count(*) FROM llm_provider_models "
                        "WHERE provider_slug = 'deepseek' "
                        "AND remote_model_id = 'deepseek-chat' "
                        "AND discovery_source = 'retained' AND enabled"
                    )
                )
                == 1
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
                tuple(
                    connection.execute(
                        text(
                            "SELECT slug, display_name, adapter_family, "
                            "default_base_url, discovery_capability "
                            "FROM llm_providers WHERE slug = 'openai'"
                        )
                    ).one()
                )
                == provider_before
            )
            assert (
                tuple(
                    connection.execute(
                        text(
                            "SELECT provider_slug, remote_model_id, display_name, "
                            "capability_hints, discovery_source "
                            "FROM llm_provider_models WHERE provider_slug = 'openai' "
                            "AND remote_model_id = 'legacy-enabled'"
                        )
                    ).one()
                )
                == model_before
            )


def test_llm_model_catalog_migration_preserves_model_and_task_selection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _migrated_database(monkeypatch) as (config, engine):
        command.upgrade(config, "0002_chat_message_parts_v2")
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

        command.upgrade(config, "0003_llm_model_catalog")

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
            command.upgrade(config, "0002_chat_message_parts_v2")


def test_ordered_chat_parts_migration_aborts_on_malformed_nested_data(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _migrated_database(monkeypatch) as (config, engine):
        command.upgrade(config, "0001_current_schema")
        _seed_legacy_chat_rows(engine, malformed_data=True)

        with pytest.raises(RuntimeError, match="frozen storage schema"):
            command.upgrade(config, "0002_chat_message_parts_v2")


@pytest.mark.parametrize(
    ("corruption", "detail"),
    [
        ("malformed-metadata", "metadata is not an object"),
        ("missing-ui-parts", "metadata has no ui_parts"),
        ("incomplete-tool", "tool part 2 is incomplete"),
        ("invalid-annotation-index", "annotation reference is missing or forward"),
        ("duplicate-part-id", "duplicate or invalid ID"),
        ("invalid-data-correlation", "frozen storage schema"),
        ("empty-annotation-interval", "frozen storage schema"),
        ("reversed-annotation-interval", "annotation interval is invalid"),
        (
            "inconsistent-context-accounting",
            "context breakdown does not sum to used tokens",
        ),
        (
            "invalid-context-remainder",
            "context remaining tokens do not match the bounded remainder",
        ),
        (
            "invalid-context-threshold",
            "context compaction threshold exceeds the context limit",
        ),
        ("non-strict-context-integer", "frozen storage schema"),
        ("integral-float-activity-duration", "frozen storage schema"),
        ("nonintegral-float-activity-duration", "frozen storage schema"),
        ("boolean-activity-duration", "frozen storage schema"),
        ("integral-float-annotation-offset", "frozen storage schema"),
        ("integral-float-page-index", "frozen storage schema"),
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
        with engine.connect() as connection:
            before = (
                connection.execute(
                    text(
                        "SELECT id, content, metadata_json FROM chat_messages "
                        "ORDER BY canonical_index"
                    )
                )
                .mappings()
                .all()
            )

        with pytest.raises(RuntimeError, match=rf"{assistant_id}.*{detail}"):
            command.upgrade(config, "0002_chat_message_parts_v2")

        with engine.connect() as connection:
            assert (
                connection.scalar(text("SELECT version_num FROM alembic_version"))
                == "0001_current_schema"
            )
            columns = {
                column["name"]
                for column in inspect(engine).get_columns("chat_messages")
            }
            assert "content" in columns
            assert "parts_json" not in columns
            assert "search_text" not in columns
            after = (
                connection.execute(
                    text(
                        "SELECT id, content, metadata_json FROM chat_messages "
                        "ORDER BY canonical_index"
                    )
                )
                .mappings()
                .all()
            )
        assert after == before


def test_ordered_chat_parts_migration_downgrade_restores_legacy_spelling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _migrated_database(monkeypatch) as (config, engine):
        command.upgrade(config, "0001_current_schema")
        human_id, assistant_id = _seed_legacy_chat_rows(engine)
        command.upgrade(config, "0002_chat_message_parts_v2")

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
        assert restored[4]["data"]["toolCallId"] == "source-call-statement"
        assert "toolCallId" not in restored[5]["data"]
        assert restored[6]["data"]["toolCallId"] == "source-call-read"
        assert "toolCallId" not in restored[7]["data"]
        assert restored[8]["data"]["toolCallId"] == "source-call-external"
        assert restored[-1]["data"]["occurrences"][0]["text_part_index"] == 9
        assert "id" not in restored[-1]


def test_chat_parts_downgrade_rejects_nonlowerable_shape_before_schema_mutation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _migrated_database(monkeypatch) as (config, engine):
        command.upgrade(config, "0001_current_schema")
        human_id, _ = _seed_legacy_chat_rows(engine)
        command.upgrade(config, "0002_chat_message_parts_v2")
        with engine.begin() as connection:
            parts = connection.scalar(
                text("SELECT parts_json FROM chat_messages WHERE id=:id"),
                {"id": human_id},
            )
            parts["parts"].append(
                {
                    "id": f"part-{human_id}-1",
                    "type": "text",
                    "text": "Second human part",
                    "state": "completed",
                }
            )
            connection.execute(
                text(
                    "UPDATE chat_messages SET parts_json=CAST(:parts AS jsonb) "
                    "WHERE id=:id"
                ),
                {"id": human_id, "parts": json.dumps(parts)},
            )

        with pytest.raises(RuntimeError, match=rf"{human_id}.*exactly one text"):
            command.downgrade(config, "0001_current_schema")

        assert "content" not in {
            column["name"] for column in inspect(engine).get_columns("chat_messages")
        }
        with engine.connect() as connection:
            assert (
                connection.scalar(text("SELECT version_num FROM alembic_version"))
                == "0002_chat_message_parts_v2"
            )
