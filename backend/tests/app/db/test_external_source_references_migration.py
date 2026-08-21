from __future__ import annotations

from pathlib import Path
from uuid import uuid4

from alembic import command
import pytest
from sqlalchemy import inspect, text

from tests.app.db.migration_test_support import migration_database


def test_external_source_reference_migration_clears_derived_index_rows(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with migration_database(
        tmp_path,
        monkeypatch,
        "external-source-references.sqlite3",
    ) as (_, config, engine):
        command.upgrade(config, "0067_stable_thread_anchor")
        command.stamp(config, "0068_statement_extraction_lease")
        command.upgrade(config, "0077_external_source_labels")
        document_id = uuid4().hex
        with engine.begin() as connection:
            connection.execute(
                text(
                    "INSERT INTO external_source_sync_states "
                    "(source, upstream_commit, status) VALUES "
                    "('nlab', 'old-revision', 'idle')"
                )
            )
            connection.execute(
                text(
                    "INSERT INTO external_source_documents "
                    "(id, source, source_key, public_id, title, normalized_title, "
                    "canonical_url, raw_source, markdown, content_hash, "
                    "parser_version, chunker_version, embedding_fingerprint) VALUES "
                    "(:id, 'nlab', 'pages/1/content.md', :public_id, 'Page', 'page', "
                    "'https://ncatlab.org/nlab/show/Page', 'raw', 'markdown', "
                    ":content_hash, 'parser-v1', 'chunker-v1', 'old-vector')"
                ),
                {
                    "id": document_id,
                    "public_id": "x" * 43,
                    "content_hash": "a" * 64,
                },
            )
            connection.execute(
                text(
                    "INSERT INTO external_source_search_chunks "
                    "(id, document_id, source, chunk_key, represented_section_keys, "
                    "kind, heading_path, canonical_text, search_text, is_oversized, "
                    "diagnostics) VALUES "
                    "(:id, :document_id, 'nlab', 'lead', '[\"lead\"]', 'lead', "
                    "'[]', 'markdown', 'markdown', 0, '[]')"
                ),
                {"id": uuid4().hex, "document_id": document_id},
            )

        command.upgrade(config, "0078_external_references")

        inspector = inspect(engine)
        chunk_columns = {
            column["name"]
            for column in inspector.get_columns("external_source_search_chunks")
        }
        assert {"model_text", "start_offset", "end_offset", "references_json"} <= (
            chunk_columns
        )
        assert inspector.has_table("external_source_link_occurrences")
        occurrence_columns = {
            column["name"]
            for column in inspector.get_columns("external_source_link_occurrences")
        }
        assert "source_chunk_keys" not in occurrence_columns
        assert "ix_external_source_link_occurrences_target" not in {
            index["name"]
            for index in inspector.get_indexes("external_source_link_occurrences")
        }
        with engine.connect() as connection:
            assert (
                connection.scalar(
                    text("SELECT COUNT(*) FROM external_source_documents")
                )
                == 0
            )
            assert (
                connection.scalar(
                    text(
                        "SELECT upstream_commit FROM external_source_sync_states "
                        "WHERE source = 'nlab'"
                    )
                )
                is None
            )

        command.downgrade(config, "0077_external_source_labels")

        inspector = inspect(engine)
        assert not inspector.has_table("external_source_link_occurrences")
        assert "model_text" not in {
            column["name"]
            for column in inspector.get_columns("external_source_search_chunks")
        }
