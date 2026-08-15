from __future__ import annotations

from pathlib import Path
from uuid import uuid4

from alembic import command
import pytest
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError

from tests.app.db.migration_test_support import migration_database


def test_wikipedia_index_migration_admits_rows_and_downgrade_discards_them(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with migration_database(tmp_path, monkeypatch, "wikipedia-index.sqlite3") as (
        _,
        config,
        engine,
    ):
        command.upgrade(config, "0067_stable_thread_anchor")
        command.stamp(config, "0068_statement_extraction_lease")
        command.upgrade(config, "0075_index_wikipedia")
        document_id = str(uuid4())
        with engine.begin() as connection:
            connection.execute(
                text(
                    "INSERT INTO external_source_documents "
                    "(id, source, source_key, public_id, title, normalized_title, "
                    "canonical_url, raw_source, markdown, content_hash, "
                    "parser_version, chunker_version, embedding_fingerprint) VALUES "
                    "(:id, 'wikipedia', 'A/Group', :public_id, 'Group', 'group', "
                    "'https://en.wikipedia.org/wiki/Group', '<p>Group</p>', "
                    "'Group', :content_hash, 'parser', 'chunker', 'embedding')"
                ),
                {
                    "id": document_id,
                    "public_id": "x" * 43,
                    "content_hash": "a" * 64,
                },
            )

        command.downgrade(config, "0074_external_source_sync")

        with engine.connect() as connection:
            count = connection.scalar(
                text(
                    "SELECT COUNT(*) FROM external_source_documents "
                    "WHERE source = 'wikipedia'"
                )
            )
            with pytest.raises(IntegrityError, match="CHECK constraint failed"):
                connection.execute(
                    text(
                        "INSERT INTO external_source_documents "
                        "(id, source, source_key, public_id, title, normalized_title, "
                        "canonical_url, raw_source, markdown, content_hash, "
                        "parser_version, chunker_version, embedding_fingerprint) VALUES "
                        "(:id, 'wikipedia', 'A/Ring', :public_id, 'Ring', 'ring', "
                        "'https://en.wikipedia.org/wiki/Ring', '<p>Ring</p>', "
                        "'Ring', :content_hash, 'parser', 'chunker', 'embedding')"
                    ),
                    {
                        "id": str(uuid4()),
                        "public_id": "y" * 43,
                        "content_hash": "b" * 64,
                    },
                )
        assert count == 0
