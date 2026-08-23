from __future__ import annotations

from pathlib import Path
from base64 import urlsafe_b64encode
from hashlib import sha256
from uuid import uuid4

from alembic import command
import pytest
from sqlalchemy import inspect, text
from sqlalchemy.exc import IntegrityError

from tests.app.db.migration_test_support import migration_database


def _legacy_public_id(source: str, source_key: str) -> str:
    digest = sha256(f"{source}\0{source_key}".encode()).digest()
    return urlsafe_b64encode(digest).decode("ascii").rstrip("=")


def test_external_source_public_id_migration_backfills_and_round_trips_sqlite(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with migration_database(
        tmp_path, monkeypatch, "external-source-public-id.sqlite3"
    ) as (
        _,
        config,
        engine,
    ):
        command.upgrade(config, "0067_stable_thread_anchor")
        command.stamp(config, "0068_statement_extraction_lease")
        command.upgrade(config, "0071_external_sources")
        first_id = uuid4().hex
        second_id = uuid4().hex
        with engine.begin() as connection:
            for document_id, source_key in (
                (first_id, "pages/fixture-sheaf.md"),
                (second_id, "pages/topos.md"),
            ):
                connection.execute(
                    text(
                        "INSERT INTO external_source_documents "
                        "(id, source, source_key, title, normalized_title, "
                        "canonical_url, raw_source, markdown) VALUES "
                        "(:id, 'nlab', :source_key, :source_key, :source_key, "
                        "'https://example.test', 'raw', 'markdown')"
                    ),
                    {"id": document_id, "source_key": source_key},
                )

        command.upgrade(config, "0072_external_source_public_id")

        columns = {
            column["name"]: column
            for column in inspect(engine).get_columns("external_source_documents")
        }
        assert columns["public_id"]["nullable"] is False
        with engine.begin() as connection:
            rows = connection.execute(
                text(
                    "SELECT source_key, public_id FROM external_source_documents "
                    "ORDER BY source_key"
                )
            ).all()
        assert rows == [
            (
                "pages/fixture-sheaf.md",
                _legacy_public_id("nlab", "pages/fixture-sheaf.md"),
            ),
            (
                "pages/topos.md",
                _legacy_public_id("nlab", "pages/topos.md"),
            ),
        ]
        assert rows[0][1] != rows[1][1]
        assert all(len(row[1]) == 43 for row in rows)
        assert all("pages" not in row[1] for row in rows)

        with pytest.raises(IntegrityError):
            with engine.begin() as connection:
                connection.execute(
                    text(
                        "INSERT INTO external_source_documents "
                        "(id, source, source_key, public_id, title, normalized_title, "
                        "canonical_url, raw_source, markdown) VALUES "
                        "(:id, 'nlab', 'different.md', :public_id, 'Different', "
                        "'different', 'https://example.test', 'raw', 'markdown')"
                    ),
                    {"id": uuid4().hex, "public_id": rows[0][1]},
                )

        command.downgrade(config, "0071_external_sources")
        assert "public_id" not in {
            column["name"]
            for column in inspect(engine).get_columns("external_source_documents")
        }


def test_external_source_public_id_is_stable_and_source_qualified() -> None:
    first = _legacy_public_id("nlab", "pages/fixture-sheaf.md")

    assert first == _legacy_public_id("nlab", "pages/fixture-sheaf.md")
    assert first != _legacy_public_id("stacks", "pages/fixture-sheaf.md")
