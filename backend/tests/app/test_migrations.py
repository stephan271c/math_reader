from __future__ import annotations

from pathlib import Path

from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, inspect

from app.core.config import get_settings


def test_alembic_upgrade_creates_scaffold_tables(tmp_path: Path, monkeypatch) -> None:
    database_path = tmp_path / "migration.sqlite3"
    monkeypatch.setenv("SYNC_DATABASE_URL", f"sqlite:///{database_path}")
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{database_path}")
    get_settings.cache_clear()

    config = Config("alembic.ini")
    command.upgrade(config, "head")

    inspector = inspect(create_engine(f"sqlite:///{database_path}"))
    tables = set(inspector.get_table_names())
    assert {
        "projects",
        "documents",
        "project_documents",
        "document_artifacts",
        "document_chunks",
        "chat_threads",
        "chat_messages",
    }.issubset(tables)
    project_columns = {column["name"] for column in inspector.get_columns("projects")}
    assert "description" not in project_columns
