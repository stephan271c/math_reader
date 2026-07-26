"""Shared infrastructure for focused Alembic migration tests."""

from __future__ import annotations

import importlib.util
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType

from alembic.config import Config
import pytest
from sqlalchemy import create_engine
from sqlalchemy.engine import Engine

from app.core.config import get_settings


def load_migration_module(filename: str) -> ModuleType:
    path = Path("alembic/versions") / filename
    spec = importlib.util.spec_from_file_location(f"test_migration_{path.stem}", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@contextmanager
def migration_database(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    filename: str,
) -> Iterator[tuple[Path, Config, Engine]]:
    database_path = tmp_path / filename
    with monkeypatch.context() as migration_env:
        migration_env.setenv("SYNC_DATABASE_URL", f"sqlite:///{database_path}")
        migration_env.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{database_path}")
        get_settings.cache_clear()

        config = Config("alembic.ini")
        engine = create_engine(f"sqlite:///{database_path}")
        try:
            yield database_path, config, engine
        finally:
            engine.dispose()
    get_settings.cache_clear()
