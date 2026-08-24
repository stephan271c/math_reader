from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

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
