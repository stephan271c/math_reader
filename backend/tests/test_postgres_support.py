from __future__ import annotations

import os
from uuid import UUID

import pytest
import sqlalchemy as sa
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine

from app.external_sources.models import ExternalSourceProjectionGeneration
from app.projects.models import Project
import tests.postgres_support as postgres_support

from tests.postgres_support import (
    PostgresTestServiceUnavailable,
    UnsafePostgresTestTarget,
    isolated_postgres_schema,
    preflight_postgres_test_service,
    validated_postgres_test_url,
)


_DIRECT_COMMIT_PROJECT_ID = UUID("6ced7137-f6d5-4658-b50d-b5c32f962704")


async def _postgres_schema_exists(base_url, schema: str) -> bool:
    verification_engine = create_async_engine(
        base_url.set(drivername="postgresql+asyncpg"),
        connect_args={"statement_cache_size": 0},
    )
    try:
        async with verification_engine.connect() as connection:
            return (
                await connection.scalar(
                    text("SELECT 1 FROM pg_namespace WHERE nspname = :schema"),
                    {"schema": schema},
                )
                is not None
            )
    finally:
        await verification_engine.dispose()


@pytest.mark.parametrize(
    "raw_url",
    (
        "",
        "sqlite:///test.db",
        "postgresql+asyncpg://localhost/math_reader",
        "postgresql+asyncpg://localhost/production",
        "postgresql+asyncpg:///math_reader_test",
    ),
)
def test_postgres_target_rejects_missing_ambiguous_or_non_postgres_urls(
    raw_url: str,
) -> None:
    with pytest.raises(UnsafePostgresTestTarget):
        validated_postgres_test_url(raw_url)


def test_postgres_target_accepts_explicit_local_test_database() -> None:
    url = validated_postgres_test_url(
        "postgresql+asyncpg://test-user:test-password@localhost/math_reader_test"
    )

    assert url.get_backend_name() == "postgresql"
    assert url.database == "math_reader_test"
    assert url.host == "localhost"


def test_postgres_target_rejects_remote_host_without_explicit_opt_in(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("ALLOW_REMOTE_POSTGRES_TESTS", raising=False)
    with pytest.raises(UnsafePostgresTestTarget, match="ALLOW_REMOTE"):
        validated_postgres_test_url(
            "postgresql+asyncpg://test-user:test-password@db.example/math_reader_test"
        )


def test_postgres_target_accepts_remote_host_with_explicit_opt_in(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ALLOW_REMOTE_POSTGRES_TESTS", "1")

    url = validated_postgres_test_url(
        "postgresql+asyncpg://test-user:test-password@db.example/math_reader_test"
    )

    assert url.host == "db.example"


def test_postgres_target_validation_never_renders_credentials() -> None:
    secret = "do-not-render-this-password"

    with pytest.raises(UnsafePostgresTestTarget) as exc_info:
        validated_postgres_test_url(
            f"postgresql+asyncpg://user:{secret}@localhost/math_reader"
        )

    assert secret not in str(exc_info.value)


def test_postgres_preflight_rejects_unsupported_major_without_credentials(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class UnsupportedVersionConnection:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def execute(self, statement):
            assert "server_version_num" in str(statement)

            class Result:
                @staticmethod
                def scalar_one() -> int:
                    return 170_000

            return Result()

    class UnsupportedVersionEngine:
        def connect(self):
            return UnsupportedVersionConnection()

        def dispose(self) -> None:
            pass

    monkeypatch.setattr(
        postgres_support,
        "create_engine",
        lambda *args, **kwargs: UnsupportedVersionEngine(),
    )
    secret = "never-render-preflight-password"
    url = validated_postgres_test_url(
        f"postgresql+asyncpg://test-user:{secret}@localhost/math_reader_test"
    )

    with pytest.raises(
        PostgresTestServiceUnavailable,
        match="require repository-supported PostgreSQL 18.*major version 17",
    ) as exc_info:
        preflight_postgres_test_service(url)

    assert secret not in str(exc_info.value)


@pytest.mark.postgres
async def test_direct_postgres_database_commit_is_visible_before_teardown(
    postgres_database,
) -> None:
    async with AsyncSession(postgres_database.engine) as session:
        session.add(
            Project(id=_DIRECT_COMMIT_PROJECT_ID, name="direct fixture reset probe")
        )
        await session.execute(sa.delete(ExternalSourceProjectionGeneration))
        await session.commit()

    async with postgres_database.engine.connect() as connection:
        assert (
            await connection.scalar(
                select(sa.func.count())
                .select_from(Project)
                .where(Project.id == _DIRECT_COMMIT_PROJECT_ID)
            )
            == 1
        )
        assert (
            await connection.scalar(
                select(sa.func.count()).select_from(ExternalSourceProjectionGeneration)
            )
            == 0
        )


@pytest.mark.postgres
async def test_following_direct_postgres_database_starts_canonical(
    postgres_database,
) -> None:
    async with postgres_database.engine.connect() as connection:
        assert (
            await connection.scalar(
                select(sa.func.count())
                .select_from(Project)
                .where(Project.id == _DIRECT_COMMIT_PROJECT_ID)
            )
            == 0
        )
        singleton = (
            await connection.execute(
                select(
                    ExternalSourceProjectionGeneration.id,
                    ExternalSourceProjectionGeneration.generation,
                )
            )
        ).one()

    assert tuple(singleton) == (1, 0)


@pytest.mark.postgres
async def test_application_session_factory_uses_the_isolated_schema(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.core.config import get_settings
    import app.db.session as session_module
    from app.db.session import get_engine, get_session_factory

    original_database_url = os.environ["DATABASE_URL"]
    original_sync_database_url = os.environ["SYNC_DATABASE_URL"]
    original_application_engine_factory = session_module.create_async_engine
    application_engine = None
    application_pool = None
    schema = ""
    base_url = None
    async with isolated_postgres_schema(monkeypatch) as database:
        schema = database.schema
        base_url = database.url
        application_engine = get_engine()
        application_pool = application_engine.sync_engine.pool
        async with get_session_factory()() as session:
            assert (
                await session.scalar(text("SELECT current_schema()")) == database.schema
            )
            assert await session.scalar(text("SELECT count(*) FROM documents")) == 0

    assert os.environ["DATABASE_URL"] == original_database_url
    assert os.environ["SYNC_DATABASE_URL"] == original_sync_database_url
    assert session_module.create_async_engine is original_application_engine_factory
    assert application_engine.sync_engine.pool is not application_pool
    assert str(get_settings().database_url) == original_database_url
    assert get_settings().sync_database_url == original_sync_database_url
    assert get_engine().dialect.name == "postgresql"
    assert get_session_factory().kw["bind"].dialect.name == "postgresql"
    assert base_url is not None
    assert not await _postgres_schema_exists(base_url, schema)


@pytest.mark.postgres
async def test_postgres_schema_failure_cleanup_restores_process_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.core.config import get_settings
    import app.db.session as session_module
    from app.db.session import get_engine, get_session_factory

    original_database_url = os.environ["DATABASE_URL"]
    original_sync_database_url = os.environ["SYNC_DATABASE_URL"]
    original_application_engine_factory = session_module.create_async_engine
    application_engines = []
    application_pools = []
    schema = ""
    base_url = None
    with pytest.raises(RuntimeError, match="probe body failure"):
        async with isolated_postgres_schema(monkeypatch) as database:
            schema = database.schema
            base_url = database.url
            assert (
                session_module.create_async_engine
                is not original_application_engine_factory
            )

            first_engine = get_engine()
            application_engines.append(first_engine)
            application_pools.append(first_engine.sync_engine.pool)
            async with get_session_factory()() as session:
                assert await session.scalar(text("SELECT current_schema()")) == schema

            get_session_factory.cache_clear()
            get_engine.cache_clear()
            second_engine = get_engine()
            application_engines.append(second_engine)
            application_pools.append(second_engine.sync_engine.pool)
            async with get_session_factory()() as session:
                assert await session.scalar(text("SELECT current_schema()")) == schema
            raise RuntimeError("probe body failure")

    assert os.environ["DATABASE_URL"] == original_database_url
    assert os.environ["SYNC_DATABASE_URL"] == original_sync_database_url
    assert session_module.create_async_engine is original_application_engine_factory
    assert all(
        engine.sync_engine.pool is not pool
        for engine, pool in zip(application_engines, application_pools, strict=True)
    )
    assert str(get_settings().database_url) == original_database_url
    assert get_settings().sync_database_url == original_sync_database_url
    assert get_engine().dialect.name == "postgresql"
    assert get_session_factory().kw["bind"].dialect.name == "postgresql"
    assert base_url is not None
    assert not await _postgres_schema_exists(base_url, schema)
