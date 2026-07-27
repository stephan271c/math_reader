from __future__ import annotations

import os

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

from tests.postgres_support import (
    UnsafePostgresTestTarget,
    isolated_postgres_schema,
    validated_postgres_test_url,
)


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


@pytest.mark.postgres
async def test_postgres_schema_failure_cleanup_restores_process_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.core.config import get_settings
    from app.db.session import get_engine, get_session_factory

    original_database_url = os.environ["DATABASE_URL"]
    schema = ""
    base_url = None
    with pytest.raises(RuntimeError, match="probe body failure"):
        async with isolated_postgres_schema(monkeypatch) as database:
            schema = database.schema
            base_url = database.url
            assert get_engine().dialect.name == "postgresql"
            assert get_session_factory().kw["bind"].dialect.name == "postgresql"
            raise RuntimeError("probe body failure")

    assert os.environ["DATABASE_URL"] == original_database_url
    assert str(get_settings().database_url) == original_database_url
    assert get_engine().dialect.name == "sqlite"
    assert get_session_factory().kw["bind"].dialect.name == "sqlite"
    assert base_url is not None
    verification_engine = create_async_engine(
        base_url.set(drivername="postgresql+asyncpg"),
        connect_args={"statement_cache_size": 0},
    )
    try:
        async with verification_engine.connect() as connection:
            remaining = await connection.scalar(
                text("SELECT 1 FROM pg_namespace WHERE nspname = :schema"),
                {"schema": schema},
            )
    finally:
        await verification_engine.dispose()
    assert remaining is None
