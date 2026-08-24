"""Safe PostgreSQL/pgvector/pg_textsearch fixtures for focused tests."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass
import os
import re
import sys
from uuid import uuid4

import pytest
import pytest_asyncio
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL, make_url
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.pool import NullPool


POSTGRES_TEST_DATABASE_ENV = "POSTGRES_TEST_DATABASE_URL"
SUPPORTED_POSTGRES_MAJOR = 18
_SAFE_DATABASE_RE = re.compile(r"(?:^test_|_test$)")


class UnsafePostgresTestTarget(ValueError):
    """The configured database is not an unambiguous test target."""


class PostgresTestServiceUnavailable(RuntimeError):
    """The explicitly configured production-shaped service is unavailable."""


def _preserve_teardown_error(
    first_error: BaseException | None,
    error: BaseException,
    *,
    operation: str,
) -> BaseException:
    """Keep the first teardown failure while recording every later failure."""

    if first_error is None:
        return error
    first_error.add_note(f"Additional failure while {operation}: {error!r}")
    return first_error


@dataclass(frozen=True)
class PostgresTestDatabase:
    engine: AsyncEngine
    schema: str
    url: URL


@dataclass(frozen=True)
class PostgresTestServiceVersions:
    postgresql: str
    pgvector: str
    pg_textsearch: str


def validated_postgres_test_url(raw_url: str) -> URL:
    """Validate an explicit URL without ever rendering its credentials."""

    if not raw_url.strip():
        raise UnsafePostgresTestTarget(
            f"{POSTGRES_TEST_DATABASE_ENV} must be set explicitly."
        )
    try:
        url = make_url(raw_url)
    except Exception as exc:  # noqa: BLE001
        raise UnsafePostgresTestTarget("PostgreSQL test URL is malformed.") from exc
    if url.get_backend_name() != "postgresql":
        raise UnsafePostgresTestTarget("PostgreSQL tests require a postgresql URL.")
    if not url.database or _SAFE_DATABASE_RE.search(url.database) is None:
        raise UnsafePostgresTestTarget(
            "PostgreSQL test database name must start with test_ or end with _test."
        )
    if not url.host:
        raise UnsafePostgresTestTarget("PostgreSQL test URL must include a host.")
    if (
        url.host not in {"127.0.0.1", "::1", "localhost"}
        and os.environ.get("ALLOW_REMOTE_POSTGRES_TESTS") != "1"
    ):
        raise UnsafePostgresTestTarget(
            "Remote PostgreSQL tests require ALLOW_REMOTE_POSTGRES_TESTS=1."
        )
    return url


def configured_postgres_test_url() -> URL:
    """Read and validate the one explicit PostgreSQL test URL."""

    return validated_postgres_test_url(os.environ.get(POSTGRES_TEST_DATABASE_ENV, ""))


def preflight_postgres_test_service(url: URL) -> PostgresTestServiceVersions:
    """Require PostgreSQL, extension packages, and pg_textsearch preload."""

    sync_url = url.set(drivername="postgresql+psycopg")
    engine = create_engine(
        sync_url,
        connect_args={"connect_timeout": 3},
        pool_pre_ping=True,
    )
    try:
        with engine.connect() as connection:
            postgres_version_num = connection.execute(
                text("SELECT current_setting('server_version_num')::integer")
            ).scalar_one()
            postgres_major = int(postgres_version_num) // 10_000
            if postgres_major != SUPPORTED_POSTGRES_MAJOR:
                raise PostgresTestServiceUnavailable(
                    "PostgreSQL tests require repository-supported PostgreSQL "
                    f"{SUPPORTED_POSTGRES_MAJOR}; the configured service reports "
                    f"major version {postgres_major}."
                )
            postgres_version = connection.execute(
                text("SELECT current_setting('server_version')")
            ).scalar_one()
            if not postgres_version:
                raise PostgresTestServiceUnavailable(
                    "PostgreSQL server version could not be read."
                )
            available_extensions = {
                extension_name: default_version
                for extension_name, default_version in connection.execute(
                    text(
                        "SELECT name, default_version FROM pg_available_extensions "
                        "WHERE name IN ('vector', 'pg_textsearch')"
                    )
                ).tuples()
            }
            vector_version = available_extensions.get("vector")
            if not vector_version:
                raise PostgresTestServiceUnavailable(
                    "The configured PostgreSQL test service does not provide the "
                    "vector extension package."
                )
            textsearch_version = available_extensions.get("pg_textsearch")
            if not textsearch_version:
                raise PostgresTestServiceUnavailable(
                    "The configured PostgreSQL test service does not provide the "
                    "pg_textsearch extension package."
                )
            preload_setting = connection.execute(
                text("SELECT current_setting('shared_preload_libraries')")
            ).scalar_one()
            preloaded = {
                library.strip()
                for library in preload_setting.split(",")
                if library.strip()
            }
            if "pg_textsearch" not in preloaded:
                raise PostgresTestServiceUnavailable(
                    "The configured PostgreSQL test service has not preloaded "
                    "pg_textsearch."
                )
            return PostgresTestServiceVersions(
                postgresql=postgres_version,
                pgvector=vector_version,
                pg_textsearch=textsearch_version,
            )
    except PostgresTestServiceUnavailable:
        raise
    except Exception as exc:  # noqa: BLE001
        raise PostgresTestServiceUnavailable(
            "The configured PostgreSQL test service is unavailable."
        ) from exc
    finally:
        engine.dispose()


def postgres_test_url_or_skip() -> URL:
    """Skip direct marked nodes when no lane is configured; never guess a URL."""

    raw_url = os.environ.get(POSTGRES_TEST_DATABASE_ENV, "")
    if not raw_url:
        pytest.skip(f"{POSTGRES_TEST_DATABASE_ENV} is not configured")
    url = validated_postgres_test_url(raw_url)
    try:
        preflight_postgres_test_service(url)
    except PostgresTestServiceUnavailable as exc:
        pytest.fail(str(exc), pytrace=False)
    return url


def _asyncpg_url(url: URL) -> URL:
    return url.set(drivername="postgresql+asyncpg")


def _schema_connect_args(schema: str) -> dict[str, object]:
    return {
        "server_settings": {"search_path": f"{schema},public"},
        "statement_cache_size": 0,
    }


@asynccontextmanager
async def isolated_postgres_schema(
    monkeypatch: pytest.MonkeyPatch,
) -> AsyncIterator[PostgresTestDatabase]:
    """Create one isolated schema and restore every process-global dependency."""

    import app.db.session as session_module
    from app.core.config import get_settings
    from app.db.session import get_engine, get_session_factory

    url = await asyncio.to_thread(postgres_test_url_or_skip)
    schema = f"test_{uuid4().hex}"
    admin_engine = create_async_engine(
        _asyncpg_url(url),
        connect_args={"statement_cache_size": 0},
        pool_pre_ping=True,
    )
    test_engine: AsyncEngine | None = None
    try:
        async with admin_engine.connect() as connection:
            autocommit = await connection.execution_options(
                isolation_level="AUTOCOMMIT"
            )
            # Direct-schema tests bypass Alembic, so this fixture installs the
            # extension objects after preflight proved package availability and
            # preload.
            await autocommit.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
            await autocommit.execute(
                text("CREATE EXTENSION IF NOT EXISTS pg_textsearch")
            )
            await autocommit.execute(text(f'CREATE SCHEMA "{schema}"'))

        test_engine = create_async_engine(
            _asyncpg_url(url),
            connect_args=_schema_connect_args(schema),
            pool_pre_ping=True,
        )
        with monkeypatch.context() as database_env:
            application_engines: list[AsyncEngine] = []
            application_engine_factory = session_module.create_async_engine

            def create_schema_application_engine(*args, **kwargs) -> AsyncEngine:
                connect_args = dict(kwargs.pop("connect_args", {}))
                server_settings = dict(connect_args.pop("server_settings", {}))
                server_settings["search_path"] = f"{schema},public"
                connect_args.update(
                    server_settings=server_settings,
                    statement_cache_size=0,
                )
                engine = application_engine_factory(
                    *args,
                    connect_args=connect_args,
                    **kwargs,
                )
                application_engines.append(engine)
                return engine

            database_env.setenv(
                "DATABASE_URL",
                _asyncpg_url(url).render_as_string(hide_password=False),
            )
            database_env.setenv(
                "SYNC_DATABASE_URL",
                url.set(drivername="postgresql+psycopg").render_as_string(
                    hide_password=False
                ),
            )
            database_env.setattr(
                session_module,
                "create_async_engine",
                create_schema_application_engine,
            )
            get_settings.cache_clear()
            get_engine.cache_clear()
            get_session_factory.cache_clear()
            try:
                import app.db.models  # noqa: F401
                from app.db.base import Base
                from app.external_sources.models import (
                    ExternalSourceProjectionGeneration,
                )

                async with test_engine.begin() as connection:
                    # A developer database may contain unrelated objects in public.
                    # Create the complete application schema in the isolated target
                    # without allowing search-path-visible tables to satisfy
                    # SQLAlchemy's check-first probes.
                    await connection.run_sync(
                        Base.metadata.create_all, checkfirst=False
                    )
                    await connection.execute(
                        ExternalSourceProjectionGeneration.__table__.insert().values(
                            id=1,
                            generation=0,
                        )
                    )
                yield PostgresTestDatabase(
                    engine=test_engine,
                    schema=schema,
                    url=url,
                )
            finally:
                disposal_error: BaseException | None = None
                for application_engine in reversed(application_engines):
                    try:
                        await application_engine.dispose()
                    except BaseException as exc:  # noqa: BLE001
                        if disposal_error is None:
                            disposal_error = exc
                get_session_factory.cache_clear()
                get_engine.cache_clear()
                get_settings.cache_clear()
                if disposal_error is not None:
                    raise disposal_error
    finally:
        try:
            if test_engine is not None:
                await test_engine.dispose()
        finally:
            try:
                async with admin_engine.connect() as connection:
                    autocommit = await connection.execution_options(
                        isolation_level="AUTOCOMMIT"
                    )
                    await autocommit.execute(
                        text(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE')
                    )
            finally:
                await admin_engine.dispose()


@pytest_asyncio.fixture(scope="session", loop_scope="session")
async def postgres_worker_database() -> AsyncIterator[PostgresTestDatabase]:
    """Create the production-shaped schema once for the pytest worker."""

    url = await asyncio.to_thread(postgres_test_url_or_skip)
    schema = f"test_{uuid4().hex}"
    admin_engine = create_async_engine(
        _asyncpg_url(url),
        connect_args={"statement_cache_size": 0},
        poolclass=NullPool,
    )
    test_engine: AsyncEngine | None = None
    try:
        async with admin_engine.connect() as connection:
            autocommit = await connection.execution_options(
                isolation_level="AUTOCOMMIT"
            )
            await autocommit.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
            await autocommit.execute(
                text("CREATE EXTENSION IF NOT EXISTS pg_textsearch")
            )
            await autocommit.execute(text(f'CREATE SCHEMA "{schema}"'))

        test_engine = create_async_engine(
            _asyncpg_url(url),
            connect_args=_schema_connect_args(schema),
            poolclass=NullPool,
        )
        import app.db.models  # noqa: F401
        from app.db.base import Base
        from app.external_sources.models import ExternalSourceProjectionGeneration

        async with test_engine.begin() as connection:
            await connection.run_sync(Base.metadata.create_all, checkfirst=False)
            await connection.execute(
                ExternalSourceProjectionGeneration.__table__.insert().values(
                    id=1,
                    generation=0,
                )
            )
        yield PostgresTestDatabase(engine=test_engine, schema=schema, url=url)
    finally:
        if test_engine is not None:
            await test_engine.dispose()
        try:
            async with admin_engine.connect() as connection:
                autocommit = await connection.execution_options(
                    isolation_level="AUTOCOMMIT"
                )
                await autocommit.execute(
                    text(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE')
                )
        finally:
            await admin_engine.dispose()


@pytest_asyncio.fixture
async def postgres_database(
    postgres_worker_database: PostgresTestDatabase,
    monkeypatch: pytest.MonkeyPatch,
) -> AsyncIterator[PostgresTestDatabase]:
    """Bind application globals to the worker schema for one ordinary test."""

    import app.db.session as session_module
    from app.core.config import get_settings
    from app.db.session import get_engine, get_session_factory

    database = postgres_worker_database
    with monkeypatch.context() as database_env:
        application_engines: list[AsyncEngine] = []
        application_engine_factory = session_module.create_async_engine

        def create_schema_application_engine(*args, **kwargs) -> AsyncEngine:
            connect_args = dict(kwargs.pop("connect_args", {}))
            server_settings = dict(connect_args.pop("server_settings", {}))
            server_settings["search_path"] = f"{database.schema},public"
            connect_args.update(
                server_settings=server_settings,
                statement_cache_size=0,
            )
            engine = application_engine_factory(
                *args,
                connect_args=connect_args,
                **kwargs,
            )
            application_engines.append(engine)
            return engine

        database_env.setenv(
            "DATABASE_URL",
            _asyncpg_url(database.url).render_as_string(hide_password=False),
        )
        database_env.setenv(
            "SYNC_DATABASE_URL",
            database.url.set(drivername="postgresql+psycopg").render_as_string(
                hide_password=False
            ),
        )
        database_env.setattr(
            session_module,
            "create_async_engine",
            create_schema_application_engine,
        )
        get_settings.cache_clear()
        get_engine.cache_clear()
        get_session_factory.cache_clear()
        try:
            yield database
        finally:
            teardown_error: BaseException | None = None
            for application_engine in reversed(application_engines):
                try:
                    await application_engine.dispose()
                except BaseException as exc:  # noqa: BLE001
                    teardown_error = _preserve_teardown_error(
                        teardown_error,
                        exc,
                        operation="disposing an application-created test engine",
                    )
            for cached_factory in (
                get_session_factory,
                get_engine,
                get_settings,
            ):
                try:
                    cached_factory.cache_clear()
                except BaseException as exc:  # noqa: BLE001
                    teardown_error = _preserve_teardown_error(
                        teardown_error,
                        exc,
                        operation=f"clearing {cached_factory.__name__}",
                    )

            try:
                import app.db.models  # noqa: F401
                from app.db.base import Base
                from app.external_sources.models import (
                    ExternalSourceProjectionGeneration,
                )

                table_names = ", ".join(
                    f'"{table.name}"' for table in reversed(Base.metadata.sorted_tables)
                )
                async with database.engine.begin() as connection:
                    await connection.execute(
                        text(f"TRUNCATE TABLE {table_names} RESTART IDENTITY CASCADE")
                    )
                    await connection.execute(
                        ExternalSourceProjectionGeneration.__table__.insert().values(
                            id=1,
                            generation=0,
                        )
                    )
            except BaseException as exc:  # noqa: BLE001
                teardown_error = _preserve_teardown_error(
                    teardown_error,
                    exc,
                    operation="resetting the PostgreSQL worker schema",
                )

            if teardown_error is not None:
                raise teardown_error


@pytest_asyncio.fixture
async def postgres_session_factory(
    postgres_database: PostgresTestDatabase,
) -> AsyncIterator[async_sessionmaker[AsyncSession]]:
    """Provide independent sessions bound to the resettable worker schema."""

    factory = async_sessionmaker(
        bind=postgres_database.engine,
        expire_on_commit=False,
    )
    yield factory


@contextmanager
def isolated_postgres_migration_url() -> Iterator[URL]:
    """Create a separate disposable database for DDL migration contracts."""

    base_url = postgres_test_url_or_skip().set(drivername="postgresql+psycopg")
    database_name = f"math_reader_migration_test_{uuid4().hex}"
    admin_engine = create_engine(
        base_url,
        connect_args={"connect_timeout": 3},
        isolation_level="AUTOCOMMIT",
    )
    quoted_name = admin_engine.dialect.identifier_preparer.quote(database_name)
    created = False
    try:
        with admin_engine.connect() as connection:
            connection.execute(text(f"CREATE DATABASE {quoted_name}"))
        created = True
        yield base_url.set(database=database_name)
    finally:
        try:
            if created:
                with admin_engine.connect() as connection:
                    connection.execute(
                        text(
                            "SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
                            "WHERE datname = :database_name "
                            "AND pid <> pg_backend_pid()"
                        ),
                        {"database_name": database_name},
                    )
                    connection.execute(text(f"DROP DATABASE IF EXISTS {quoted_name}"))
        finally:
            admin_engine.dispose()


def _main() -> int:
    try:
        url = configured_postgres_test_url()
        versions = preflight_postgres_test_service(url)
    except (UnsafePostgresTestTarget, PostgresTestServiceUnavailable) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(
        f"PostgreSQL {versions.postgresql}; pgvector {versions.pgvector}; "
        f"pg_textsearch {versions.pg_textsearch}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
