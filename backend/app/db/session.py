"""Async SQLAlchemy engine and session factories for app and worker boundaries."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from functools import lru_cache

from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.pool import NullPool

from app.core.config import Settings, get_settings


@lru_cache
def get_engine() -> AsyncEngine:
    """Return the cached application async engine for request-scoped sessions."""

    settings = get_settings()
    return create_async_engine(
        settings.database_url,
        echo=settings.sql_echo,
        hide_parameters=True,
    )


@lru_cache
def get_session_factory() -> async_sessionmaker[AsyncSession]:
    """Return the cached sessionmaker while keeping committed ORM state loaded."""

    return async_sessionmaker(get_engine(), expire_on_commit=False)


@asynccontextmanager
async def task_session_factory_context(
    *, settings: Settings | None = None
) -> AsyncIterator[async_sessionmaker[AsyncSession]]:
    """Yield a disposable sessionmaker for tasks that must close their own engine."""

    settings = settings or get_settings()
    engine = create_async_engine(
        settings.database_url,
        echo=settings.sql_echo,
        hide_parameters=True,
        poolclass=NullPool,
    )
    try:
        yield async_sessionmaker(engine, expire_on_commit=False)
    finally:
        await engine.dispose()
