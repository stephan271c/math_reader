from __future__ import annotations

from typing import Any

from sqlalchemy.dialects.postgresql import insert as postgresql_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.ext.asyncio import AsyncSession


def dialect_upsert_insert(session: AsyncSession, model: type[Any]) -> Any:
    """Return the dialect-specific insert used for production Postgres and test SQLite."""
    dialect_name = session.get_bind().dialect.name
    if dialect_name == "postgresql":
        return postgresql_insert(model)
    if dialect_name == "sqlite":
        return sqlite_insert(model)
    raise NotImplementedError(
        f"Upsert insert is only supported for postgresql/sqlite, got {dialect_name!r}."
    )
