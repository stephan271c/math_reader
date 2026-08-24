from __future__ import annotations

from typing import Any

from sqlalchemy.dialects.postgresql import insert as postgresql_insert


def postgres_upsert_insert(model: type[Any]) -> Any:
    """Return the production PostgreSQL insert builder used by application upserts."""

    return postgresql_insert(model)
