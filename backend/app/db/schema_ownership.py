"""Schema objects owned outside the application's SQLAlchemy metadata."""

from __future__ import annotations


ALEMBIC_OWNED_TABLES = frozenset(
    {
        "alembic_version",
        "_alembic_0006_chat_message_parts_v1",
    }
)
LANGGRAPH_CHECKPOINT_TABLES = frozenset(
    {
        "checkpoint_blobs",
        "checkpoint_migrations",
        "checkpoint_writes",
        "checkpoints",
    }
)
SHARED_SCHEMA_TABLES = ALEMBIC_OWNED_TABLES | LANGGRAPH_CHECKPOINT_TABLES


__all__ = [
    "ALEMBIC_OWNED_TABLES",
    "LANGGRAPH_CHECKPOINT_TABLES",
    "SHARED_SCHEMA_TABLES",
]
