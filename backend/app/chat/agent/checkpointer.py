"""Create the LangGraph checkpoint saver used by the PDF chat runtime."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

from app.core.config import get_settings


def create_memory_checkpointer() -> BaseCheckpointSaver:
    """Create a process-local saver for tests and explicit in-memory runs."""
    return MemorySaver()


@asynccontextmanager
async def generate_checkpointer() -> AsyncIterator[BaseCheckpointSaver]:
    """Yield the configured checkpoint saver for the agent lifespan.

    Postgres is the persisted runtime boundary. Tests may configure SQLite for
    the app database; those runs use memory because SQLite checkpoint replay is
    not an app-supported persistence mode.
    """
    settings = get_settings()
    database_url = settings.langgraph_checkpointer_url
    if database_url.startswith("sqlite"):
        yield create_memory_checkpointer()
        return

    async with AsyncPostgresSaver.from_conn_string(database_url) as checkpointer:
        await checkpointer.setup()
        yield checkpointer


__all__ = ["create_memory_checkpointer", "generate_checkpointer"]
