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
    """Yield the configured PostgreSQL checkpoint saver for the agent lifespan."""
    settings = get_settings()
    database_url = settings.langgraph_checkpointer_url
    async with AsyncPostgresSaver.from_conn_string(database_url) as checkpointer:
        await checkpointer.setup()
        yield checkpointer


__all__ = ["create_memory_checkpointer", "generate_checkpointer"]
