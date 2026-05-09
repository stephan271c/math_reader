from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

from app.core.config import get_settings


@asynccontextmanager
async def generate_checkpointer() -> AsyncIterator[object]:
    settings = get_settings()
    database_url = settings.langgraph_checkpointer_url
    if database_url.startswith("sqlite"):
        yield MemorySaver()
        return

    async with AsyncPostgresSaver.from_conn_string(database_url) as checkpointer:
        await checkpointer.setup()
        yield checkpointer
