"""Process-local serialization for short chat database mutations.

The supported deployment has one trusted user and one chat-serving backend
process. ``ChatMutationAuthority`` serializes short preparation and durable
mutation transactions. ``RetainedChatRunManager`` owns process-local provider
execution after preparation commits; disposable HTTP readers do not own its
lifetime.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from uuid import UUID

from fastapi import Request
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.chat.runs.service import PreparedChatRun

type RunPreparer = Callable[[AsyncSession], Awaitable[PreparedChatRun]]


class ChatMutationAuthority:
    """Serialize short chat mutations in the supported single-process topology.

    Each preparation gets a new session and transaction, so its initially loaded
    thread remains the authoritative ORM instance through the local mutation.
    The process-local mutex does not coordinate independent database writers.
    """

    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._session_factory = session_factory
        self._mutex = asyncio.Lock()
        self._accepting = True

    @asynccontextmanager
    async def local_chat_mutation(self) -> AsyncIterator[None]:
        """Serialize one local chat mutation through its transaction boundary."""

        async with self._mutex:
            if not self._accepting:
                raise RuntimeError("Chat mutation authority is closed.")
            yield

    async def prepare_stream(
        self,
        *,
        thread_id: UUID,
        prepare: RunPreparer,
    ) -> PreparedChatRun:
        """Prepare and commit one stream input under local mutation authority."""

        async with self.local_chat_mutation():
            async with self._session_factory() as session:
                prepared = await prepare(session)
                if prepared.thread_id != thread_id:
                    raise RuntimeError("Prepared stream changed thread identity.")
                await session.commit()
        return prepared

    async def shutdown(self) -> None:
        """Stop accepting new mutations after any current mutation settles."""

        async with self._mutex:
            self._accepting = False


def get_chat_mutation_authority(request: Request) -> ChatMutationAuthority:
    authority = getattr(request.app.state, "chat_mutation_authority", None)
    if not isinstance(authority, ChatMutationAuthority):
        raise RuntimeError("FastAPI app state is missing chat_mutation_authority.")
    return authority


__all__ = [
    "ChatMutationAuthority",
    "get_chat_mutation_authority",
]
