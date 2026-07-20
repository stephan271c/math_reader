"""Process-local serialization for short chat database mutations.

The supported deployment has one trusted user and one chat-serving backend
process.  This authority covers only preparation and durable mutation
transactions.  Provider execution remains owned by its HTTP response and is
never registered here.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from uuid import UUID

from fastapi import Request
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.chat.enums import ChatMessageRole
from app.chat.repository import ChatRepository
from app.chat.runs.service import PreparedChatRun

type RunPreparer = Callable[[AsyncSession], Awaitable[PreparedChatRun]]


class ChatMutationAuthority:
    """Serialize short chat mutations in the supported single-process topology."""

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
                await _validate_prepared_human_identity(session, prepared)
                await session.commit()
        return prepared

    async def shutdown(self) -> None:
        """Stop accepting new mutations after any current mutation settles."""

        async with self._mutex:
            self._accepting = False


async def _validate_prepared_human_identity(
    session: AsyncSession,
    prepared: PreparedChatRun,
) -> None:
    if not session.in_transaction():
        raise RuntimeError("Chat admission requires an active preparation transaction.")
    human_message = await ChatRepository(session).get_message_by_role(
        thread_id=prepared.thread_id,
        message_id=prepared.human_message_id,
        role=ChatMessageRole.human,
    )
    if human_message is None:
        raise RuntimeError("Prepared chat run human message does not match admission.")
    durable_turn_id = human_message.turn_id
    if durable_turn_id is None or durable_turn_id != prepared.turn_id:
        raise RuntimeError("Prepared chat run turn does not match admission.")


def get_chat_mutation_authority(request: Request) -> ChatMutationAuthority:
    authority = getattr(request.app.state, "chat_mutation_authority", None)
    if not isinstance(authority, ChatMutationAuthority):
        raise RuntimeError("FastAPI app state is missing chat_mutation_authority.")
    return authority


__all__ = [
    "ChatMutationAuthority",
    "get_chat_mutation_authority",
]
