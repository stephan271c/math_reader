"""Controller helpers for preparing chat streams under a thread turn lock."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from uuid import UUID

from fastapi import Request
from fastapi.responses import StreamingResponse
from starlette.types import Send

from app.chat.runs.service import PreparedChatRun
from app.chat.streaming.response import stream_chat_response, stream_headers
from app.chat.runs.turn_locks import ThreadTurnLock, get_thread_turn_lock_manager


class _LockedChatStream(AsyncIterator[str]):
    """Pair one acquired thread lock with one response body."""

    def __init__(
        self,
        *,
        request: Request,
        prepared: PreparedChatRun,
        turn_lock: ThreadTurnLock,
    ) -> None:
        self._turn_lock = turn_lock
        self._iterator = stream_chat_response(
            request=request,
            prepared=prepared,
            release_turn_lock=self.release,
        )

    def __aiter__(self) -> _LockedChatStream:
        return self

    async def __anext__(self) -> str:
        return await anext(self._iterator)

    async def release(self) -> None:
        await asyncio.shield(self._turn_lock.release())

    async def aclose(self) -> None:
        # Release first: provider/observability cleanup in the delegated
        # generator must never keep the thread unavailable.
        await self.release()
        await self._iterator.aclose()


class _SettlingStreamingResponse(StreamingResponse):
    """Close a chat response body on every transport exit path."""

    body_iterator: _LockedChatStream

    async def stream_response(self, send: Send) -> None:
        try:
            await super().stream_response(send)
        finally:
            await self.body_iterator.aclose()


async def prepare_locked_stream_response(
    *,
    request: Request,
    thread_id: UUID,
    prepare: Callable[[], Awaitable[PreparedChatRun]],
) -> StreamingResponse:
    """Acquire the turn lock before preparation and transfer release to streaming."""

    turn_lock = await get_thread_turn_lock_manager(request).acquire(thread_id)
    try:
        prepared = await prepare()
    except BaseException:
        await asyncio.shield(turn_lock.release())
        raise
    body = _LockedChatStream(
        request=request,
        prepared=prepared,
        turn_lock=turn_lock,
    )
    return _SettlingStreamingResponse(
        body,
        media_type="text/event-stream",
        headers=stream_headers(),
    )
