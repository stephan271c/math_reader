"""Controller helpers for preparing chat streams under a thread turn lock."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from uuid import UUID

from fastapi import Request
from fastapi.responses import StreamingResponse

from app.chat.runs.service import PreparedChatRun
from app.chat.streaming.response import stream_chat_response, stream_headers
from app.chat.runs.turn_locks import get_thread_turn_lock_manager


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
    return StreamingResponse(
        stream_chat_response(request=request, prepared=prepared, turn_lock=turn_lock),
        media_type="text/event-stream",
        headers=stream_headers(),
    )
