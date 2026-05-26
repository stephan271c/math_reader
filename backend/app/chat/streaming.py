from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator

from fastapi import Request

from app.chat.agent.runtime import get_pdf_chat_agent, pdf_chat_agent_config
from app.chat.langchain_stream_adapter import (
    AGENT_RUNTIME_STEP_METADATA_KEY,
    _content_parts_from_message_stream_part,
)
from app.chat.run_service import PreparedChatRun
from app.chat.stream_mapper import _AssistantStreamState, _StreamEventMapper
from app.chat.stream_persistence import (
    _PersistedUiParts,
    _citation_context_from_chat_context,
    _persist_assistant_message,
    _stream_message_metadata,
)
from app.chat.stream_protocol import (
    ErrorChunk,
    FinishChunk,
    MessageMetadataChunk,
    StartChunk,
    StreamChunk,
    encode_ui_done,
    encode_ui_sse_chunk,
)
from app.chat.turn_locks import ThreadTurnLock

__all__ = [
    "AGENT_RUNTIME_STEP_METADATA_KEY",
    "_AssistantStreamState",
    "_PersistedUiParts",
    "_StreamEventMapper",
    "_content_parts_from_message_stream_part",
    "_persist_assistant_message",
    "stream_chat_response",
    "stream_headers",
]

logger = logging.getLogger(__name__)


def stream_headers() -> dict[str, str]:
    return {
        "Cache-Control": "no-cache",
        "Connection": "keep-alive",
        "X-Accel-Buffering": "no",
        # AI SDK clients use this to select the UI Message Stream Protocol v1.
        "x-vercel-ai-ui-message-stream": "v1",
    }


async def stream_chat_response(
    *,
    request: Request,
    prepared: PreparedChatRun,
    turn_lock: ThreadTurnLock | None = None,
) -> AsyncIterator[str]:
    """Route-facing chat stream boundary for SSE generation."""
    try:
        async for chunk in _stream_agent_chunks(
            request=request,
            prepared=prepared,
        ):
            yield encode_ui_sse_chunk(chunk)
        yield encode_ui_done()
    finally:
        if turn_lock is not None:
            await asyncio.shield(turn_lock.release())


async def _stream_agent_chunks(
    *,
    request: Request,
    prepared: PreparedChatRun,
) -> AsyncIterator[StreamChunk]:
    agent = await get_pdf_chat_agent(request)
    thread_id = prepared.thread_id
    state = _AssistantStreamState()
    mapper = _StreamEventMapper(state)
    citation_context = _citation_context_from_chat_context(prepared.context)
    message_metadata = _stream_message_metadata(
        assistant_message_id=state.assistant_message_id,
        citation_context=citation_context,
    )

    yield StartChunk(
        message_id=str(state.assistant_message_id),
        message_metadata=message_metadata,
    )

    try:
        async for chunk in agent.astream(
            prepared.agent_input,
            config=pdf_chat_agent_config(
                str(thread_id),
                checkpoint_id=prepared.checkpoint_id,
                turn_id=str(prepared.turn_id),
            ),
            context=prepared.context,
            stream_mode=["updates", "messages"],
            version="v2",
        ):
            for event_chunk in mapper.events_from_agent_chunk(chunk):
                yield event_chunk

        # Reasoning is live-only: do not persist private thinking text in message
        # content or metadata_json.ui_parts for historical rehydration.
        for event_chunk in mapper.finish_active_content_parts():
            yield event_chunk

        await _persist_assistant_message(
            thread_id=thread_id,
            assistant_message_id=state.assistant_message_id,
            turn_id=prepared.turn_id,
            emitted_text=state.emitted_text,
            persisted_ui_parts=state.persisted_ui_parts.parts,
            citation_context=citation_context,
            replacement_plan=prepared.replacement_plan,
        )

        yield MessageMetadataChunk(message_metadata=message_metadata)
        yield FinishChunk(finish_reason="stop")
    except Exception as exc:
        logger.exception("PDF chat stream failed for thread %s", thread_id)
        for event_chunk in mapper.finish_uncompleted_tool_steps():
            yield event_chunk
        yield ErrorChunk(error_text=str(exc))
        yield FinishChunk(finish_reason="error")
