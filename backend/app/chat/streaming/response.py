"""SSE controller for one prepared PDF chat assistant turn."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from time import perf_counter
from uuid import UUID

from fastapi import Request

from app.chat.agent.runtime import get_pdf_chat_agent
from app.chat.agent.runtime_config import pdf_chat_agent_config
from app.chat.correlation import parse_optional_uuid_boundary
from app.chat.context.types import PdfChatModelCallContext
from app.chat.observability import record_chat_stream_timing
from app.chat.runs.service import PreparedChatRun
from app.chat.streaming.mapper import AssistantStreamState, StreamEventMapper
from app.chat.streaming.persistence import (
    citation_context_from_chat_context,
    persist_assistant_message,
    stream_message_metadata,
)
from app.chat.streaming.protocol import (
    FinishChunk,
    MessageMetadataChunk,
    StartChunk,
    encode_ui_done,
    encode_ui_sse_chunk,
)
from app.chat.runs.turn_locks import ThreadTurnLock
from app.core.request_id import require_request_id
from app.observability.app_state import require_observability_service
from app.observability.contracts import CorrelationSnapshot
from app.observability.timing import duration_ms_since

__all__ = [
    "stream_chat_response",
    "stream_headers",
]


def stream_headers() -> dict[str, str]:
    """Return headers required by browsers, proxies, and AI SDK stream clients."""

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
    """Run the agent and emit the successful UI Message Stream lifecycle.

    Failures and cancellations propagate after cleanup and observability.
    """

    state = AssistantStreamState()
    correlation: CorrelationSnapshot | None = None
    started_at = perf_counter()
    status: str | None = None
    error_type: str | None = None
    error_message: str | None = None
    try:
        request_id = require_request_id(request)
        thread_id = prepared.thread_id
        correlation = _stream_correlation(
            request_id=request_id,
            prepared=prepared,
            assistant_message_id=state.assistant_message_id,
        )
        agent = await get_pdf_chat_agent(request)
        mapper = StreamEventMapper(state)
        citation_context = citation_context_from_chat_context(prepared.context)
        message_metadata = stream_message_metadata(
            assistant_message_id=state.assistant_message_id,
            citation_context=citation_context,
        )

        yield encode_ui_sse_chunk(
            StartChunk(
                messageId=str(state.assistant_message_id),
                messageMetadata=message_metadata,
            )
        )

        # Updates carry tool lifecycle messages; messages carry token-level
        # content deltas. The mapper owns the merge into one UI event stream.
        async for chunk in agent.astream(
            prepared.agent_input,
            config=pdf_chat_agent_config(
                str(thread_id),
                checkpoint_id=prepared.checkpoint_id,
                turn_id=str(prepared.turn_id),
            ),
            context=_agent_context_with_observability(
                prepared=prepared,
                correlation=correlation,
            ),
            stream_mode=["updates", "messages"],
            version="v2",
        ):
            for event_chunk in mapper.events_from_agent_chunk(chunk):
                yield encode_ui_sse_chunk(event_chunk)

        for event_chunk in mapper.finish_uncompleted_tool_steps():
            yield encode_ui_sse_chunk(event_chunk)

        # Reasoning is live-only: do not persist private thinking text in message
        # content or metadata_json.ui_parts for historical rehydration.
        for event_chunk in state.finish_active_content_parts():
            yield encode_ui_sse_chunk(event_chunk)

        await persist_assistant_message(
            thread_id=thread_id,
            assistant_message_id=state.assistant_message_id,
            turn_id=prepared.turn_id,
            emitted_text=state.emitted_text,
            persisted_ui_parts=state.tool_steps.persisted_parts(),
            citation_context=citation_context,
            replacement_plan=prepared.replacement_plan,
        )

        yield encode_ui_sse_chunk(
            MessageMetadataChunk(messageMetadata=message_metadata)
        )
        yield encode_ui_sse_chunk(FinishChunk(finishReason="stop"))
        status = "completed"
        yield encode_ui_done()
    except (asyncio.CancelledError, GeneratorExit) as exc:
        status = "cancelled"
        error_type = type(exc).__name__
        error_message = str(exc) or None
        raise
    except Exception as exc:
        status = "failed"
        error_type = type(exc).__name__
        error_message = str(exc)
        raise
    finally:
        if turn_lock is not None:
            # Release the per-thread turn lock even when the client disconnects
            # while this async generator is being closed.
            await asyncio.shield(turn_lock.release())
        if correlation is not None:
            await record_chat_stream_timing(
                service=require_observability_service(request),
                correlation=correlation,
                status=status or "failed",
                duration_ms=duration_ms_since(started_at),
                error_type=error_type,
                error_message=error_message,
            )


def _stream_correlation(
    *,
    request_id: str,
    prepared: PreparedChatRun,
    assistant_message_id: UUID,
) -> CorrelationSnapshot:
    return CorrelationSnapshot(
        request_id=request_id,
        project_id=parse_optional_uuid_boundary(
            prepared.context["project_id"],
            "project_id",
        ),
        thread_id=prepared.thread_id,
        chat_message_id=assistant_message_id,
        chat_turn_id=prepared.turn_id,
    )


def _agent_context_with_observability(
    *,
    prepared: PreparedChatRun,
    correlation: CorrelationSnapshot,
) -> PdfChatModelCallContext:
    return {
        **prepared.context,
        "observabilityRequestId": _required_observability_request_id(correlation),
        "observabilityThreadId": str(
            _required_observability_uuid(correlation.thread_id, "thread_id")
        ),
        "observabilityChatMessageId": str(
            _required_observability_uuid(
                correlation.chat_message_id,
                "chat_message_id",
            )
        ),
        "observabilityChatTurnId": str(
            _required_observability_uuid(correlation.chat_turn_id, "chat_turn_id")
        ),
    }


def _required_observability_request_id(correlation: CorrelationSnapshot) -> str:
    request_id = correlation.request_id
    if not isinstance(request_id, str) or not request_id.strip():
        raise RuntimeError("PDF chat model-call context is missing request id.")
    return request_id


def _required_observability_uuid(value: UUID | None, field_name: str) -> UUID:
    if value is None:
        raise RuntimeError(f"PDF chat model-call context is missing {field_name}.")
    return value
