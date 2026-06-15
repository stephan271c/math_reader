from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from time import perf_counter
from uuid import UUID

from fastapi import Request

from app.chat.agent.runtime import get_pdf_chat_agent
from app.chat.agent.runtime_config import pdf_chat_agent_config
from app.chat.correlation import parse_optional_uuid_boundary
from app.chat.context.types import PdfChatModelCallContext
from app.chat.observability import duration_ms, record_chat_stream_timing
from app.chat.runs.service import PreparedChatRun
from app.chat.streaming.mapper import AssistantStreamState, StreamEventMapper
from app.chat.streaming.persistence import (
    citation_context_from_chat_context,
    persist_assistant_message,
    stream_message_metadata,
)
from app.chat.streaming.protocol import (
    ErrorChunk,
    FinishChunk,
    MessageMetadataChunk,
    StartChunk,
    StreamChunk,
    encode_ui_done,
    encode_ui_sse_chunk,
)
from app.chat.runs.turn_locks import ThreadTurnLock
from app.core.request_id import require_request_id
from app.observability.contracts import CorrelationSnapshot
from app.observability.service import ObservabilityService

__all__ = [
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
    state = AssistantStreamState()
    correlation: CorrelationSnapshot | None = None
    started_at = perf_counter()
    status: str | None = None
    error_type: str | None = None
    error_message: str | None = None
    try:
        request_id = require_request_id(request)
        correlation = _stream_correlation(
            request_id=request_id,
            prepared=prepared,
            assistant_message_id=state.assistant_message_id,
        )
        async for chunk in _stream_agent_chunks(
            request=request,
            prepared=prepared,
            state=state,
            correlation=correlation,
        ):
            if isinstance(chunk, ErrorChunk):
                status = "failed"
                error_type = "ChatStreamError"
                error_message = chunk.error_text
            if isinstance(chunk, FinishChunk) and chunk.finish_reason == "error":
                status = "failed"
                error_type = error_type or "ChatStreamError"
            yield encode_ui_sse_chunk(chunk)
        status = status or "completed"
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
            await asyncio.shield(turn_lock.release())
        if correlation is not None:
            await record_chat_stream_timing(
                service=_observability_service(request),
                correlation=correlation,
                status=status or "failed",
                duration_ms=duration_ms(started_at),
                error_type=error_type,
                error_message=error_message,
            )


async def _stream_agent_chunks(
    *,
    request: Request,
    prepared: PreparedChatRun,
    state: AssistantStreamState,
    correlation: CorrelationSnapshot,
) -> AsyncIterator[StreamChunk]:
    agent = await get_pdf_chat_agent(request)
    thread_id = prepared.thread_id
    mapper = StreamEventMapper(state)
    citation_context = citation_context_from_chat_context(prepared.context)
    message_metadata = stream_message_metadata(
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
            context=_agent_context_with_observability(
                prepared=prepared,
                correlation=correlation,
            ),
            stream_mode=["updates", "messages"],
            version="v2",
        ):
            for event_chunk in mapper.events_from_agent_chunk(chunk):
                yield event_chunk

        # Reasoning is live-only: do not persist private thinking text in message
        # content or metadata_json.ui_parts for historical rehydration.
        for event_chunk in mapper.finish_active_content_parts():
            yield event_chunk

        await persist_assistant_message(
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


def _stream_correlation(
    *,
    request_id: str,
    prepared: PreparedChatRun,
    assistant_message_id: UUID,
) -> CorrelationSnapshot:
    return CorrelationSnapshot(
        request_id=request_id,
        project_id=parse_optional_uuid_boundary(
            prepared.context.get("project_id"),
            "project_id",
        ),
        thread_id=prepared.thread_id,
        chat_message_id=assistant_message_id,
        chat_turn_id=prepared.turn_id,
    )


def _observability_service(request: Request) -> ObservabilityService:
    service = getattr(request.app.state, "observability_service", None)
    if not isinstance(service, ObservabilityService):
        raise RuntimeError("FastAPI app state is missing observability_service.")
    return service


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
