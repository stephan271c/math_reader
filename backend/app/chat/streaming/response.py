"""SSE controller for one prepared PDF chat assistant turn."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncGenerator, AsyncIterator, Callable
from contextlib import suppress
from time import perf_counter
from typing import Any, Awaitable, Protocol, TypeGuard
from uuid import UUID

from fastapi import Request

from app.chat.agent.runtime import (
    get_pdf_chat_agent,
    get_pdf_chat_checkpoint_history,
)
from app.chat.agent.runtime_config import (
    PDF_CHAT_CLEAN_ROOT_CHECKPOINT_ID,
    pdf_chat_agent_config,
)
from app.chat.correlation import parse_optional_uuid_boundary
from app.chat.context.types import PdfChatModelCallContext
from app.chat.observability import record_chat_stream_timing
from app.chat.runs.service import CanonicalRunBaseKind, PreparedChatRun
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
from app.core.request_id import require_request_id
from app.observability.app_state import require_observability_service
from app.observability.contracts import CorrelationSnapshot
from app.observability.timing import duration_ms_since

__all__ = [
    "stream_chat_response",
    "stream_headers",
]

AGENT_STREAM_CLOSE_TIMEOUT_SECONDS = 1.0
logger = logging.getLogger(__name__)
_AGENT_STREAM_CLOSE_TASKS: set[asyncio.Future[Any]] = set()


def stream_headers() -> dict[str, str]:
    """Return headers required by browsers, proxies, and AI SDK stream clients."""

    return {
        "Cache-Control": "no-cache",
        "Connection": "keep-alive",
        "X-Accel-Buffering": "no",
        # AI SDK clients use this to select the UI Message Stream Protocol v1.
        "x-vercel-ai-ui-message-stream": "v1",
    }


class _AsyncClosable(Protocol):
    def aclose(self) -> Awaitable[object]: ...


def _supports_async_close(value: object) -> TypeGuard[_AsyncClosable]:
    return callable(getattr(value, "aclose", None))


def _observe_agent_stream_close_task(task: asyncio.Future[Any]) -> None:
    _AGENT_STREAM_CLOSE_TASKS.discard(task)
    with suppress(asyncio.CancelledError):
        exc = task.exception()
        if exc is not None:
            logger.warning(
                "Agent stream close failed after stream cleanup.",
                exc_info=(type(exc), exc, exc.__traceback__),
            )


def _retain_agent_stream_close_task(task: asyncio.Future[Any]) -> None:
    _AGENT_STREAM_CLOSE_TASKS.add(task)
    task.add_done_callback(_observe_agent_stream_close_task)


async def _close_agent_stream_best_effort(agent_stream: object) -> None:
    if not _supports_async_close(agent_stream):
        return

    close_task = asyncio.ensure_future(agent_stream.aclose())
    _retain_agent_stream_close_task(close_task)
    done, _pending = await asyncio.wait(
        {close_task},
        timeout=AGENT_STREAM_CLOSE_TIMEOUT_SECONDS,
    )
    if close_task in done:
        return
    close_task.cancel()


def _schedule_agent_stream_close(agent_stream: object | None) -> None:
    if agent_stream is None or not _supports_async_close(agent_stream):
        return
    close_task = asyncio.create_task(_close_agent_stream_best_effort(agent_stream))
    _retain_agent_stream_close_task(close_task)


async def stream_chat_response(
    *,
    request: Request,
    prepared: PreparedChatRun,
    release_turn_lock: Callable[[], Awaitable[None]],
) -> AsyncGenerator[str, None]:
    """Run the agent and emit the successful UI Message Stream lifecycle.

    Failures and cancellations propagate after cleanup and observability.
    """

    state = AssistantStreamState()
    correlation: CorrelationSnapshot | None = None
    started_at = perf_counter()
    status: str | None = None
    error_type: str | None = None
    error_message: str | None = None
    agent_stream: AsyncIterator[object] | None = None
    try:
        request_id = require_request_id(request)
        thread_id = prepared.thread_id
        correlation = _stream_correlation(
            request_id=request_id,
            prepared=prepared,
            assistant_message_id=state.assistant_message_id,
        )
        agent = await get_pdf_chat_agent(request)
        checkpoint_history = await get_pdf_chat_checkpoint_history(request)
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
        if prepared.canonical_base.kind == CanonicalRunBaseKind.EMPTY_THREAD:
            checkpoint_id = None
        elif prepared.canonical_base.kind == CanonicalRunBaseKind.CLEAN_ROOT:
            checkpoint_id = PDF_CHAT_CLEAN_ROOT_CHECKPOINT_ID
        else:
            checkpoint_ref = prepared.canonical_base.checkpoint_ref
            if checkpoint_ref is None:
                raise RuntimeError(
                    "Prepared canonical checkpoint reference is missing."
                )
            checkpoint_id = checkpoint_ref.checkpoint_id

        agent_stream = agent.astream(
            prepared.agent_input,
            config=pdf_chat_agent_config(
                str(thread_id),
                checkpoint_id=checkpoint_id,
                turn_id=str(prepared.turn_id),
                assistant_run_id=str(state.assistant_message_id),
            ),
            context=_agent_context_with_observability(
                prepared=prepared,
                correlation=correlation,
            ),
            stream_mode=["updates", "messages"],
            version="v2",
        )
        async for chunk in agent_stream:
            for event_chunk in mapper.events_from_agent_chunk(chunk):
                yield encode_ui_sse_chunk(event_chunk)

        for event_chunk in mapper.finish_uncompleted_tool_steps():
            yield encode_ui_sse_chunk(event_chunk)

        # Reasoning is live-only: do not persist private thinking text in message
        # content or metadata_json.ui_parts for historical rehydration.
        for event_chunk in state.finish_active_content_parts():
            yield encode_ui_sse_chunk(event_chunk)

        canonical_checkpoint = (
            await checkpoint_history.canonical_ref_for_completed_assistant(
                thread_id=thread_id,
                turn_id=prepared.turn_id,
                assistant_run_id=state.assistant_message_id,
            )
        )
        await persist_assistant_message(
            thread_id=thread_id,
            assistant_message_id=state.assistant_message_id,
            turn_id=prepared.turn_id,
            emitted_text=state.emitted_text,
            persisted_ui_parts=state.tool_steps.persisted_parts(),
            citation_context=citation_context,
            replacement_plan=prepared.replacement_plan,
            canonical_checkpoint=canonical_checkpoint,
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
        # Provider iterators may block or fail while closing. Run close cleanup
        # out of band so disconnect/error paths can release the thread lock and
        # propagate the original stream outcome promptly.
        _schedule_agent_stream_close(agent_stream)
        await release_turn_lock()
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
