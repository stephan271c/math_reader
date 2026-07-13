"""Execute, assemble, and canonically commit one retained assistant turn.

Thread-event HTTP delivery is owned by ``app.chat.routes``. This module runs
independently of command requests and subscribers. It publishes the start,
streamed content, and tool-lifecycle chunks before the canonical assistant
commit, then publishes standalone message metadata and finish chunks after
successful persistence.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Callable
from contextlib import suppress
from time import perf_counter
from typing import Any, Awaitable, Protocol, TypeGuard
from uuid import UUID

from app.chat.agent.checkpoint_history import PdfChatCheckpointHistory
from app.chat.agent.runtime_config import (
    PDF_CHAT_CLEAN_ROOT_CHECKPOINT_ID,
    pdf_chat_agent_config,
)
from app.chat.context.types import PdfChatModelCallContext
from app.chat.correlation import parse_optional_uuid_boundary
from app.chat.observability import record_chat_stream_timing
from app.chat.runs.service import CanonicalRunBaseKind, PreparedChatRun
from app.chat.streaming.mapper import (
    AssistantStreamState,
    StreamEventMapper,
)
from app.chat.streaming.persistence import (
    citation_context_from_chat_context,
    persist_assistant_message,
    stream_message_metadata,
)
from app.chat.streaming.protocol import (
    FinishChunk,
    MessageMetadataChunk,
    StartChunk,
    StreamChunk,
)
from app.observability.contracts import CorrelationSnapshot
from app.observability.service import ObservabilityService
from app.observability.timing import duration_ms_since

__all__ = [
    "drain_agent_stream_close_tasks",
    "execute_chat_run",
    "stream_headers",
]

AGENT_STREAM_CLOSE_TIMEOUT_SECONDS = 1.0
OBSERVABILITY_SETTLEMENT_TIMEOUT_SECONDS = 1.0
logger = logging.getLogger(__name__)
_AGENT_STREAM_CLOSE_TASKS: set[asyncio.Future[Any]] = set()
_OBSERVABILITY_SETTLEMENT_TASKS: set[asyncio.Future[Any]] = set()


def stream_headers() -> dict[str, str]:
    """Return headers required by browsers and proxies for thread events."""

    return {
        "Cache-Control": "no-cache",
        "Connection": "keep-alive",
        "X-Accel-Buffering": "no",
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


def _observe_observability_task(task: asyncio.Future[Any]) -> None:
    _OBSERVABILITY_SETTLEMENT_TASKS.discard(task)
    with suppress(asyncio.CancelledError):
        exc = task.exception()
        if exc is not None:
            logger.warning(
                "Chat run observability settlement failed.",
                exc_info=(type(exc), exc, exc.__traceback__),
            )


async def _record_timing_bounded(awaitable: Awaitable[None]) -> None:
    task = asyncio.ensure_future(awaitable)
    _OBSERVABILITY_SETTLEMENT_TASKS.add(task)
    task.add_done_callback(_observe_observability_task)
    done, _pending = await asyncio.wait(
        {task}, timeout=OBSERVABILITY_SETTLEMENT_TIMEOUT_SECONDS
    )
    if task not in done:
        task.cancel()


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


async def drain_agent_stream_close_tasks() -> None:
    """Bound and own provider-close work before the agent is torn down."""

    tasks = tuple(_AGENT_STREAM_CLOSE_TASKS | _OBSERVABILITY_SETTLEMENT_TASKS)
    if not tasks:
        return
    _done, pending = await asyncio.wait(
        tasks,
        timeout=AGENT_STREAM_CLOSE_TIMEOUT_SECONDS,
    )
    for task in pending:
        task.cancel()


async def execute_chat_run(
    *,
    agent: Any,
    observability_service: ObservabilityService,
    request_id: str,
    prepared: PreparedChatRun,
    publish: Callable[[StreamChunk], Awaitable[None]],
    committed: Callable[[], Awaitable[None]],
    checkpoint_history: PdfChatCheckpointHistory,
) -> None:
    """Execute one detached run independently from its command request."""

    state = AssistantStreamState()
    correlation: CorrelationSnapshot | None = None
    started_at = perf_counter()
    status: str | None = None
    error_type: str | None = None
    error_message: str | None = None
    agent_stream: AsyncIterator[object] | None = None
    durable_committed = False
    try:
        thread_id = prepared.thread_id
        correlation = _stream_correlation(
            request_id=request_id,
            prepared=prepared,
            assistant_message_id=state.assistant_message_id,
        )
        mapper = StreamEventMapper(state)
        citation_context = citation_context_from_chat_context(prepared.context)
        message_metadata = stream_message_metadata(
            assistant_message_id=state.assistant_message_id,
            citation_context=citation_context,
        )

        await publish(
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

        stream = agent.astream(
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
        agent_stream = stream
        async for chunk in stream:
            for event_chunk in mapper.events_from_agent_chunk(chunk):
                await publish(event_chunk)

        for event_chunk in mapper.finish_uncompleted_tool_steps():
            await publish(event_chunk)

        # Reasoning is live-only: do not persist private thinking text in message
        # content or metadata_json.ui_parts for historical rehydration.
        for event_chunk in state.finish_active_content_parts():
            await publish(event_chunk)

        # A provider iterator may catch CancelledError internally.  The retained
        # task still records the Stop request, so honor it before any canonical
        # checkpoint lookup or assistant database write begins.
        current_task = asyncio.current_task()
        if current_task is not None and current_task.cancelling():
            raise asyncio.CancelledError

        completed_assistant = state.completed()
        if completed_assistant.assistant_message_id != state.assistant_message_id:
            raise RuntimeError(
                "Completed assistant does not match the executing response."
            )

        canonical_checkpoint = (
            await checkpoint_history.canonical_ref_for_completed_assistant(
                thread_id=thread_id,
                turn_id=prepared.turn_id,
                assistant_run_id=state.assistant_message_id,
            )
        )

        async def persist_and_notify() -> None:
            nonlocal durable_committed
            await persist_assistant_message(
                thread_id=thread_id,
                assistant_message_id=state.assistant_message_id,
                turn_id=prepared.turn_id,
                emitted_text=completed_assistant.emitted_text,
                persisted_ui_parts=completed_assistant.detached_ui_parts(),
                citation_context=citation_context,
                replacement_plan=prepared.replacement_plan,
                canonical_checkpoint=canonical_checkpoint,
            )
            durable_committed = True
            await committed()

        # Commit and lifecycle notification are one cancellation-shielded
        # linearization boundary.  Cancellation is propagated only after both
        # have settled, so the hub cannot report cancellation for durable data.
        await _finish_before_propagating_cancellation(persist_and_notify())

        await publish(MessageMetadataChunk(messageMetadata=message_metadata))
        await publish(FinishChunk(finishReason="stop"))
        status = "completed"
    except (asyncio.CancelledError, GeneratorExit) as exc:
        status = "completed" if durable_committed else "cancelled"
        if durable_committed:
            return
        error_type = type(exc).__name__
        error_message = str(exc) or None
        raise
    except Exception as exc:
        status = "failed"
        error_type = type(exc).__name__
        error_message = str(exc)
        raise
    finally:
        # Provider iterators may block or fail while closing. Schedule cleanup
        # out of band so it cannot delay retained-run settlement or replace the
        # original execution outcome.
        _schedule_agent_stream_close(agent_stream)
        if correlation is not None:
            try:
                await _record_timing_bounded(
                    record_chat_stream_timing(
                        service=observability_service,
                        correlation=correlation,
                        status=status or "failed",
                        duration_ms=duration_ms_since(started_at),
                        error_type=error_type,
                        error_message=error_message,
                    )
                )
            except Exception:
                logger.warning(
                    "Chat run observability settlement failed.",
                    exc_info=True,
                )


async def _finish_before_propagating_cancellation(
    awaitable: Awaitable[None],
) -> None:
    task = asyncio.ensure_future(awaitable)
    cancelled = False
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            cancelled = True
    task.result()
    if cancelled:
        raise asyncio.CancelledError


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
