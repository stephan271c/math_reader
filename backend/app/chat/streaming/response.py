"""Execute and canonically commit one assistant turn for a retained producer."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncGenerator, AsyncIterator, Mapping
from time import perf_counter
from typing import Any, Awaitable, Protocol, TypeGuard
from uuid import UUID

from app.chat.agent.checkpoint_history import CanonicalCheckpointRef
from app.chat.agent.runtime_config import (
    PDF_CHAT_CLEAN_ROOT_CHECKPOINT_ID,
    pdf_chat_agent_config,
)
from app.chat.context.types import (
    PdfChatModelCallContext,
    project_pdf_chat_context,
)
from app.chat.observability import (
    ChatStreamTimingRecorder,
    ChatStreamTimingStatus,
    record_chat_stream_timing,
)
from app.chat.runs.retained import (
    RetainedChatRunOutcome,
    RetainedChatRunTerminal,
)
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
from app.observability.timing import duration_ms_since
from starlette.background import BackgroundTask
from starlette.responses import StreamingResponse
from starlette.types import Receive, Scope, Send

__all__ = [
    "ReaderStreamingResponse",
    "stream_chat_run",
    "stream_headers",
    "ui_message_stream_headers",
]

AGENT_STREAM_CLOSE_TIMEOUT_SECONDS = 1.0
OBSERVABILITY_SETTLEMENT_TIMEOUT_SECONDS = 1.0
logger = logging.getLogger(__name__)


def stream_headers() -> dict[str, str]:
    """Return headers required by browsers and proxies for streaming responses."""

    return {
        "Cache-Control": "no-cache",
        "Connection": "keep-alive",
        "X-Accel-Buffering": "no",
    }


def ui_message_stream_headers() -> dict[str, str]:
    """Return the complete AI SDK 7 UI Message Stream header contract."""

    return {
        **stream_headers(),
        "X-Vercel-AI-UI-Message-Stream": "v1",
    }


class _AsyncClosable(Protocol):
    def aclose(self) -> Awaitable[object]: ...


class _ReaderAsyncBody(AsyncIterator[str | bytes], Protocol):
    def aclose(self) -> Awaitable[object]: ...


class _RetainedExecutionNotification(Protocol):
    @property
    def durable_commit_won(self) -> bool: ...

    @property
    def terminal(self) -> RetainedChatRunTerminal | None: ...

    def mark_durable_commit_won(self) -> None: ...

    def select_terminal(
        self,
        outcome: RetainedChatRunOutcome,
        *,
        error_type: str | None = None,
    ) -> RetainedChatRunTerminal: ...


class _CompletedAssistantCheckpointHistory(Protocol):
    async def canonical_ref_for_completed_assistant(
        self,
        *,
        thread_id: UUID,
        turn_id: UUID,
        assistant_run_id: UUID,
    ) -> CanonicalCheckpointRef: ...


class ReaderStreamingResponse(StreamingResponse):
    """Detach one disposable stream reader on every response termination path."""

    body_iterator: _ReaderAsyncBody

    def __init__(
        self,
        content: _ReaderAsyncBody,
        status_code: int = 200,
        headers: Mapping[str, str] | None = None,
        media_type: str | None = None,
        background: BackgroundTask | None = None,
    ) -> None:
        super().__init__(
            content,
            status_code=status_code,
            headers=headers,
            media_type=media_type,
            background=background,
        )
        self._body_closed = False

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        except BaseException:
            await self._close_body_preserving_primary_exception()
            raise
        else:
            await self._close_body()

    async def _close_body(self) -> None:
        if self._body_closed:
            return
        self._body_closed = True
        await self.body_iterator.aclose()

    async def _close_body_preserving_primary_exception(self) -> None:
        try:
            await self._close_body()
        except BaseException:
            logger.warning(
                "Retained chat response reader cleanup failed.",
                exc_info=True,
            )


def _supports_async_close(value: object) -> TypeGuard[_AsyncClosable]:
    return callable(getattr(value, "aclose", None))


async def _record_timing_bounded(awaitable: Awaitable[None]) -> None:
    try:
        async with asyncio.timeout(OBSERVABILITY_SETTLEMENT_TIMEOUT_SECONDS):
            await awaitable
    except TimeoutError:
        logger.warning("Chat run observability settlement timed out.")
    except Exception:
        logger.warning(
            "Chat run observability settlement failed.",
            exc_info=True,
        )


async def _close_agent_stream_best_effort(agent_stream: object) -> None:
    if not _supports_async_close(agent_stream):
        return

    task = asyncio.current_task()
    cancelling_before = task.cancelling() if task is not None else 0
    try:
        async with asyncio.timeout(AGENT_STREAM_CLOSE_TIMEOUT_SECONDS):
            await agent_stream.aclose()
    except asyncio.CancelledError:
        if task is not None and task.cancelling() > cancelling_before:
            raise
        logger.warning("Agent stream close failed.")
    except TimeoutError:
        logger.warning("Agent stream close timed out.")
    except Exception:
        logger.warning("Agent stream close failed.")


async def stream_chat_run(
    *,
    agent: Any,
    observability_service: ChatStreamTimingRecorder,
    request_id: str,
    prepared: PreparedChatRun,
    checkpoint_history: _CompletedAssistantCheckpointHistory,
    execution: _RetainedExecutionNotification | None = None,
) -> AsyncGenerator[StreamChunk, None]:
    """Execute one run for its process-owned retained producer."""

    state = AssistantStreamState()
    correlation: CorrelationSnapshot | None = None
    started_at = perf_counter()
    local_terminal: RetainedChatRunTerminal | None = None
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

        yield StartChunk(
            messageId=str(state.assistant_message_id),
            messageMetadata=message_metadata,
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
                yield event_chunk

        for event_chunk in mapper.finish_uncompleted_tool_steps():
            yield event_chunk

        # Reasoning is live-only: do not persist private thinking text in message
        # content or metadata_json.ui_parts for historical rehydration.
        for event_chunk in state.finish_active_content_parts():
            yield event_chunk

        # A provider iterator may catch CancelledError internally. The retained
        # producer task remains cancelling, so honor it before any canonical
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

        async def persist_canonical_assistant() -> None:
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
            if execution is not None:
                execution.mark_durable_commit_won()

        # Stop intent is ordered against this shielded SQL commit. Once it returns,
        # the committed assistant wins even if browser-visible metadata and finish
        # bytes are still pending; the narrow notification lets the retained manager
        # settle that race as completed without taking persistence ownership.
        await _finish_before_propagating_cancellation(persist_canonical_assistant())

        yield MessageMetadataChunk(messageMetadata=message_metadata)
        yield FinishChunk(finishReason="stop")
        local_terminal = _select_terminal(
            execution,
            RetainedChatRunOutcome.COMPLETED,
        )
    except (asyncio.CancelledError, GeneratorExit) as exc:
        existing = execution.terminal if execution is not None else local_terminal
        outcome = (
            RetainedChatRunOutcome.COMPLETED
            if durable_committed
            else RetainedChatRunOutcome.CANCELLED
        )
        local_terminal = existing or _select_terminal(
            execution,
            outcome,
            error_type=(
                None
                if outcome is RetainedChatRunOutcome.COMPLETED
                else type(exc).__name__
            ),
        )
        if local_terminal.outcome is RetainedChatRunOutcome.FAILED:
            return
        if local_terminal.outcome is RetainedChatRunOutcome.COMPLETED:
            return
        raise
    except Exception as exc:
        local_terminal = _select_terminal(
            execution,
            RetainedChatRunOutcome.FAILED,
            error_type=type(exc).__name__,
        )
        raise
    finally:
        try:
            if agent_stream is not None:
                await _close_agent_stream_best_effort(agent_stream)
        finally:
            # Timing is a separate run-owned boundary from best-effort provider
            # cleanup and must still be attempted if close propagates cancellation.
            if correlation is not None:
                terminal = (
                    execution.terminal if execution is not None else local_terminal
                ) or _select_terminal(
                    execution,
                    RetainedChatRunOutcome.FAILED,
                    error_type="RuntimeError",
                )
                await _record_timing_bounded(
                    record_chat_stream_timing(
                        service=observability_service,
                        correlation=correlation,
                        status=_timing_status(terminal.outcome),
                        duration_ms=duration_ms_since(started_at),
                        error_type=terminal.error_type,
                    )
                )


def _select_terminal(
    execution: _RetainedExecutionNotification | None,
    outcome: RetainedChatRunOutcome,
    *,
    error_type: str | None = None,
) -> RetainedChatRunTerminal:
    if execution is not None:
        return execution.select_terminal(outcome, error_type=error_type)
    return RetainedChatRunTerminal(outcome=outcome, error_type=error_type)


def _timing_status(outcome: RetainedChatRunOutcome) -> ChatStreamTimingStatus:
    if outcome is RetainedChatRunOutcome.COMPLETED:
        return "completed"
    if outcome is RetainedChatRunOutcome.CANCELLED:
        return "cancelled"
    return "failed"


async def _finish_before_propagating_cancellation(
    awaitable: Awaitable[None],
) -> None:
    task = asyncio.ensure_future(awaitable)
    try:
        await asyncio.shield(task)
    except asyncio.CancelledError:
        await task
        raise


def _stream_correlation(
    *,
    request_id: str,
    prepared: PreparedChatRun,
    assistant_message_id: UUID,
) -> CorrelationSnapshot:
    return CorrelationSnapshot(
        request_id=request_id,
        project_id=prepared.context.project_id,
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
        **project_pdf_chat_context(prepared.context),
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
