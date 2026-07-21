"""Process-owned execution and bounded replay for active chat streams.

The manager deliberately retains only one API process's active producers. SQL
messages and canonical checkpoint references remain durable truth; buffered UI
Message Stream bytes are disposable browser-refresh support.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import aclosing
from dataclasses import dataclass, field
from enum import StrEnum
from time import monotonic
from typing import Protocol
from uuid import UUID, uuid4

from fastapi import Request

from app.chat.exceptions import ChatRunActiveError, ChatRunCapacityError
from app.chat.runs.mutation import RunPreparer
from app.chat.runs.service import PreparedChatRun
from app.chat.streaming.protocol import (
    ErrorChunk,
    StreamChunk,
    encode_ui_done,
    encode_ui_sse_chunk,
)

logger = logging.getLogger(__name__)

MAX_RETAINED_STREAM_BYTES = 4 * 1024 * 1024
MAX_ACTIVE_CHAT_RUNS = 8
MAX_TOTAL_RETAINED_BYTES = 32 * 1024 * 1024
MAX_TERMINAL_CHAT_RUNS = 32
TERMINAL_CHAT_RUN_TTL_SECONDS = 30.0
CHAT_RUN_SHUTDOWN_TIMEOUT_SECONDS = 5.0

_PUBLIC_STREAM_ERROR = "The assistant response failed."
_FAILURE_BYTES = (
    encode_ui_sse_chunk(ErrorChunk(errorText=_PUBLIC_STREAM_ERROR)) + encode_ui_done()
).encode("utf-8")
_DONE_BYTES = encode_ui_done().encode("utf-8")


class ChatRunStreamFactory(Protocol):
    """Build the existing domain stream after its preparation commit."""

    def __call__(
        self, prepared: PreparedChatRun
    ) -> AsyncGenerator[StreamChunk, None]: ...


class ChatRunPreparationAuthority(Protocol):
    async def prepare_stream(
        self,
        *,
        thread_id: UUID,
        prepare: RunPreparer,
    ) -> PreparedChatRun: ...


class RetainedChatRunOutcome(StrEnum):
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class RetainedChatReaderKind(StrEnum):
    INITIAL = "initial"
    RESUME = "resume"


@dataclass(frozen=True, slots=True)
class RetainedChatRunLimits:
    """Fixed in-memory limits for the trusted single-process topology."""

    max_stream_bytes: int = MAX_RETAINED_STREAM_BYTES
    max_active_runs: int = MAX_ACTIVE_CHAT_RUNS
    max_total_bytes: int = MAX_TOTAL_RETAINED_BYTES
    max_terminal_runs: int = MAX_TERMINAL_CHAT_RUNS
    terminal_ttl_seconds: float = TERMINAL_CHAT_RUN_TTL_SECONDS
    shutdown_timeout_seconds: float = CHAT_RUN_SHUTDOWN_TIMEOUT_SECONDS

    def __post_init__(self) -> None:
        if self.max_stream_bytes < len(_FAILURE_BYTES):
            raise ValueError("Retained stream limit cannot fit the failure contract.")
        if self.max_active_runs < 1:
            raise ValueError("Active retained chat run limit must be positive.")
        if self.max_total_bytes < len(_FAILURE_BYTES):
            raise ValueError(
                "Total retained byte limit cannot fit one failure contract."
            )
        if self.max_terminal_runs < 0:
            raise ValueError("Terminal retained chat run limit cannot be negative.")
        if self.terminal_ttl_seconds < 0:
            raise ValueError("Terminal retained chat run TTL cannot be negative.")
        if self.shutdown_timeout_seconds <= 0:
            raise ValueError("Retained chat run shutdown timeout must be positive.")


@dataclass(slots=True, eq=False)
class _RetainedChatRun:
    stream_id: UUID
    thread_id: UUID
    request_id: str
    chunks: list[bytes] = field(default_factory=list)
    project_id: UUID | None = None
    byte_count: int = 0
    reader_count: int = 0
    task: asyncio.Task[None] | None = None
    outcome: RetainedChatRunOutcome | None = None
    settled_at: float | None = None
    indexed: bool = True


@dataclass(frozen=True, slots=True)
class RetainedChatRunAdmission:
    """Public consumer handle without preparation or producer internals."""

    stream_id: UUID
    reader: RetainedChatRunReader


class RetainedChatRunReader(AsyncIterator[bytes]):
    """One disposable replay cursor over a manager-owned producer."""

    def __init__(
        self,
        manager: RetainedChatRunManager,
        run: _RetainedChatRun,
        kind: RetainedChatReaderKind,
        request_id: str | None,
    ) -> None:
        self._manager = manager
        self._run = run
        self._kind = kind
        self._request_id = request_id
        self._offset = 0
        self._closed = False
        self._close_task: asyncio.Task[None] | None = None

    def __aiter__(self) -> RetainedChatRunReader:
        return self

    async def __anext__(self) -> bytes:
        if self._closed:
            raise StopAsyncIteration
        if self._close_task is not None:
            await self.aclose()
            raise StopAsyncIteration
        chunk = await self._manager._next_chunk(self._run, self._offset)
        if chunk is None:
            await self.aclose()
            raise StopAsyncIteration
        self._offset += 1
        return chunk

    async def aclose(self) -> None:
        if self._closed:
            return
        if self._close_task is None:
            self._close_task = asyncio.create_task(
                self._manager._close_reader(
                    self._run,
                    self._kind,
                    self._request_id,
                ),
                name=f"retained-chat-reader-close:{self._run.stream_id}",
            )
            self._close_task.add_done_callback(self._reader_close_done)
        await asyncio.shield(self._close_task)
        self._closed = True

    def _reader_close_done(self, task: asyncio.Task[None]) -> None:
        if task.cancelled():
            logger.error("Retained chat reader cleanup was cancelled unexpectedly.")
            return
        exception = task.exception()
        if exception is not None:
            logger.error(
                "Retained chat reader cleanup failed. error_type=%s",
                type(exception).__name__,
            )
            return
        self._closed = True


class _RetainedBufferLimitError(RuntimeError):
    pass


class RetainedChatRunManager:
    """Own active chat tasks independently of disposable HTTP consumers."""

    def __init__(
        self,
        preparation_authority: ChatRunPreparationAuthority,
        *,
        limits: RetainedChatRunLimits | None = None,
    ) -> None:
        self._preparation_authority = preparation_authority
        self._limits = limits or RetainedChatRunLimits()
        self._mutex = asyncio.Lock()
        self._changed = asyncio.Condition(self._mutex)
        self._runs_by_stream: dict[UUID, _RetainedChatRun] = {}
        self._active_by_thread: dict[UUID, _RetainedChatRun] = {}
        self._retained_bytes = 0
        self._reserved_terminal_bytes = 0
        self._accepting = True

    async def start(
        self,
        *,
        thread_id: UUID,
        request_id: str,
        prepare: RunPreparer,
        stream_factory: ChatRunStreamFactory,
    ) -> RetainedChatRunAdmission:
        """Reserve, prepare once, and start one process-owned producer."""

        run = _RetainedChatRun(
            stream_id=uuid4(),
            thread_id=thread_id,
            request_id=request_id,
        )
        try:
            async with self._changed:
                self._prune_locked(monotonic())
                self._reserve_locked(run)
        except BaseException:
            await asyncio.shield(self._release_rejected_reservation(run))
            raise

        try:
            prepared = await self._preparation_authority.prepare_stream(
                thread_id=thread_id,
                prepare=prepare,
            )
        except BaseException:
            await asyncio.shield(self._release_rejected_reservation(run))
            raise

        reader: RetainedChatRunReader | None = None
        promoted = False
        try:
            async with self._changed:
                if (
                    not self._accepting
                    or self._active_by_thread.get(thread_id) is not run
                ):
                    raise ChatRunCapacityError("Chat run admission is closed.")
                run.project_id = prepared.context.project_id
                run.reader_count = 1
                reader = RetainedChatRunReader(
                    self,
                    run,
                    RetainedChatReaderKind.INITIAL,
                    run.request_id,
                )
                run.task = asyncio.create_task(
                    self._produce(run, prepared, stream_factory),
                    name=f"retained-chat-run:{thread_id}:{run.stream_id}",
                )
                run.task.add_done_callback(_consume_task_exception)
                promoted = True
                self._changed.notify_all()
        except BaseException:
            if promoted and reader is not None:
                await asyncio.shield(reader.aclose())
            else:
                await asyncio.shield(self._release_rejected_reservation(run))
            raise

        logger.info(
            "Retained chat stream admitted. thread_id=%s project_id=%s "
            "stream_id=%s producer_request_id=%s",
            thread_id,
            run.project_id,
            run.stream_id,
            run.request_id,
        )
        return RetainedChatRunAdmission(stream_id=run.stream_id, reader=reader)

    async def resume(
        self,
        *,
        thread_id: UUID,
        stream_id: UUID,
        request_id: str | None = None,
    ) -> RetainedChatRunReader | None:
        """Attach at byte zero only while the exact producer remains active."""

        reader: RetainedChatRunReader | None = None
        async with self._changed:
            self._prune_locked(monotonic())
            run = self._runs_by_stream.get(stream_id)
            if (
                run is None
                or run.thread_id != thread_id
                or run.outcome is not None
                or self._active_by_thread.get(thread_id) is not run
            ):
                run = None
            else:
                run.reader_count += 1
                reader = RetainedChatRunReader(
                    self,
                    run,
                    RetainedChatReaderKind.RESUME,
                    request_id,
                )

        if run is None:
            logger.info(
                "Retained chat resume missed. thread_id=%s stream_id=%s request_id=%s",
                thread_id,
                stream_id,
                request_id,
            )
            return None
        logger.info(
            "Retained chat resume attached. thread_id=%s project_id=%s "
            "stream_id=%s request_id=%s producer_request_id=%s",
            run.thread_id,
            run.project_id,
            run.stream_id,
            request_id,
            run.request_id,
        )
        return reader

    async def cancel(
        self,
        *,
        thread_id: UUID,
        stream_id: UUID,
        request_id: str | None = None,
    ) -> RetainedChatRunOutcome | None:
        """Cancel and settle the exact producer without targeting a later run."""

        logger.info(
            "Retained chat Stop requested. thread_id=%s stream_id=%s request_id=%s",
            thread_id,
            stream_id,
            request_id,
        )
        async with self._changed:
            run = self._runs_by_stream.get(stream_id)
            if run is None or run.thread_id != thread_id:
                outcome = None
                task = None
            elif run.outcome is not None:
                outcome = run.outcome
                task = None
            else:
                outcome = None
                task = run.task
                if task is not None and not task.done() and task.cancelling() == 0:
                    task.cancel()

        if task is not None and task is not asyncio.current_task():
            await asyncio.shield(task)
        if run is not None and outcome is None:
            async with self._changed:
                outcome = run.outcome
        logger.info(
            "Retained chat Stop settled. thread_id=%s stream_id=%s "
            "request_id=%s outcome=%s",
            thread_id,
            stream_id,
            request_id,
            outcome.value if outcome is not None else "absent",
        )
        return outcome

    async def is_thread_active(self, thread_id: UUID) -> bool:
        async with self._changed:
            return thread_id in self._active_by_thread

    async def prune(self) -> None:
        """Expire bounded terminal metadata without touching active producers."""

        async with self._changed:
            self._prune_locked(monotonic())

    async def shutdown(self) -> None:
        """Stop admission and settle all producers before agent teardown."""

        async with self._changed:
            self._accepting = False
            reservations = tuple(self._active_by_thread.values())
            for run in reservations:
                if run.task is None:
                    self._release_rejected_reservation_locked(run)
            tasks = tuple(
                run.task
                for run in reservations
                if run.task is not None and not run.task.done()
            )
            for task in tasks:
                if task.cancelling() == 0:
                    task.cancel()

        if not tasks:
            return
        _, pending = await asyncio.wait(
            tasks,
            timeout=self._limits.shutdown_timeout_seconds,
        )
        if pending:
            for task in pending:
                task.cancel()
            raise RuntimeError(
                "Retained chat producers did not settle before shutdown timeout."
            )

    async def _produce(
        self,
        run: _RetainedChatRun,
        prepared: PreparedChatRun,
        stream_factory: ChatRunStreamFactory,
    ) -> None:
        outcome = RetainedChatRunOutcome.FAILED
        terminal_bytes = _FAILURE_BYTES
        try:
            stream = stream_factory(prepared)
            async with aclosing(stream):
                async for chunk in stream:
                    await self._append(run, encode_ui_sse_chunk(chunk).encode("utf-8"))
            outcome = RetainedChatRunOutcome.COMPLETED
            terminal_bytes = _DONE_BYTES
        except (asyncio.CancelledError, GeneratorExit):
            outcome = RetainedChatRunOutcome.CANCELLED
            terminal_bytes = b""
        except _RetainedBufferLimitError:
            logger.warning(
                "Retained chat stream exceeded its replay limit. "
                "thread_id=%s project_id=%s stream_id=%s producer_request_id=%s",
                run.thread_id,
                run.project_id,
                run.stream_id,
                run.request_id,
            )
        except Exception as exc:
            logger.error(
                "Retained chat producer failed. thread_id=%s project_id=%s "
                "stream_id=%s producer_request_id=%s error_type=%s",
                run.thread_id,
                run.project_id,
                run.stream_id,
                run.request_id,
                type(exc).__name__,
            )
        finally:
            settlement = asyncio.create_task(
                self._settle(run, outcome, terminal_bytes),
                name=f"retained-chat-settlement:{run.thread_id}:{run.stream_id}",
            )
            try:
                await asyncio.shield(settlement)
            except asyncio.CancelledError:
                await settlement
            except Exception:
                logger.exception(
                    "Retained chat producer settlement failed. "
                    "thread_id=%s project_id=%s stream_id=%s "
                    "producer_request_id=%s",
                    run.thread_id,
                    run.project_id,
                    run.stream_id,
                    run.request_id,
                )

    async def _append(self, run: _RetainedChatRun, chunk: bytes) -> None:
        async with self._changed:
            if run.outcome is not None:
                return
            if (
                run.byte_count + len(chunk) + len(_FAILURE_BYTES)
                > self._limits.max_stream_bytes
                or self._retained_bytes + self._reserved_terminal_bytes + len(chunk)
                > self._limits.max_total_bytes
            ):
                raise _RetainedBufferLimitError
            run.chunks.append(chunk)
            run.byte_count += len(chunk)
            self._retained_bytes += len(chunk)
            self._changed.notify_all()

    async def _settle(
        self,
        run: _RetainedChatRun,
        outcome: RetainedChatRunOutcome,
        terminal_bytes: bytes,
    ) -> None:
        async with self._changed:
            if run.outcome is not None:
                return
            if len(terminal_bytes) > len(_FAILURE_BYTES):
                raise RuntimeError("Terminal chat stream contract exceeds its reserve.")
            if run.byte_count + len(terminal_bytes) > self._limits.max_stream_bytes:
                raise RuntimeError(
                    "Terminal chat stream contract exceeds stream limit."
                )
            self._reserved_terminal_bytes -= len(_FAILURE_BYTES)
            if terminal_bytes:
                run.chunks.append(terminal_bytes)
                run.byte_count += len(terminal_bytes)
                self._retained_bytes += len(terminal_bytes)
            run.outcome = outcome
            run.settled_at = monotonic()
            run.task = None
            if self._active_by_thread.get(run.thread_id) is run:
                del self._active_by_thread[run.thread_id]
            if run.reader_count == 0:
                self._release_buffer_locked(run)
            self._prune_locked(run.settled_at)
            self._changed.notify_all()

        logger.info(
            "Retained chat producer settled. thread_id=%s project_id=%s "
            "stream_id=%s producer_request_id=%s outcome=%s",
            run.thread_id,
            run.project_id,
            run.stream_id,
            run.request_id,
            outcome.value,
        )

    async def _next_chunk(
        self,
        run: _RetainedChatRun,
        offset: int,
    ) -> bytes | None:
        async with self._changed:
            await self._changed.wait_for(
                lambda: offset < len(run.chunks) or run.outcome is not None
            )
            if offset < len(run.chunks):
                return run.chunks[offset]
            return None

    async def _close_reader(
        self,
        run: _RetainedChatRun,
        kind: RetainedChatReaderKind,
        request_id: str | None,
    ) -> None:
        async with self._changed:
            if run.reader_count <= 0:
                raise RuntimeError("Retained chat reader count underflow.")
            run.reader_count -= 1
            if run.outcome is not None and run.reader_count == 0:
                self._release_buffer_locked(run)
            self._prune_locked(monotonic())
            self._changed.notify_all()
        logger.info(
            "Retained chat consumer detached. thread_id=%s project_id=%s "
            "stream_id=%s consumer_kind=%s request_id=%s producer_request_id=%s",
            run.thread_id,
            run.project_id,
            run.stream_id,
            kind.value,
            request_id,
            run.request_id,
        )

    def _reserve_locked(self, run: _RetainedChatRun) -> None:
        if not self._accepting:
            raise ChatRunCapacityError("Chat run admission is closed.")
        if run.thread_id in self._active_by_thread:
            raise ChatRunActiveError()
        if len(self._active_by_thread) >= self._limits.max_active_runs:
            raise ChatRunCapacityError()
        if (
            self._retained_bytes + self._reserved_terminal_bytes + len(_FAILURE_BYTES)
            > self._limits.max_total_bytes
        ):
            raise ChatRunCapacityError("Retained chat stream memory is full.")
        self._runs_by_stream[run.stream_id] = run
        self._active_by_thread[run.thread_id] = run
        self._reserved_terminal_bytes += len(_FAILURE_BYTES)

    def _release_rejected_reservation_locked(self, run: _RetainedChatRun) -> None:
        if self._active_by_thread.get(run.thread_id) is run:
            del self._active_by_thread[run.thread_id]
            self._reserved_terminal_bytes -= len(_FAILURE_BYTES)
        if self._runs_by_stream.get(run.stream_id) is run:
            del self._runs_by_stream[run.stream_id]
        run.indexed = False
        self._changed.notify_all()

    async def _release_rejected_reservation(self, run: _RetainedChatRun) -> None:
        async with self._changed:
            self._release_rejected_reservation_locked(run)

    def _prune_locked(self, now: float) -> None:
        terminal = [
            run
            for run in self._runs_by_stream.values()
            if run.outcome is not None and run.settled_at is not None
        ]
        terminal.sort(key=lambda run: run.settled_at or 0.0)
        expired = {
            run
            for run in terminal
            if now - (run.settled_at or now) >= self._limits.terminal_ttl_seconds
        }
        overflow = max(0, len(terminal) - self._limits.max_terminal_runs)
        for run in terminal:
            if run in expired or overflow > 0:
                self._remove_terminal_index_locked(run)
                if overflow > 0:
                    overflow -= 1

    def _remove_terminal_index_locked(self, run: _RetainedChatRun) -> None:
        if self._runs_by_stream.get(run.stream_id) is not run:
            return
        del self._runs_by_stream[run.stream_id]
        run.indexed = False
        if run.reader_count == 0:
            self._release_buffer_locked(run)
        logger.info(
            "Retained terminal chat stream pruned. thread_id=%s project_id=%s "
            "stream_id=%s producer_request_id=%s",
            run.thread_id,
            run.project_id,
            run.stream_id,
            run.request_id,
        )

    def _release_buffer_locked(self, run: _RetainedChatRun) -> None:
        if run.byte_count == 0:
            return
        self._retained_bytes -= run.byte_count
        run.byte_count = 0
        run.chunks.clear()


def _consume_task_exception(task: asyncio.Task[None]) -> None:
    """Retrieve any last-resort wrapper failure from a detached producer."""

    if task.cancelled():
        return
    try:
        exception = task.exception()
    except Exception:
        logger.exception("Retained chat producer task exception retrieval failed.")
        return
    if exception is not None:
        logger.error(
            "Retained chat producer wrapper escaped unexpectedly. error_type=%s",
            type(exception).__name__,
            exc_info=exception,
        )


def get_retained_chat_run_manager(request: Request) -> RetainedChatRunManager:
    manager = getattr(request.app.state, "retained_chat_run_manager", None)
    if not isinstance(manager, RetainedChatRunManager):
        raise RuntimeError("FastAPI app state is missing retained_chat_run_manager.")
    return manager


__all__ = [
    "RetainedChatRunAdmission",
    "RetainedChatRunLimits",
    "RetainedChatRunManager",
    "RetainedChatRunOutcome",
    "RetainedChatReaderKind",
    "RetainedChatRunReader",
    "get_retained_chat_run_manager",
]
