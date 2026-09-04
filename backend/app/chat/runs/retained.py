"""Process-owned execution and bounded replay for active chat streams.

The manager deliberately retains only one API process's active producers. SQL
messages and canonical checkpoint references remain durable truth; buffered UI
Message Stream bytes are disposable browser-refresh support.
"""

from __future__ import annotations

import asyncio
import logging
from bisect import bisect_left
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from enum import StrEnum
from time import perf_counter
from typing import Protocol
from uuid import UUID, uuid4

from fastapi import Request

from app.chat.exceptions import (
    ChatRunActiveError,
    ChatRunCapacityError,
    ChatRunQuiescenceError,
)
from app.chat.runs.execution import (
    RetainedChatRunExecution,
    RetainedChatRunOutcome,
)
from app.chat.initial_title import (
    InitialTitleGenerationRequest,
    InitialTitleGenerator,
)
from app.chat.runs.mutation import RunPreparer
from app.chat.runs.service import PreparedChatRun
from app.chat.streaming.protocol import (
    ErrorChunk,
    StreamChunk,
    encode_ui_done,
    encode_ui_sse_chunk,
)
from app.observability.contracts import CorrelationSnapshot

logger = logging.getLogger(__name__)

MAX_RETAINED_STREAM_BYTES = 4 * 1024 * 1024
MAX_ACTIVE_CHAT_RUNS = 8
MAX_ACTIVE_TITLE_TASKS = 8
MAX_TOTAL_RETAINED_BYTES = 32 * 1024 * 1024
CHAT_RUN_SHUTDOWN_TIMEOUT_SECONDS = 5.0
CHAT_RUN_QUIESCENCE_TIMEOUT_SECONDS = 5.0

_PUBLIC_STREAM_ERROR = "The assistant response failed."
_FAILURE_BYTES = (
    encode_ui_sse_chunk(ErrorChunk(errorText=_PUBLIC_STREAM_ERROR)) + encode_ui_done()
).encode("utf-8")
_DONE_BYTES = encode_ui_done().encode("utf-8")


class ChatRunStreamFactory(Protocol):
    """Build the existing domain stream after its preparation commit."""

    def __call__(
        self,
        prepared: PreparedChatRun,
        execution: RetainedChatRunExecution,
    ) -> AsyncGenerator[StreamChunk, None]: ...


class ChatRunPreparationAuthority(Protocol):
    async def prepare_stream(
        self,
        *,
        thread_id: UUID,
        prepare: RunPreparer,
    ) -> PreparedChatRun: ...


class RetainedChatRunSettlementReason(StrEnum):
    """Low-cardinality operational reason for one terminal producer."""

    COMPLETED = "completed"
    FAILED = "failed"
    EXPLICIT_STOP = "explicit_stop"
    DESTRUCTIVE_DELETION = "destructive_deletion"
    SHUTDOWN_CANCELLED = "shutdown_cancelled"
    CANCELLED = "cancelled"


class RetainedChatReaderKind(StrEnum):
    INITIAL = "initial"
    RESUME = "resume"


class RetainedChatRunCursorError(ValueError):
    """An explicit retained byte cursor does not name an event boundary."""


@dataclass(frozen=True, slots=True)
class RetainedChatRunLimits:
    """Fixed in-memory limits for the trusted single-process topology."""

    max_stream_bytes: int = MAX_RETAINED_STREAM_BYTES
    max_active_runs: int = MAX_ACTIVE_CHAT_RUNS
    max_active_title_tasks: int = MAX_ACTIVE_TITLE_TASKS
    max_total_bytes: int = MAX_TOTAL_RETAINED_BYTES
    shutdown_timeout_seconds: float = CHAT_RUN_SHUTDOWN_TIMEOUT_SECONDS
    quiescence_timeout_seconds: float = CHAT_RUN_QUIESCENCE_TIMEOUT_SECONDS

    def __post_init__(self) -> None:
        if self.max_stream_bytes < len(_FAILURE_BYTES):
            raise ValueError("Retained stream limit cannot fit the failure contract.")
        if self.max_active_runs < 1:
            raise ValueError("Active retained chat run limit must be positive.")
        if self.max_active_title_tasks < 1:
            raise ValueError("Active initial title task limit must be positive.")
        if self.max_total_bytes < len(_FAILURE_BYTES):
            raise ValueError(
                "Total retained byte limit cannot fit one failure contract."
            )
        if self.shutdown_timeout_seconds <= 0:
            raise ValueError("Retained chat run shutdown timeout must be positive.")
        if self.quiescence_timeout_seconds <= 0:
            raise ValueError("Retained chat run quiescence timeout must be positive.")


@dataclass(slots=True)
class _ReplayLedger:
    """One run's encoded events and their complete byte boundaries."""

    chunks: list[bytes] = field(default_factory=list)
    _end_offsets: list[int] = field(default_factory=list)
    byte_count: int = 0

    def append(self, chunk: bytes) -> None:
        self.chunks.append(chunk)
        self.byte_count += len(chunk)
        self._end_offsets.append(self.byte_count)

    def next_chunk_index(self, cursor: int) -> int:
        if cursor > self.byte_count:
            raise RetainedChatRunCursorError
        if cursor == 0:
            return 0

        boundary_index = bisect_left(self._end_offsets, cursor)
        if (
            boundary_index == len(self._end_offsets)
            or self._end_offsets[boundary_index] != cursor
        ):
            raise RetainedChatRunCursorError
        return boundary_index + 1

    def chunk(self, index: int) -> bytes | None:
        if index >= len(self.chunks):
            return None
        return self.chunks[index]

    def clear(self) -> int:
        released = self.byte_count
        self.chunks.clear()
        self._end_offsets.clear()
        self.byte_count = 0
        return released


@dataclass(slots=True, eq=False)
class _RetainedChatRun:
    stream_id: UUID
    thread_id: UUID
    project_id: UUID
    request_id: str
    execution: RetainedChatRunExecution
    admission: asyncio.Future[RetainedChatRunReader]
    admission_returned: asyncio.Event
    started_at: float = field(default_factory=perf_counter)
    lifecycle_task: asyncio.Task[RetainedChatRunOutcome] | None = None
    replay: _ReplayLedger = field(default_factory=_ReplayLedger)
    reader_count: int = 0
    cancellation_reason: RetainedChatRunSettlementReason | None = None
    terminal_outcome: RetainedChatRunOutcome | None = None
    invariant_error: Exception | None = None

    def request_cancellation(
        self,
        reason: RetainedChatRunSettlementReason,
    ) -> None:
        """Cancel the one task that owns this run's complete lifecycle."""

        task = self.lifecycle_task
        if (
            task is not None
            and not task.done()
            and task.cancelling() == 0
            and not self.execution.durable_commit_won
        ):
            self.cancellation_reason = reason
            task.cancel()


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
        *,
        chunk_offset: int = 0,
    ) -> None:
        self._manager = manager
        self._run = run
        self._kind = kind
        self._request_id = request_id
        self._offset = chunk_offset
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


class RetainedChatRunInvariantError(RuntimeError):
    """Trusted process-local retained-run state violated its ownership contract."""


class RetainedChatRunManager:
    """Own active chat tasks independently of disposable HTTP consumers."""

    def __init__(
        self,
        preparation_authority: ChatRunPreparationAuthority,
        *,
        initial_title_generator: InitialTitleGenerator | None = None,
        limits: RetainedChatRunLimits | None = None,
    ) -> None:
        self._preparation_authority = preparation_authority
        self._initial_title_generator = initial_title_generator
        self._limits = limits or RetainedChatRunLimits()
        # Lock order is always destructive-admission gate, then manager condition.
        # Lifecycle settlement is awaited only after releasing the condition.
        self._destructive_admission_gate = asyncio.Lock()
        self._mutex = asyncio.Lock()
        self._changed = asyncio.Condition(self._mutex)
        self._active_runs_by_stream: dict[UUID, _RetainedChatRun] = {}
        self._active_by_thread: dict[UUID, _RetainedChatRun] = {}
        self._title_tasks_by_thread: dict[UUID, tuple[UUID, asyncio.Task[None]]] = {}
        self._retained_bytes = 0
        self._reserved_terminal_bytes = 0
        self._observation_generation_by_thread: dict[UUID, int] = {}
        self._accepting = True

    async def start(
        self,
        *,
        thread_id: UUID,
        project_id: UUID,
        request_id: str,
        prepare: RunPreparer,
        stream_factory: ChatRunStreamFactory,
    ) -> RetainedChatRunAdmission:
        """Reserve one lifecycle and await its admission publication."""

        loop = asyncio.get_running_loop()
        run = _RetainedChatRun(
            stream_id=uuid4(),
            thread_id=thread_id,
            project_id=project_id,
            request_id=request_id,
            execution=RetainedChatRunExecution(),
            admission=loop.create_future(),
            admission_returned=asyncio.Event(),
        )
        async with self._destructive_admission_gate:
            async with self._changed:
                self._reserve_locked(run)
                lifecycle_task = asyncio.create_task(
                    self._run_lifecycle(run, prepare, stream_factory),
                    name=f"retained-chat-run:{thread_id}:{run.stream_id}",
                )
                run.lifecycle_task = lifecycle_task
                lifecycle_task.add_done_callback(_consume_task_exception)
                self._changed.notify_all()

        try:
            reader = await asyncio.shield(run.admission)
        except asyncio.CancelledError:
            await self._cancel_interrupted_start(run)
            raise
        run.admission_returned.set()

        return RetainedChatRunAdmission(stream_id=run.stream_id, reader=reader)

    async def resume(
        self,
        *,
        thread_id: UUID,
        stream_id: UUID,
        cursor: int,
        request_id: str | None = None,
    ) -> RetainedChatRunReader | None:
        """Attach at an event-aligned byte cursor while the producer is active."""

        reader: RetainedChatRunReader | None = None
        async with self._changed:
            run = self._active_runs_by_stream.get(stream_id)
            if run is None:
                miss_reason = "inactive"
            elif run.thread_id != thread_id:
                miss_reason = "thread_mismatch"
                run = None
            elif run.invariant_error is not None:
                raise run.invariant_error
            elif not run.admission.done() or run.admission.cancelled():
                raise RetainedChatRunInvariantError(
                    "Unadmitted retained chat run remains indexed for resume."
                )
            elif run.admission.exception() is not None:
                run.admission.result()
                raise RetainedChatRunInvariantError(
                    "Rejected retained chat run remains indexed for resume."
                )
            elif run.terminal_outcome is not None:
                raise RetainedChatRunInvariantError(
                    "Terminal retained chat run remains indexed for resume."
                )
            elif self._active_by_thread.get(thread_id) is not run:
                raise RetainedChatRunInvariantError(
                    "Known nonterminal retained chat run is not active for its thread."
                )
            elif run.lifecycle_task is None:
                raise RetainedChatRunInvariantError(
                    "Active retained chat run has no lifecycle owner."
                )
            elif run.lifecycle_task.done():
                run.lifecycle_task.result()
                raise RetainedChatRunInvariantError(
                    "Completed retained chat lifecycle remains indexed for resume."
                )
            else:
                miss_reason = None
                chunk_offset = run.replay.next_chunk_index(cursor)
                run.reader_count += 1
                reader = RetainedChatRunReader(
                    self,
                    run,
                    RetainedChatReaderKind.RESUME,
                    request_id,
                    chunk_offset=chunk_offset,
                )
            lifecycle_metrics = self._lifecycle_metrics_locked()

        if run is None:
            _log_retained_lifecycle(
                event="resume_missed",
                request_id=request_id,
                thread_id=thread_id,
                stream_id=stream_id,
                lifecycle_metrics=lifecycle_metrics,
                resume_miss_reason=miss_reason,
            )
            return None
        _log_retained_lifecycle(
            event="resume_attached",
            run=run,
            request_id=request_id,
            parent_request_id=run.request_id,
            lifecycle_metrics=lifecycle_metrics,
            reader_count=run.reader_count,
        )
        return reader

    async def cancel_active(
        self,
        *,
        thread_id: UUID,
        request_id: str | None = None,
    ) -> RetainedChatRunOutcome | None:
        """Cancel and await the lifecycle active for a canonical thread."""

        async with self._changed:
            run = self._active_by_thread.get(thread_id)
            if run is None:
                lifecycle_task = None
            else:
                run.request_cancellation(
                    RetainedChatRunSettlementReason.EXPLICIT_STOP,
                )
                lifecycle_task = run.lifecycle_task
                if lifecycle_task is None:
                    raise RetainedChatRunInvariantError(
                        "Active retained chat run has no lifecycle owner."
                    )
            lifecycle_metrics = self._lifecycle_metrics_locked()

        _log_retained_lifecycle(
            event="stop_requested",
            run=run,
            request_id=request_id,
            parent_request_id=run.request_id if run is not None else None,
            thread_id=thread_id,
            stream_id=run.stream_id if run is not None else None,
            lifecycle_metrics=lifecycle_metrics,
        )

        # Stop is intent ordered against an asynchronous durable commit. The one
        # lifecycle task publishes the winning retained-delivery outcome only after
        # it has completed cleanup and terminal settlement.
        if lifecycle_task is not None:
            outcome = await asyncio.shield(lifecycle_task)
            async with self._changed:
                lifecycle_metrics = self._lifecycle_metrics_locked()
        else:
            outcome = None
        _log_retained_lifecycle(
            event="stop_settled",
            run=run,
            request_id=request_id,
            parent_request_id=run.request_id if run is not None else None,
            thread_id=thread_id,
            stream_id=run.stream_id if run is not None else None,
            lifecycle_metrics=lifecycle_metrics,
            delivery_outcome=outcome.value if outcome is not None else "absent",
        )
        return outcome

    async def is_thread_active(self, thread_id: UUID) -> bool:
        async with self._changed:
            return thread_id in self._active_by_thread

    async def observation_sample(self, thread_id: UUID) -> tuple[int, bool]:
        """Return one private generation and actual manager ownership sample."""

        async with self._changed:
            return (
                self._observation_generation_by_thread.get(thread_id, 0),
                thread_id in self._active_by_thread,
            )

    async def wait_for_observation_change(
        self,
        thread_id: UUID,
        after_generation: int,
    ) -> None:
        """Wait until current thread state differs from a sampled generation."""

        async with self._changed:
            await self._changed.wait_for(
                lambda: (
                    self._observation_generation_by_thread.get(thread_id, 0)
                    != after_generation
                )
            )

    @asynccontextmanager
    async def quiesce_thread(
        self,
        *,
        thread_id: UUID,
        project_id: UUID,
    ) -> AsyncIterator[None]:
        """Pause admission, settle one owner, and hold through SQL mutation.

        The coarse gate precedes the manager condition in the lock order.
        Settlement and caller SQL work happen without the manager condition.
        """

        async with self._destructive_admission_gate:
            async with self._changed:
                run = self._active_by_thread.get(thread_id)
                runs = (run,) if run is not None else ()
                title_tasks = self._title_tasks_for_thread_locked(thread_id)
                self._cancel_runs_locked(
                    runs,
                    reason=RetainedChatRunSettlementReason.DESTRUCTIVE_DELETION,
                )
                self._cancel_title_tasks_locked(title_tasks)
            await self._await_quiescence(
                runs,
                title_tasks=title_tasks,
                project_id=project_id,
                thread_id=thread_id,
            )
            yield

    @asynccontextmanager
    async def quiesce_project(
        self,
        project_id: UUID,
    ) -> AsyncIterator[None]:
        """Pause admission and settle every run owned by one project."""

        async with self._quiesce_project(project_id, cancel_title_tasks=False):
            yield

    @asynccontextmanager
    async def quiesce_project_deletion(
        self,
        project_id: UUID,
    ) -> AsyncIterator[None]:
        """Quiesce a project and cancel ancillary title writers before Delete."""

        async with self._quiesce_project(project_id, cancel_title_tasks=True):
            yield

    @asynccontextmanager
    async def _quiesce_project(
        self,
        project_id: UUID,
        *,
        cancel_title_tasks: bool,
    ) -> AsyncIterator[None]:

        async with self._destructive_admission_gate:
            async with self._changed:
                runs = tuple(
                    run
                    for run in self._active_by_thread.values()
                    if run.project_id == project_id
                )
                self._cancel_runs_locked(
                    runs,
                    reason=RetainedChatRunSettlementReason.DESTRUCTIVE_DELETION,
                )
                title_tasks = (
                    tuple(
                        task
                        for owner_project_id, task in self._title_tasks_by_thread.values()
                        if owner_project_id == project_id
                    )
                    if cancel_title_tasks
                    else ()
                )
                self._cancel_title_tasks_locked(title_tasks)
            await self._await_quiescence(
                runs,
                title_tasks=title_tasks,
                project_id=project_id,
            )
            yield

    @asynccontextmanager
    async def stable_fork_source(
        self,
        *,
        thread_id: UUID,
    ) -> AsyncIterator[None]:
        """Pause admission and keep an idle source stable through Fork commit."""

        async with self._destructive_admission_gate:
            async with self._changed:
                if thread_id in self._active_by_thread:
                    raise ChatRunActiveError()
            yield

    async def shutdown(self) -> None:
        """Stop admission and settle all lifecycles before agent teardown."""

        async with self._changed:
            self._accepting = False
            runs = tuple(self._active_by_thread.values())
            self._cancel_runs_locked(
                runs,
                reason=RetainedChatRunSettlementReason.SHUTDOWN_CANCELLED,
            )
            lifecycle_tasks = {
                run.lifecycle_task for run in runs if run.lifecycle_task is not None
            }
            title_tasks = {
                task for _project_id, task in self._title_tasks_by_thread.values()
            }
            self._cancel_title_tasks_locked(tuple(title_tasks))
            owned_tasks = lifecycle_tasks | title_tasks

        if not owned_tasks:
            return
        _, pending = await asyncio.wait(
            owned_tasks,
            timeout=self._limits.shutdown_timeout_seconds,
        )
        if pending:
            async with self._changed:
                lifecycle_metrics = self._lifecycle_metrics_locked()
            _log_retained_lifecycle(
                event="cancellation_timeout",
                level=logging.ERROR,
                lifecycle_metrics=lifecycle_metrics,
                timeout_kind="shutdown",
                pending_count=len(pending),
            )
            raise RuntimeError(
                "Retained chat lifecycles did not settle before shutdown timeout."
            )
        _raise_settled_task_failures(owned_tasks)

    async def _cancel_interrupted_start(self, run: _RetainedChatRun) -> None:
        """Cancel the exact lifecycle and close any concurrently admitted reader."""

        async with self._changed:
            run.request_cancellation(RetainedChatRunSettlementReason.CANCELLED)
            lifecycle_task = run.lifecycle_task
        if lifecycle_task is None:
            raise RetainedChatRunInvariantError(
                "Reserved retained chat run has no lifecycle owner."
            )
        try:
            await asyncio.shield(lifecycle_task)
        except asyncio.CancelledError:
            pass
        except Exception:
            # Preserve the initiating request cancellation. The detached task's
            # callback reports any fail-closed lifecycle error.
            pass

        if not run.admission.done() or run.admission.cancelled():
            return
        try:
            reader = run.admission.result()
        except Exception:
            return
        await asyncio.shield(reader.aclose())

    async def _run_lifecycle(
        self,
        run: _RetainedChatRun,
        prepare: RunPreparer,
        stream_factory: ChatRunStreamFactory,
    ) -> RetainedChatRunOutcome:
        """Own reservation, preparation, delivery, and settlement in one task."""

        try:
            prepared = await self._preparation_authority.prepare_stream(
                thread_id=run.thread_id,
                prepare=prepare,
            )
        except BaseException as exc:
            await self._finish_admission_rejection(run, exc)
            return RetainedChatRunOutcome.CANCELLED

        admission_interruption: BaseException | None = None
        try:
            await self._publish_admission(run, prepared)
        except BaseException as exc:
            if (
                not run.admission.done()
                or run.admission.cancelled()
                or run.admission.exception() is not None
            ):
                await self._finish_admission_rejection(run, exc)
                return RetainedChatRunOutcome.CANCELLED
            # Cancellation may be delivered at the completed publish await after
            # the reader became visible. From that instant this is an admitted run
            # and must take the normal terminal-settlement path.
            admission_interruption = exc

        fatal_failure: BaseException | None = None
        try:
            if admission_interruption is not None:
                raise admission_interruption
            # Provider iteration cannot begin until ``start`` has received the
            # admission. This preserves an immediately ordered Stop boundary.
            await run.admission_returned.wait()
            await self._produce_stream(run, prepared, stream_factory)
        except (asyncio.CancelledError, GeneratorExit) as exc:
            _ = run.execution.select_delivery_cancellation(type(exc).__name__)
        except Exception as exc:
            _ = run.execution.select_delivery_failure(
                exception=exc,
                failure_stage="retained_producer",
            )
            _log_retained_failure(run, "Retained chat lifecycle failed.")
        except BaseException as exc:
            _ = run.execution.select_delivery_failure(type(exc).__name__)
            fatal_failure = exc

        terminal = run.execution.select_delivery_failure("RuntimeError")
        if terminal.outcome is RetainedChatRunOutcome.COMPLETED:
            terminal_bytes = _DONE_BYTES
            settlement_reason = RetainedChatRunSettlementReason.COMPLETED
        elif terminal.outcome is RetainedChatRunOutcome.CANCELLED:
            terminal_bytes = b""
            settlement_reason = (
                run.cancellation_reason or RetainedChatRunSettlementReason.CANCELLED
            )
        else:
            terminal_bytes = _FAILURE_BYTES
            settlement_reason = RetainedChatRunSettlementReason.FAILED
        settlement = asyncio.create_task(
            self._settle_or_fail(
                run,
                terminal.outcome,
                terminal_bytes,
                settlement_reason,
            ),
            name=f"retained-chat-settlement:{run.thread_id}:{run.stream_id}",
        )
        try:
            await asyncio.shield(settlement)
        except asyncio.CancelledError:
            await settlement
        if fatal_failure is not None:
            raise fatal_failure
        return terminal.outcome

    def _start_title_task_locked(
        self,
        run: _RetainedChatRun,
        request: InitialTitleGenerationRequest,
    ) -> None:
        """Start independently owned metadata work after durable admission."""

        if run.thread_id in self._title_tasks_by_thread:
            logger.warning(
                "Initial title task already exists; skipping duplicate. thread_id=%s",
                run.thread_id,
            )
            return
        if len(self._title_tasks_by_thread) >= self._limits.max_active_title_tasks:
            logger.info(
                "Initial title task capacity reached; retaining fallback. thread_id=%s",
                run.thread_id,
            )
            return
        task = asyncio.create_task(
            self._run_title_task(request),
            name=f"initial-chat-title:{run.thread_id}:{run.stream_id}",
        )
        self._title_tasks_by_thread[run.thread_id] = (run.project_id, task)
        task.add_done_callback(_consume_task_exception)

    async def _run_title_task(
        self,
        request: InitialTitleGenerationRequest,
    ) -> None:
        current = asyncio.current_task()
        updated = False
        try:
            generator = self._initial_title_generator
            if generator is not None:
                updated = await generator.generate(request)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception(
                "Initial chat title generation failed. thread_id=%s",
                request.thread_id,
            )
        finally:
            cleanup = asyncio.create_task(
                self._finish_title_task(request.thread_id, current, updated),
                name=f"initial-chat-title-cleanup:{request.thread_id}",
            )
            try:
                await asyncio.shield(cleanup)
            except asyncio.CancelledError:
                await cleanup
                raise

    async def _finish_title_task(
        self,
        thread_id: UUID,
        task: asyncio.Task[None] | None,
        updated: bool,
    ) -> None:
        """Remove title ownership even when cancellation races finalization."""

        async with self._changed:
            owned = self._title_tasks_by_thread.get(thread_id)
            if owned is None or owned[1] is not task:
                return
            del self._title_tasks_by_thread[thread_id]
            if updated:
                self._observation_changed_locked(thread_id)
            else:
                self._changed.notify_all()

    async def _finish_admission_rejection(
        self,
        run: _RetainedChatRun,
        failure: BaseException,
    ) -> None:
        rejection = asyncio.create_task(
            self._reject_admission(run, failure),
            name=f"retained-chat-rejection:{run.thread_id}:{run.stream_id}",
        )
        try:
            await asyncio.shield(rejection)
        except asyncio.CancelledError:
            await rejection

    async def _publish_admission(
        self,
        run: _RetainedChatRun,
        prepared: PreparedChatRun,
    ) -> None:
        async with self._changed:
            if run.cancellation_reason is not None:
                raise asyncio.CancelledError
            if (
                not self._accepting
                or self._active_by_thread.get(run.thread_id) is not run
                or self._active_runs_by_stream.get(run.stream_id) is not run
            ):
                raise ChatRunCapacityError("Chat run admission is closed.")
            if prepared.context.project_id != run.project_id:
                raise RuntimeError("Prepared stream changed project identity.")
            if run.admission.done() or run.reader_count != 0:
                raise RetainedChatRunInvariantError(
                    "Retained chat run admission was already published."
                )
            run.reader_count = 1
            reader = RetainedChatRunReader(
                self,
                run,
                RetainedChatReaderKind.INITIAL,
                run.request_id,
            )
            run.admission.set_result(reader)
            if (
                prepared.initial_title_request is not None
                and self._initial_title_generator is not None
            ):
                self._start_title_task_locked(
                    run,
                    prepared.initial_title_request,
                )
            self._observation_changed_locked(run.thread_id)
            lifecycle_metrics = self._lifecycle_metrics_locked()
            self._changed.notify_all()

        _log_retained_lifecycle(
            event="admitted",
            run=run,
            request_id=run.request_id,
            lifecycle_metrics=lifecycle_metrics,
        )

    async def _produce_stream(
        self,
        run: _RetainedChatRun,
        prepared: PreparedChatRun,
        stream_factory: ChatRunStreamFactory,
    ) -> None:
        stream: AsyncGenerator[StreamChunk, None] | None = None
        primary_failure: BaseException | None = None
        try:
            stream = stream_factory(prepared, run.execution)
            async for chunk in stream:
                try:
                    await self._append(
                        run,
                        encode_ui_sse_chunk(chunk).encode("utf-8"),
                    )
                except Exception as exc:
                    _ = run.execution.select_delivery_failure(
                        exception=exc,
                        failure_stage="retained_buffer_append",
                        failure_code=(
                            "retained_buffer_limit_exceeded"
                            if isinstance(exc, _RetainedBufferLimitError)
                            else None
                        ),
                    )
                    raise
        except (asyncio.CancelledError, GeneratorExit) as exc:
            primary_failure = exc
            _ = run.execution.select_delivery_cancellation(type(exc).__name__)
            raise
        except BaseException as exc:
            primary_failure = exc
            _ = run.execution.select_delivery_failure(
                exception=exc,
                failure_stage="retained_producer",
            )
            raise
        else:
            _ = run.execution.select_delivery_completion()
        finally:
            if stream is not None:
                try:
                    await stream.aclose()
                except (asyncio.CancelledError, GeneratorExit):
                    if primary_failure is None:
                        raise
                    try:
                        logger.warning(
                            "Retained chat producer cleanup was cancelled while "
                            "preserving the primary failure. thread_id=%s "
                            "project_id=%s stream_id=%s producer_request_id=%s",
                            run.thread_id,
                            run.project_id,
                            run.stream_id,
                            run.request_id,
                        )
                    except BaseException:  # noqa: BLE001
                        pass
                except Exception:
                    try:
                        logger.error(
                            "Retained chat producer stream cleanup failed. "
                            "thread_id=%s project_id=%s stream_id=%s "
                            "producer_request_id=%s",
                            run.thread_id,
                            run.project_id,
                            run.stream_id,
                            run.request_id,
                        )
                    except BaseException:  # noqa: BLE001
                        pass

    async def _append(self, run: _RetainedChatRun, chunk: bytes) -> None:
        async with self._changed:
            if (
                run.replay.byte_count + len(chunk) + len(_FAILURE_BYTES)
                > self._limits.max_stream_bytes
                or self._retained_bytes + self._reserved_terminal_bytes + len(chunk)
                > self._limits.max_total_bytes
            ):
                raise _RetainedBufferLimitError
            run.replay.append(chunk)
            self._retained_bytes += len(chunk)
            self._changed.notify_all()

    async def _settle_or_fail(
        self,
        run: _RetainedChatRun,
        outcome: RetainedChatRunOutcome,
        terminal_bytes: bytes,
        settlement_reason: RetainedChatRunSettlementReason,
    ) -> None:
        try:
            await self._settle(run, outcome, terminal_bytes, settlement_reason)
        except Exception as exc:
            run.execution.record_failure(
                failure_stage="retained_settlement",
                failure_code="retained_settlement_failed",
                exception=exc,
            )
            _log_retained_failure(run, "Retained chat settlement failed.")
            await self._fail_settlement(run, exc)
            raise

    async def _settle(
        self,
        run: _RetainedChatRun,
        outcome: RetainedChatRunOutcome,
        terminal_bytes: bytes,
        settlement_reason: RetainedChatRunSettlementReason,
    ) -> None:
        async with self._changed:
            if len(terminal_bytes) > len(_FAILURE_BYTES):
                raise RuntimeError("Terminal chat stream contract exceeds its reserve.")
            if (
                run.replay.byte_count + len(terminal_bytes)
                > self._limits.max_stream_bytes
            ):
                raise RuntimeError(
                    "Terminal chat stream contract exceeds stream limit."
                )
            if self._active_by_thread.get(run.thread_id) is not run:
                raise RetainedChatRunInvariantError(
                    "Cannot settle an inactive retained chat run."
                )
            if self._active_runs_by_stream.get(run.stream_id) is not run:
                raise RetainedChatRunInvariantError(
                    "Cannot settle an unindexed retained chat run."
                )
            if run.terminal_outcome is not None or run.invariant_error is not None:
                raise RetainedChatRunInvariantError(
                    "Retained chat run already has a terminal publication."
                )
            self._reserved_terminal_bytes -= len(_FAILURE_BYTES)
            if terminal_bytes:
                run.replay.append(terminal_bytes)
                self._retained_bytes += len(terminal_bytes)
            if run.reader_count == 0:
                self._release_buffer_locked(run)
            run.terminal_outcome = outcome
            del self._active_runs_by_stream[run.stream_id]
            del self._active_by_thread[run.thread_id]
            self._observation_changed_locked(run.thread_id)
            lifecycle_metrics = self._lifecycle_metrics_locked()
            self._changed.notify_all()

        _log_retained_lifecycle(
            event="settled",
            run=run,
            request_id=run.request_id,
            lifecycle_metrics=lifecycle_metrics,
            delivery_outcome=outcome.value,
            durable_commit_won=run.execution.durable_commit_won,
            settlement_reason=settlement_reason.value,
        )

    async def _fail_settlement(
        self,
        run: _RetainedChatRun,
        exc: Exception,
    ) -> None:
        """Wake every local waiter exceptionally and keep the thread failed closed."""

        async with self._changed:
            stream_owner = self._active_runs_by_stream.get(run.stream_id)
            thread_owner = self._active_by_thread.get(run.thread_id)
            if stream_owner not in {None, run} or thread_owner not in {None, run}:
                raise RetainedChatRunInvariantError(
                    "Cannot fail-close a retained chat run over conflicting ownership."
                )
            if run.terminal_outcome is not None or run.invariant_error is not None:
                raise RetainedChatRunInvariantError(
                    "Retained chat run already has a terminal publication."
                )
            run.invariant_error = exc
            self._active_runs_by_stream[run.stream_id] = run
            self._active_by_thread[run.thread_id] = run
            self._changed.notify_all()

    async def _next_chunk(
        self,
        run: _RetainedChatRun,
        offset: int,
    ) -> bytes | None:
        async with self._changed:
            await self._changed.wait_for(
                lambda: (
                    run.replay.chunk(offset) is not None
                    or run.terminal_outcome is not None
                    or run.invariant_error is not None
                )
            )
            chunk = run.replay.chunk(offset)
            if chunk is not None:
                return chunk
            if run.invariant_error is not None:
                raise run.invariant_error
            if run.terminal_outcome is None:
                raise RetainedChatRunInvariantError(
                    "Reader woke before retained chat terminal publication."
                )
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
            if (
                run.terminal_outcome is not None or run.invariant_error is not None
            ) and run.reader_count == 0:
                self._release_buffer_locked(run)
            lifecycle_metrics = self._lifecycle_metrics_locked()
            reader_count = run.reader_count
            self._changed.notify_all()
        _log_retained_lifecycle(
            event="consumer_detached",
            run=run,
            request_id=request_id,
            parent_request_id=(
                run.request_id if request_id != run.request_id else None
            ),
            lifecycle_metrics=lifecycle_metrics,
            consumer_kind=kind.value,
            reader_count=reader_count,
        )

    def _cancel_runs_locked(
        self,
        runs: tuple[_RetainedChatRun, ...],
        *,
        reason: RetainedChatRunSettlementReason,
    ) -> None:
        for run in runs:
            run.request_cancellation(reason)

    def _title_tasks_for_thread_locked(
        self,
        thread_id: UUID,
    ) -> tuple[asyncio.Task[None], ...]:
        owned = self._title_tasks_by_thread.get(thread_id)
        return () if owned is None else (owned[1],)

    @staticmethod
    def _cancel_title_tasks_locked(
        tasks: tuple[asyncio.Task[None], ...],
    ) -> None:
        for task in tasks:
            if not task.done() and task.cancelling() == 0:
                task.cancel()

    async def _await_quiescence(
        self,
        runs: tuple[_RetainedChatRun, ...],
        *,
        title_tasks: tuple[asyncio.Task[None], ...] = (),
        project_id: UUID,
        thread_id: UUID | None = None,
    ) -> None:
        lifecycle_tasks = {
            run.lifecycle_task for run in runs if run.lifecycle_task is not None
        }
        owned_tasks = lifecycle_tasks | set(title_tasks)
        if not owned_tasks:
            return
        # An unfinished manager-owned task is a known in-process writer, so this
        # bounded gate must fail before SQL deletion. Nested provider cleanup is a
        # separate best-effort boundary in the trusted single-process topology.
        _, pending = await asyncio.wait(
            owned_tasks,
            timeout=self._limits.quiescence_timeout_seconds,
        )
        if pending:
            async with self._changed:
                lifecycle_metrics = self._lifecycle_metrics_locked()
            _log_retained_lifecycle(
                event="quiescence_timeout",
                level=logging.ERROR,
                project_id=project_id,
                thread_id=thread_id,
                lifecycle_metrics=lifecycle_metrics,
                timeout_kind="destructive_deletion",
                pending_count=len(pending),
            )
            raise ChatRunQuiescenceError()
        _raise_settled_task_failures(owned_tasks)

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
        self._active_runs_by_stream[run.stream_id] = run
        self._active_by_thread[run.thread_id] = run
        self._reserved_terminal_bytes += len(_FAILURE_BYTES)
        # A reserved lifecycle is publicly running during preparation, matching
        # active ownership and preventing replacement before admission completes.
        self._observation_changed_locked(run.thread_id)

    async def _reject_admission(
        self,
        run: _RetainedChatRun,
        failure: BaseException,
    ) -> None:
        async with self._changed:
            if run.admission.done():
                raise RetainedChatRunInvariantError(
                    "Cannot reject an already published retained chat admission."
                )
            released_thread = False
            if self._active_by_thread.get(run.thread_id) is run:
                del self._active_by_thread[run.thread_id]
                self._reserved_terminal_bytes -= len(_FAILURE_BYTES)
                released_thread = True
            if self._active_runs_by_stream.get(run.stream_id) is run:
                del self._active_runs_by_stream[run.stream_id]
            if released_thread:
                self._observation_changed_locked(run.thread_id)
            if isinstance(failure, (asyncio.CancelledError, GeneratorExit)):
                run.admission.cancel()
            else:
                run.admission.set_exception(failure)
                # Detached cancellation paths may have no waiter; retrieve once to
                # prevent a false unhandled-future warning without changing await.
                run.admission.exception()
            self._changed.notify_all()

    def _observation_changed_locked(self, thread_id: UUID) -> None:
        """Advance current-state generation under the manager condition."""

        self._observation_generation_by_thread[thread_id] = (
            self._observation_generation_by_thread.get(thread_id, 0) + 1
        )
        self._changed.notify_all()

    def _release_buffer_locked(self, run: _RetainedChatRun) -> None:
        self._retained_bytes -= run.replay.clear()

    def _lifecycle_metrics_locked(self) -> dict[str, int]:
        return {
            "active_run_count": len(self._active_by_thread),
            "active_lifecycle_count": sum(
                run.lifecycle_task is not None and not run.lifecycle_task.done()
                for run in self._active_by_thread.values()
            ),
            "active_title_task_count": len(self._title_tasks_by_thread),
            "retained_bytes": self._retained_bytes,
            "reserved_terminal_bytes": self._reserved_terminal_bytes,
        }


def _log_retained_lifecycle(
    *,
    event: str,
    lifecycle_metrics: dict[str, int],
    run: _RetainedChatRun | None = None,
    request_id: str | None = None,
    parent_request_id: str | None = None,
    project_id: UUID | None = None,
    thread_id: UUID | None = None,
    stream_id: UUID | None = None,
    level: int = logging.INFO,
    **event_fields: object,
) -> None:
    """Emit bounded process lifecycle telemetry without stream contents."""

    try:
        if run is not None:
            project_id = run.project_id
            thread_id = run.thread_id
            stream_id = run.stream_id
        correlation = CorrelationSnapshot(
            request_id=request_id,
            parent_request_id=parent_request_id,
            project_id=project_id,
            thread_id=thread_id,
        )
        fields: dict[str, object] = {
            "chat_lifecycle_event": event,
            "stream_id": stream_id,
            **lifecycle_metrics,
            **event_fields,
        }
        visible_fields = " ".join(
            f"{key}={value}" for key, value in fields.items() if value is not None
        )
        logger.log(
            level,
            "Retained chat lifecycle event. %s",
            visible_fields,
            extra={**correlation.to_logger_extra(), **fields},
        )
    except BaseException:  # noqa: BLE001
        pass


def _consume_task_exception(
    task: asyncio.Task[object],
) -> None:
    """Retrieve any last-resort failure from a detached lifecycle."""

    if task.cancelled():
        return
    try:
        exception = task.exception()
    except Exception:
        logger.error("Retained chat lifecycle exception retrieval failed.")
        return
    if exception is not None:
        logger.error(
            "Retained chat lifecycle escaped unexpectedly. failure_stage=%s "
            "failure_code=%s error_type=%s",
            "retained_task",
            "unexpected_exception",
            type(exception).__name__,
            exc_info=(type(exception), exception, exception.__traceback__),
        )


def _log_retained_failure(run: _RetainedChatRun, message: str) -> None:
    try:
        failure = run.execution.failure
        if failure is None:
            return
        elapsed_ms = max(0, int(round((perf_counter() - run.started_at) * 1000)))
        fields = {
            **CorrelationSnapshot(
                request_id=run.request_id,
                project_id=run.project_id,
                thread_id=run.thread_id,
            ).to_logger_extra(),
            "stream_id": run.stream_id,
            "failure_stage": failure.failure_stage,
            "failure_code": failure.failure_code,
            "error_type": failure.error_type,
            "duration_ms": elapsed_ms,
        }
        logger.error(
            "%s thread_id=%s project_id=%s stream_id=%s producer_request_id=%s "
            "failure_stage=%s failure_code=%s error_type=%s duration_ms=%s",
            message,
            run.thread_id,
            run.project_id,
            run.stream_id,
            run.request_id,
            failure.failure_stage,
            failure.failure_code,
            failure.error_type,
            elapsed_ms,
            extra=fields,
            exc_info=(
                type(failure.exception),
                failure.exception,
                failure.exception.__traceback__,
            ),
        )
    except BaseException:  # noqa: BLE001
        pass


def _raise_settled_task_failures(
    tasks: set[asyncio.Task[RetainedChatRunOutcome] | asyncio.Task[None]],
) -> None:
    """Retrieve results after a shared wait, preserving fatal owner failures."""

    for task in tasks:
        if not task.cancelled():
            task.result()


def get_retained_chat_run_manager(request: Request) -> RetainedChatRunManager:
    manager = getattr(request.app.state, "retained_chat_run_manager", None)
    if not isinstance(manager, RetainedChatRunManager):
        raise RuntimeError("FastAPI app state is missing retained_chat_run_manager.")
    return manager


__all__ = [
    "RetainedChatRunAdmission",
    "RetainedChatRunCursorError",
    "RetainedChatRunLimits",
    "RetainedChatRunManager",
    "RetainedChatRunInvariantError",
    "RetainedChatRunSettlementReason",
    "RetainedChatReaderKind",
    "RetainedChatRunReader",
    "get_retained_chat_run_manager",
]
