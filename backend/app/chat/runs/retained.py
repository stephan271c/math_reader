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
from typing import Protocol
from uuid import UUID, uuid4

from fastapi import Request

from app.chat.exceptions import (
    ChatRunActiveError,
    ChatRunCapacityError,
    ChatRunQuiescenceError,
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


class RetainedChatRunOutcome(StrEnum):
    """Terminal retained-delivery result, independent of canonical SQL commit."""

    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass(frozen=True, slots=True)
class RetainedChatRunDeliveryTerminal:
    """First selected retained-delivery classification shared by both owners."""

    outcome: RetainedChatRunOutcome
    error_type: str | None = None


@dataclass(slots=True)
class RetainedChatRunExecution:
    """Run-owned handoff separating canonical commit from retained delivery."""

    _durable_commit_won: bool = False
    _delivery_terminal: RetainedChatRunDeliveryTerminal | None = None

    @property
    def durable_commit_won(self) -> bool:
        return self._durable_commit_won

    @property
    def delivery_terminal(self) -> RetainedChatRunDeliveryTerminal | None:
        return self._delivery_terminal

    def mark_durable_commit_won(self) -> None:
        self._durable_commit_won = True

    def select_delivery_terminal(
        self,
        outcome: RetainedChatRunOutcome,
        *,
        error_type: str | None = None,
    ) -> RetainedChatRunDeliveryTerminal:
        if self._delivery_terminal is None:
            self._delivery_terminal = RetainedChatRunDeliveryTerminal(
                outcome=outcome,
                error_type=error_type,
            )
        return self._delivery_terminal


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


class RetainedChatRunCursorErrorReason(StrEnum):
    """Why a byte cursor cannot address the active retained stream."""

    NEGATIVE = "negative"
    PAST_END = "past_end"
    NOT_EVENT_BOUNDARY = "not_event_boundary"


class RetainedChatRunCursorError(ValueError):
    """An explicit retained byte cursor does not name an event boundary."""

    def __init__(
        self,
        *,
        reason: RetainedChatRunCursorErrorReason,
        cursor: int,
        retained_end: int,
    ) -> None:
        self.reason = reason
        self.cursor = cursor
        self.retained_end = retained_end
        super().__init__(
            f"Retained chat cursor is {reason.value}: "
            f"cursor={cursor}, retained_end={retained_end}."
        )


@dataclass(frozen=True, slots=True)
class RetainedChatRunLimits:
    """Fixed in-memory limits for the trusted single-process topology."""

    max_stream_bytes: int = MAX_RETAINED_STREAM_BYTES
    max_active_runs: int = MAX_ACTIVE_CHAT_RUNS
    max_total_bytes: int = MAX_TOTAL_RETAINED_BYTES
    shutdown_timeout_seconds: float = CHAT_RUN_SHUTDOWN_TIMEOUT_SECONDS
    quiescence_timeout_seconds: float = CHAT_RUN_QUIESCENCE_TIMEOUT_SECONDS

    def __post_init__(self) -> None:
        if self.max_stream_bytes < len(_FAILURE_BYTES):
            raise ValueError("Retained stream limit cannot fit the failure contract.")
        if self.max_active_runs < 1:
            raise ValueError("Active retained chat run limit must be positive.")
        if self.max_total_bytes < len(_FAILURE_BYTES):
            raise ValueError(
                "Total retained byte limit cannot fit one failure contract."
            )
        if self.shutdown_timeout_seconds <= 0:
            raise ValueError("Retained chat run shutdown timeout must be positive.")
        if self.quiescence_timeout_seconds <= 0:
            raise ValueError("Retained chat run quiescence timeout must be positive.")


@dataclass(slots=True, eq=False)
class _RetainedChatRun:
    stream_id: UUID
    thread_id: UUID
    project_id: UUID
    request_id: str
    execution: RetainedChatRunExecution
    admission: asyncio.Future[RetainedChatRunReader]
    admission_returned: asyncio.Event
    lifecycle_task: asyncio.Task[RetainedChatRunOutcome] | None = None
    chunks: list[bytes] = field(default_factory=list)
    chunk_end_offsets: list[int] = field(default_factory=list)
    byte_count: int = 0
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


class RetainedChatObservationSubscription:
    """One bounded, disposable signal stream for replacement observations."""

    def __init__(
        self,
        manager: RetainedChatRunManager,
        thread_id: UUID,
        *,
        queue_size: int,
    ) -> None:
        self._manager = manager
        self.thread_id = thread_id
        self._signals: asyncio.Queue[bool] = asyncio.Queue(maxsize=queue_size)
        self._closed = False

    async def wait_for_change(self) -> bool:
        """Return false after disconnect or overflow retires this subscriber."""

        if self._closed:
            return False
        return await self._signals.get()

    async def aclose(self) -> None:
        await self._manager._close_observation_subscription(self)

    def _publish_locked(self) -> bool:
        if self._closed:
            return False
        try:
            self._signals.put_nowait(True)
        except asyncio.QueueFull:
            self._retire_locked()
            return False
        return True

    def _retire_locked(self) -> None:
        if self._closed:
            return
        self._closed = True
        while not self._signals.empty():
            self._signals.get_nowait()
        self._signals.put_nowait(False)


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
        limits: RetainedChatRunLimits | None = None,
    ) -> None:
        self._preparation_authority = preparation_authority
        self._limits = limits or RetainedChatRunLimits()
        self._mutex = asyncio.Lock()
        self._changed = asyncio.Condition(self._mutex)
        self._active_runs_by_stream: dict[UUID, _RetainedChatRun] = {}
        self._active_by_thread: dict[UUID, _RetainedChatRun] = {}
        self._thread_fences: dict[UUID, tuple[UUID, UUID]] = {}
        self._project_fences: dict[UUID, UUID] = {}
        self._retained_bytes = 0
        self._reserved_terminal_bytes = 0
        self._observation_generation_by_thread: dict[UUID, int] = {}
        self._observers_by_thread: dict[
            UUID, set[RetainedChatObservationSubscription]
        ] = {}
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
            if cursor < 0:
                retained_end = (
                    run.byte_count
                    if run is not None and run.thread_id == thread_id
                    else 0
                )
                raise RetainedChatRunCursorError(
                    reason=RetainedChatRunCursorErrorReason.NEGATIVE,
                    cursor=cursor,
                    retained_end=retained_end,
                )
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
                chunk_offset = self._chunk_offset_for_cursor_locked(run, cursor)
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

    async def subscribe_observations(
        self,
        thread_id: UUID,
        *,
        queue_size: int = 8,
    ) -> RetainedChatObservationSubscription:
        """Register before initial sampling so no relevant change can be missed."""

        if queue_size < 1:
            raise ValueError("Observation queue size must be positive.")
        subscription = RetainedChatObservationSubscription(
            self,
            thread_id,
            queue_size=queue_size,
        )
        async with self._changed:
            self._observers_by_thread.setdefault(thread_id, set()).add(subscription)
        return subscription

    async def _close_observation_subscription(
        self,
        subscription: RetainedChatObservationSubscription,
    ) -> None:
        async with self._changed:
            observers = self._observers_by_thread.get(subscription.thread_id)
            if observers is not None:
                observers.discard(subscription)
                if not observers:
                    del self._observers_by_thread[subscription.thread_id]
            subscription._retire_locked()

    @asynccontextmanager
    async def quiesce_thread(
        self,
        *,
        thread_id: UUID,
        project_id: UUID,
    ) -> AsyncIterator[None]:
        """Fence one owner, cancel its reservation/producer, and await settlement.

        The logical fence is installed under the manager mutex, but producer
        settlement and all caller SQL/checkpoint work happen without that mutex.
        Callers acquire this fence before ``ChatMutationAuthority``.
        """

        token = uuid4()
        async with self._changed:
            await self._changed.wait_for(
                lambda: (
                    thread_id not in self._thread_fences
                    and project_id not in self._project_fences
                )
            )
            self._thread_fences[thread_id] = (token, project_id)
            run = self._active_by_thread.get(thread_id)
            runs = (run,) if run is not None else ()
            self._cancel_runs_locked(
                runs,
                reason=RetainedChatRunSettlementReason.DESTRUCTIVE_DELETION,
            )

        try:
            await self._await_quiescence(
                runs,
                project_id=project_id,
                thread_id=thread_id,
            )
            yield
        finally:
            async with self._changed:
                if self._thread_fences.get(thread_id) == (token, project_id):
                    del self._thread_fences[thread_id]
                self._changed.notify_all()

    @asynccontextmanager
    async def quiesce_project(self, project_id: UUID) -> AsyncIterator[None]:
        """Fence a project and settle every reservation/producer it owns."""

        token = uuid4()
        async with self._changed:
            await self._changed.wait_for(
                lambda: (
                    project_id not in self._project_fences
                    and all(
                        fenced_project_id != project_id
                        for _, fenced_project_id in self._thread_fences.values()
                    )
                )
            )
            self._project_fences[project_id] = token
            runs = tuple(
                run
                for run in self._active_by_thread.values()
                if run.project_id == project_id
            )
            self._cancel_runs_locked(
                runs,
                reason=RetainedChatRunSettlementReason.DESTRUCTIVE_DELETION,
            )

        try:
            await self._await_quiescence(runs, project_id=project_id)
            yield
        finally:
            async with self._changed:
                if self._project_fences.get(project_id) == token:
                    del self._project_fences[project_id]
                self._changed.notify_all()

    @asynccontextmanager
    async def fence_fork_source(
        self,
        *,
        thread_id: UUID,
        project_id: UUID,
    ) -> AsyncIterator[None]:
        """Reject an active source and keep it stable during canonical Fork."""

        token = uuid4()
        async with self._changed:
            if (
                thread_id in self._active_by_thread
                or thread_id in self._thread_fences
                or project_id in self._project_fences
            ):
                raise ChatRunActiveError()
            self._thread_fences[thread_id] = (token, project_id)
        try:
            yield
        finally:
            async with self._changed:
                if self._thread_fences.get(thread_id) == (token, project_id):
                    del self._thread_fences[thread_id]
                self._changed.notify_all()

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

        if not lifecycle_tasks:
            return
        _, pending = await asyncio.wait(
            lifecycle_tasks,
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
        await asyncio.gather(*lifecycle_tasks)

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
            outcome = (
                RetainedChatRunOutcome.COMPLETED
                if run.execution.durable_commit_won
                else RetainedChatRunOutcome.CANCELLED
            )
            run.execution.select_delivery_terminal(
                outcome,
                error_type=(
                    None
                    if outcome is RetainedChatRunOutcome.COMPLETED
                    else type(exc).__name__
                ),
            )
        except Exception as exc:
            run.execution.select_delivery_terminal(
                RetainedChatRunOutcome.FAILED,
                error_type=type(exc).__name__,
            )
            logger.exception(
                "Retained chat lifecycle failed. thread_id=%s project_id=%s "
                "stream_id=%s producer_request_id=%s error_type=%s",
                run.thread_id,
                run.project_id,
                run.stream_id,
                run.request_id,
                type(exc).__name__,
            )
        except BaseException as exc:
            run.execution.select_delivery_terminal(
                RetainedChatRunOutcome.FAILED,
                error_type=type(exc).__name__,
            )
            fatal_failure = exc

        terminal = (
            run.execution.delivery_terminal
            or run.execution.select_delivery_terminal(
                RetainedChatRunOutcome.FAILED,
                error_type="RuntimeError",
            )
        )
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
            if (
                run.cancellation_reason is not None
                or run.thread_id in self._thread_fences
                or run.project_id in self._project_fences
            ):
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
        try:
            stream = stream_factory(prepared, run.execution)
            try:
                async for chunk in stream:
                    await self._append(
                        run,
                        encode_ui_sse_chunk(chunk).encode("utf-8"),
                    )
            except (asyncio.CancelledError, GeneratorExit) as exc:
                outcome = (
                    RetainedChatRunOutcome.COMPLETED
                    if run.execution.durable_commit_won
                    else RetainedChatRunOutcome.CANCELLED
                )
                run.execution.select_delivery_terminal(
                    outcome,
                    error_type=(
                        None
                        if outcome is RetainedChatRunOutcome.COMPLETED
                        else type(exc).__name__
                    ),
                )
                raise
            except Exception as exc:
                run.execution.select_delivery_terminal(
                    RetainedChatRunOutcome.FAILED,
                    error_type=type(exc).__name__,
                )
                raise
            else:
                run.execution.select_delivery_terminal(RetainedChatRunOutcome.COMPLETED)
            finally:
                try:
                    await stream.aclose()
                except (asyncio.CancelledError, GeneratorExit):
                    raise
                except Exception:
                    logger.exception(
                        "Retained chat producer stream cleanup failed. "
                        "thread_id=%s project_id=%s stream_id=%s "
                        "producer_request_id=%s",
                        run.thread_id,
                        run.project_id,
                        run.stream_id,
                        run.request_id,
                    )
        except (asyncio.CancelledError, GeneratorExit) as exc:
            run.execution.select_delivery_terminal(
                (
                    RetainedChatRunOutcome.COMPLETED
                    if run.execution.durable_commit_won
                    else RetainedChatRunOutcome.CANCELLED
                ),
                error_type=(
                    None if run.execution.durable_commit_won else type(exc).__name__
                ),
            )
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
            run.execution.select_delivery_terminal(
                RetainedChatRunOutcome.FAILED,
                error_type=type(exc).__name__,
            )
            logger.exception(
                "Retained chat producer failed. thread_id=%s project_id=%s "
                "stream_id=%s producer_request_id=%s error_type=%s",
                run.thread_id,
                run.project_id,
                run.stream_id,
                run.request_id,
                type(exc).__name__,
            )

    async def _append(self, run: _RetainedChatRun, chunk: bytes) -> None:
        async with self._changed:
            if (
                run.byte_count + len(chunk) + len(_FAILURE_BYTES)
                > self._limits.max_stream_bytes
                or self._retained_bytes + self._reserved_terminal_bytes + len(chunk)
                > self._limits.max_total_bytes
            ):
                failure = _RetainedBufferLimitError()
                run.execution.select_delivery_terminal(
                    RetainedChatRunOutcome.FAILED,
                    error_type=type(failure).__name__,
                )
                raise failure
            run.chunks.append(chunk)
            run.byte_count += len(chunk)
            run.chunk_end_offsets.append(run.byte_count)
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
            if run.byte_count + len(terminal_bytes) > self._limits.max_stream_bytes:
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
                run.chunks.append(terminal_bytes)
                run.byte_count += len(terminal_bytes)
                run.chunk_end_offsets.append(run.byte_count)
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
                    offset < len(run.chunks)
                    or run.terminal_outcome is not None
                    or run.invariant_error is not None
                )
            )
            if offset < len(run.chunks):
                return run.chunks[offset]
            if run.invariant_error is not None:
                raise run.invariant_error
            if run.terminal_outcome is None:
                raise RetainedChatRunInvariantError(
                    "Reader woke before retained chat terminal publication."
                )
            return None

    @staticmethod
    def _chunk_offset_for_cursor_locked(
        run: _RetainedChatRun,
        cursor: int,
    ) -> int:
        """Map one validated byte/event boundary to its next retained chunk."""

        if cursor < 0:
            raise RetainedChatRunCursorError(
                reason=RetainedChatRunCursorErrorReason.NEGATIVE,
                cursor=cursor,
                retained_end=run.byte_count,
            )
        if cursor > run.byte_count:
            raise RetainedChatRunCursorError(
                reason=RetainedChatRunCursorErrorReason.PAST_END,
                cursor=cursor,
                retained_end=run.byte_count,
            )
        if cursor == 0:
            return 0

        boundary_index = bisect_left(run.chunk_end_offsets, cursor)
        if (
            boundary_index == len(run.chunk_end_offsets)
            or run.chunk_end_offsets[boundary_index] != cursor
        ):
            raise RetainedChatRunCursorError(
                reason=RetainedChatRunCursorErrorReason.NOT_EVENT_BOUNDARY,
                cursor=cursor,
                retained_end=run.byte_count,
            )
        return boundary_index + 1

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

    async def _await_quiescence(
        self,
        runs: tuple[_RetainedChatRun, ...],
        *,
        project_id: UUID,
        thread_id: UUID | None = None,
    ) -> None:
        lifecycle_tasks = {
            run.lifecycle_task for run in runs if run.lifecycle_task is not None
        }
        if not lifecycle_tasks:
            return
        # An unfinished manager-owned task is a known in-process writer, so this
        # bounded gate must fail before SQL deletion. Nested provider cleanup is a
        # separate best-effort boundary in the trusted single-process topology.
        _, pending = await asyncio.wait(
            lifecycle_tasks,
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
        await asyncio.gather(*lifecycle_tasks)

    def _reserve_locked(self, run: _RetainedChatRun) -> None:
        if not self._accepting:
            raise ChatRunCapacityError("Chat run admission is closed.")
        if (
            run.thread_id in self._thread_fences
            or run.project_id in self._project_fences
        ):
            raise ChatRunCapacityError("Chat run admission is fenced.")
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
        """Publish a nonblocking replacement-snapshot signal under manager lock."""

        self._observation_generation_by_thread[thread_id] = (
            self._observation_generation_by_thread.get(thread_id, 0) + 1
        )
        observers = self._observers_by_thread.get(thread_id)
        if not observers:
            return
        retired = {observer for observer in observers if not observer._publish_locked()}
        observers.difference_update(retired)
        if not observers:
            del self._observers_by_thread[thread_id]

    def _release_buffer_locked(self, run: _RetainedChatRun) -> None:
        if run.byte_count == 0:
            return
        self._retained_bytes -= run.byte_count
        run.byte_count = 0
        run.chunks.clear()
        run.chunk_end_offsets.clear()

    def _lifecycle_metrics_locked(self) -> dict[str, int]:
        return {
            "active_run_count": len(self._active_by_thread),
            "active_lifecycle_count": sum(
                run.lifecycle_task is not None and not run.lifecycle_task.done()
                for run in self._active_by_thread.values()
            ),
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


def _consume_task_exception(
    task: asyncio.Task[RetainedChatRunOutcome],
) -> None:
    """Retrieve any last-resort failure from a detached lifecycle."""

    if task.cancelled():
        return
    try:
        exception = task.exception()
    except Exception:
        logger.exception("Retained chat lifecycle exception retrieval failed.")
        return
    if exception is not None:
        logger.error(
            "Retained chat lifecycle escaped unexpectedly. error_type=%s",
            type(exception).__name__,
            exc_info=exception,
        )


def get_retained_chat_run_manager(request: Request) -> RetainedChatRunManager:
    manager = getattr(request.app.state, "retained_chat_run_manager", None)
    if not isinstance(manager, RetainedChatRunManager):
        raise RuntimeError("FastAPI app state is missing retained_chat_run_manager.")
    return manager


__all__ = [
    "RetainedChatObservationSubscription",
    "RetainedChatRunAdmission",
    "RetainedChatRunCursorError",
    "RetainedChatRunCursorErrorReason",
    "RetainedChatRunLimits",
    "RetainedChatRunManager",
    "RetainedChatRunExecution",
    "RetainedChatRunDeliveryTerminal",
    "RetainedChatRunInvariantError",
    "RetainedChatRunOutcome",
    "RetainedChatRunSettlementReason",
    "RetainedChatReaderKind",
    "RetainedChatRunReader",
    "get_retained_chat_run_manager",
]
