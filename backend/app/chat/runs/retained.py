"""Process-owned execution and bounded replay for active chat streams.

The manager deliberately retains only one API process's active producers. SQL
messages and canonical checkpoint references remain durable truth; buffered UI
Message Stream bytes are disposable browser-refresh support.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import aclosing, asynccontextmanager
from dataclasses import dataclass, field
from enum import StrEnum
from time import monotonic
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
MAX_TERMINAL_CHAT_RUNS = 32
TERMINAL_CHAT_RUN_TTL_SECONDS = 30.0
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


class _RetainedChatRunPhase(StrEnum):
    """Process-local execution phase, independent of replay retention."""

    PREPARING = "preparing"
    SCHEDULED = "scheduled"
    PRODUCING = "producing"
    SETTLING = "settling"
    TERMINAL = "terminal"
    REJECTED = "rejected"
    BROKEN = "broken"


@dataclass(frozen=True, slots=True)
class RetainedChatRunLimits:
    """Fixed in-memory limits for the trusted single-process topology."""

    max_stream_bytes: int = MAX_RETAINED_STREAM_BYTES
    max_active_runs: int = MAX_ACTIVE_CHAT_RUNS
    max_total_bytes: int = MAX_TOTAL_RETAINED_BYTES
    max_terminal_runs: int = MAX_TERMINAL_CHAT_RUNS
    terminal_ttl_seconds: float = TERMINAL_CHAT_RUN_TTL_SECONDS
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
        if self.max_terminal_runs < 0:
            raise ValueError("Terminal retained chat run limit cannot be negative.")
        if self.terminal_ttl_seconds < 0:
            raise ValueError("Terminal retained chat run TTL cannot be negative.")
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
    settled: asyncio.Future[RetainedChatRunOutcome]
    admission_task: asyncio.Task[object] | None
    phase: _RetainedChatRunPhase = _RetainedChatRunPhase.PREPARING
    chunks: list[bytes] = field(default_factory=list)
    byte_count: int = 0
    reader_count: int = 0
    task: asyncio.Task[None] | None = None
    cancellation_reason: RetainedChatRunSettlementReason | None = None
    delivery_outcome: RetainedChatRunOutcome | None = None
    settled_at: float | None = None

    def promote(self, task: asyncio.Task[None]) -> None:
        """Install the sole producer after canonical preparation commits."""

        if (
            self.phase is not _RetainedChatRunPhase.PREPARING
            or self.admission_task is None
            or self.task is not None
            or self.delivery_outcome is not None
            or self.settled_at is not None
            or self.settled.done()
        ):
            raise RetainedChatRunInvariantError(
                "Cannot promote a retained chat run outside preparation."
            )
        self.task = task
        self.admission_task = None
        self.phase = _RetainedChatRunPhase.SCHEDULED

    def enter_producer(self) -> None:
        """Distinguish producer entry from cancellation before scheduling."""

        if (
            self.phase is not _RetainedChatRunPhase.SCHEDULED
            or self.task is not asyncio.current_task()
            or self.admission_task is not None
            or self.delivery_outcome is not None
            or self.settled_at is not None
            or self.settled.done()
        ):
            raise RetainedChatRunInvariantError(
                "Cannot enter retained chat production from the current phase."
            )
        self.phase = _RetainedChatRunPhase.PRODUCING

    def validate_producer_append(self) -> None:
        """Validate the producer-owned lifecycle boundary before buffer mutation."""

        if (
            self.phase is not _RetainedChatRunPhase.PRODUCING
            or self.admission_task is not None
            or self.task is not asyncio.current_task()
            or self.delivery_outcome is not None
            or self.settled_at is not None
            or self.settled.done()
        ):
            if self.phase is _RetainedChatRunPhase.TERMINAL:
                raise RetainedChatRunInvariantError(
                    "Cannot append to a settled retained chat run."
                )
            raise RetainedChatRunInvariantError(
                "Cannot append outside retained chat production."
            )

    def begin_terminal_settlement(
        self,
        outcome: RetainedChatRunOutcome,
        *,
        settled_at: float,
    ) -> None:
        """Select terminal state before manager accounting is finalized."""

        if self.phase not in {
            _RetainedChatRunPhase.SCHEDULED,
            _RetainedChatRunPhase.PRODUCING,
        }:
            raise RetainedChatRunInvariantError(
                "Cannot settle a retained chat run more than once."
            )
        if (
            self.admission_task is not None
            or self.task is None
            or self.delivery_outcome is not None
            or self.settled_at is not None
            or self.settled.done()
        ):
            raise RetainedChatRunInvariantError(
                "Cannot settle a retained chat run more than once."
            )
        self.delivery_outcome = outcome
        self.settled_at = settled_at
        self.phase = _RetainedChatRunPhase.SETTLING

    def publish_terminal_settlement(self) -> None:
        """Publish the aggregate's selected outcome after manager settlement."""

        if (
            self.phase is not _RetainedChatRunPhase.SETTLING
            or self.admission_task is not None
            or self.delivery_outcome is None
            or self.settled_at is None
            or self.task is None
            or self.settled.done()
        ):
            raise RetainedChatRunInvariantError(
                "Cannot publish an incomplete retained chat settlement."
            )
        outcome = self.delivery_outcome
        self.task = None
        self.phase = _RetainedChatRunPhase.TERMINAL
        self.settled.set_result(outcome)

    def reject(self) -> None:
        """Release a reservation that never promoted a producer."""

        if (
            self.phase is not _RetainedChatRunPhase.PREPARING
            or self.admission_task is None
            or self.task is not None
            or self.delivery_outcome is not None
            or self.settled_at is not None
            or self.settled.done()
        ):
            raise RetainedChatRunInvariantError(
                "Cannot reject a retained chat run after promotion."
            )
        self.admission_task = None
        self.phase = _RetainedChatRunPhase.REJECTED
        self.settled.set_result(RetainedChatRunOutcome.CANCELLED)

    def fail_closed(self, exc: Exception) -> None:
        """Wake waiters but retain active ownership after settlement breaks."""

        pre_settlement_failure = self.phase in {
            _RetainedChatRunPhase.SCHEDULED,
            _RetainedChatRunPhase.PRODUCING,
        }
        terminal_publication_failure = self.phase is _RetainedChatRunPhase.SETTLING
        if (
            (not pre_settlement_failure and not terminal_publication_failure)
            or self.admission_task is not None
            or self.task is None
            or (self.phase is _RetainedChatRunPhase.SCHEDULED and not self.task.done())
            or self.settled.done()
            or (
                pre_settlement_failure
                and (self.delivery_outcome is not None or self.settled_at is not None)
            )
            or (
                terminal_publication_failure
                and (self.delivery_outcome is None or self.settled_at is None)
            )
        ):
            raise RetainedChatRunInvariantError(
                "Cannot fail-close the retained chat run from the current phase."
            )
        self.delivery_outcome = None
        self.settled_at = None
        self.phase = _RetainedChatRunPhase.BROKEN
        self.settled.set_exception(exc)
        # Manager-owned waiters may never attach after an invariant break.
        # Retrieve now to prevent a detached-future warning; later awaits still
        # raise the original exception.
        self.settled.exception()

    def request_cancellation(
        self,
        reason: RetainedChatRunSettlementReason,
        *,
        include_preparation: bool,
    ) -> None:
        """Cancel the task mechanically owned by the current active phase."""

        if self.phase is _RetainedChatRunPhase.PREPARING:
            task = self.admission_task if include_preparation else None
        elif self.phase in {
            _RetainedChatRunPhase.SCHEDULED,
            _RetainedChatRunPhase.PRODUCING,
            _RetainedChatRunPhase.SETTLING,
        }:
            task = self.task
        elif self.phase in {
            _RetainedChatRunPhase.TERMINAL,
            _RetainedChatRunPhase.REJECTED,
            _RetainedChatRunPhase.BROKEN,
        }:
            return
        else:
            raise RetainedChatRunInvariantError(
                "Retained chat run has an unknown cancellation phase."
            )
        if (
            task is not None
            and not task.done()
            and task.cancelling() == 0
            and not self.execution.durable_commit_won
        ):
            self.cancellation_reason = reason
            task.cancel()

    @property
    def has_active_producer_task(self) -> bool:
        return (
            self.phase
            in {
                _RetainedChatRunPhase.SCHEDULED,
                _RetainedChatRunPhase.PRODUCING,
            }
            and self.task is not None
            and not self.task.done()
        )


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
        self._runs_by_stream: dict[UUID, _RetainedChatRun] = {}
        self._active_by_thread: dict[UUID, _RetainedChatRun] = {}
        self._thread_fences: dict[UUID, tuple[UUID, UUID]] = {}
        self._project_fences: dict[UUID, UUID] = {}
        self._retained_bytes = 0
        self._reserved_terminal_bytes = 0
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
        """Reserve, prepare once, and start one process-owned producer."""

        run = _RetainedChatRun(
            stream_id=uuid4(),
            thread_id=thread_id,
            project_id=project_id,
            request_id=request_id,
            execution=RetainedChatRunExecution(),
            settled=asyncio.get_running_loop().create_future(),
            admission_task=asyncio.current_task(),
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
                if prepared.context.project_id != project_id:
                    raise RuntimeError("Prepared stream changed project identity.")
                run.reader_count = 1
                reader = RetainedChatRunReader(
                    self,
                    run,
                    RetainedChatReaderKind.INITIAL,
                    run.request_id,
                )
                task = asyncio.create_task(
                    self._produce(run, prepared, stream_factory),
                    name=f"retained-chat-run:{thread_id}:{run.stream_id}",
                )
                run.promote(task)
                task.add_done_callback(lambda task: self._producer_task_done(run, task))
                promoted = True
                lifecycle_metrics = self._lifecycle_metrics_locked()
                self._changed.notify_all()
        except BaseException:
            if promoted and reader is not None:
                await asyncio.shield(reader.aclose())
            else:
                await asyncio.shield(self._release_rejected_reservation(run))
            raise

        _log_retained_lifecycle(
            event="admitted",
            run=run,
            request_id=run.request_id,
            lifecycle_metrics=lifecycle_metrics,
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
        missed_run: _RetainedChatRun | None = None
        async with self._changed:
            self._prune_locked(monotonic())
            run = self._runs_by_stream.get(stream_id)
            if run is None:
                miss_reason = "unknown"
            elif run.thread_id != thread_id:
                miss_reason = "thread_mismatch"
                run = None
            elif run.phase is _RetainedChatRunPhase.TERMINAL:
                miss_reason = "terminal"
                missed_run = run
                run = None
            elif run.phase is _RetainedChatRunPhase.BROKEN:
                run.settled.result()
                raise RetainedChatRunInvariantError(
                    "Broken retained chat run has a successful settlement."
                )
            elif run.settled.done():
                run.settled.result()
                raise RetainedChatRunInvariantError(
                    "Nonterminal retained chat run has a successful settlement."
                )
            elif self._active_by_thread.get(thread_id) is not run:
                raise RetainedChatRunInvariantError(
                    "Known nonterminal retained chat run is not active for its thread."
                )
            else:
                miss_reason = None
                run.reader_count += 1
                reader = RetainedChatRunReader(
                    self,
                    run,
                    RetainedChatReaderKind.RESUME,
                    request_id,
                )
            lifecycle_metrics = self._lifecycle_metrics_locked()

        if run is None:
            _log_retained_lifecycle(
                event="resume_missed",
                run=missed_run,
                request_id=request_id,
                parent_request_id=(
                    missed_run.request_id if missed_run is not None else None
                ),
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

    async def cancel(
        self,
        *,
        thread_id: UUID,
        stream_id: UUID,
        request_id: str | None = None,
    ) -> RetainedChatRunOutcome | None:
        """Cancel the exact producer and return its retained-delivery outcome."""

        async with self._changed:
            run = self._runs_by_stream.get(stream_id)
            if run is None or run.thread_id != thread_id:
                run = None
                outcome = None
            elif run.phase is _RetainedChatRunPhase.TERMINAL:
                outcome = run.delivery_outcome
            else:
                outcome = None
                run.request_cancellation(
                    RetainedChatRunSettlementReason.EXPLICIT_STOP,
                    include_preparation=False,
                )
                settlement = run.settled
            if run is None or outcome is not None:
                settlement = None
            lifecycle_metrics = self._lifecycle_metrics_locked()

        _log_retained_lifecycle(
            event="stop_requested",
            run=run,
            request_id=request_id,
            parent_request_id=run.request_id if run is not None else None,
            thread_id=thread_id,
            stream_id=stream_id,
            lifecycle_metrics=lifecycle_metrics,
        )

        # Stop is intent ordered against an asynchronous durable commit. A committed
        # assistant wins even while the browser still looks active; awaiting the
        # run-owned settlement (not task scheduling) lets DELETE return the same 204
        # for either the completed or cancelled winner.
        if settlement is not None:
            outcome = await asyncio.shield(settlement)
            async with self._changed:
                lifecycle_metrics = self._lifecycle_metrics_locked()
        _log_retained_lifecycle(
            event="stop_settled",
            run=run,
            request_id=request_id,
            parent_request_id=run.request_id if run is not None else None,
            thread_id=thread_id,
            stream_id=stream_id,
            lifecycle_metrics=lifecycle_metrics,
            delivery_outcome=outcome.value if outcome is not None else "absent",
        )
        return outcome

    async def is_thread_active(self, thread_id: UUID) -> bool:
        async with self._changed:
            return thread_id in self._active_by_thread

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

    async def remove_thread_lifecycle(self, thread_ids: tuple[UUID, ...]) -> None:
        """Forget settled stream metadata without permanently poisoning UUIDs."""

        unique_ids = set(thread_ids)
        async with self._changed:
            if any(thread_id in self._active_by_thread for thread_id in unique_ids):
                raise RuntimeError("Cannot remove active retained chat lifecycle.")
            for run in tuple(self._runs_by_stream.values()):
                if run.thread_id in unique_ids:
                    if run.phase is not _RetainedChatRunPhase.TERMINAL:
                        raise RuntimeError(
                            "Cannot remove unsettled retained chat lifecycle."
                        )
                    self._remove_terminal_index_locked(run, reason="deletion")
            self._changed.notify_all()

    async def prune(self) -> None:
        """Expire bounded terminal metadata without touching active producers."""

        async with self._changed:
            self._prune_locked(monotonic())

    async def shutdown(self) -> None:
        """Stop admission and settle all producers before agent teardown."""

        async with self._changed:
            self._accepting = False
            runs = tuple(self._active_by_thread.values())
            self._cancel_runs_locked(
                runs,
                reason=RetainedChatRunSettlementReason.SHUTDOWN_CANCELLED,
            )
            settlements = {run.settled for run in runs}

        if not settlements:
            return
        _, pending = await asyncio.wait(
            settlements,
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
                "Retained chat producers did not settle before shutdown timeout."
            )
        await asyncio.gather(*settlements)

    async def _produce(
        self,
        run: _RetainedChatRun,
        prepared: PreparedChatRun,
        stream_factory: ChatRunStreamFactory,
    ) -> None:
        run.enter_producer()
        try:
            stream = stream_factory(prepared, run.execution)
            async with aclosing(stream):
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
                    run.execution.select_delivery_terminal(
                        RetainedChatRunOutcome.COMPLETED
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

    async def _append(self, run: _RetainedChatRun, chunk: bytes) -> None:
        async with self._changed:
            run.validate_producer_append()
            if self._active_by_thread.get(run.thread_id) is not run:
                raise RetainedChatRunInvariantError(
                    "Cannot append from an inactive retained chat run."
                )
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
            self._retained_bytes += len(chunk)
            self._changed.notify_all()

    def _producer_task_done(
        self,
        run: _RetainedChatRun,
        task: asyncio.Task[None],
    ) -> None:
        if not task.done():
            self._report_producer_invariant(
                run,
                "Retained chat producer callback received an unfinished task.",
            )
            return
        _consume_task_exception(task)
        if run.phase is _RetainedChatRunPhase.TERMINAL:
            if (
                run.admission_task is not None
                or run.task is not None
                or run.delivery_outcome is None
                or run.settled_at is None
                or not run.settled.done()
                or run.settled.cancelled()
                or run.settled.result() is not run.delivery_outcome
            ):
                self._report_producer_invariant(
                    run,
                    "Terminal retained chat run has inconsistent producer state.",
                )
            return
        if run.phase is _RetainedChatRunPhase.BROKEN:
            if (
                run.admission_task is not None
                or run.task is not task
                or run.delivery_outcome is not None
                or run.settled_at is not None
                or not run.settled.done()
                or run.settled.cancelled()
                or run.settled.exception() is None
            ):
                self._report_producer_invariant(
                    run,
                    "Broken retained chat run has inconsistent producer state.",
                )
            return
        if run.phase is _RetainedChatRunPhase.SETTLING:
            if (
                run.admission_task is not None
                or run.task is not task
                or run.delivery_outcome is None
                or run.settled_at is None
                or run.settled.done()
            ):
                self._report_producer_invariant(
                    run,
                    "Settling retained chat run has inconsistent producer state.",
                )
                return
            fatal = asyncio.create_task(
                self._fail_settlement(
                    run,
                    RetainedChatRunInvariantError(
                        "Retained chat producer exited during terminal publication."
                    ),
                ),
                name=(
                    f"retained-chat-fatal-settlement:{run.thread_id}:{run.stream_id}"
                ),
            )
            fatal.add_done_callback(_consume_task_exception)
            return
        if run.phase not in {
            _RetainedChatRunPhase.SCHEDULED,
            _RetainedChatRunPhase.PRODUCING,
        }:
            self._report_producer_invariant(
                run,
                "Retained chat producer exited from an impossible phase.",
            )
            return
        if (
            run.admission_task is not None
            or run.task is not task
            or run.delivery_outcome is not None
            or run.settled_at is not None
            or run.settled.done()
        ):
            self._report_producer_invariant(
                run,
                "Retained chat producer phase disagrees with its owned state.",
            )
            return
        if run.phase is _RetainedChatRunPhase.PRODUCING:
            if task.cancelled():
                exc: Exception = RetainedChatRunInvariantError(
                    "Retained chat producer exited without resolving settlement."
                )
            else:
                task_exception = task.exception()
                exc = (
                    task_exception
                    if isinstance(task_exception, Exception)
                    else RetainedChatRunInvariantError(
                        "Retained chat producer exited without resolving settlement."
                    )
                )
            fatal = asyncio.create_task(
                self._fail_settlement(run, exc),
                name=(
                    f"retained-chat-fatal-settlement:{run.thread_id}:{run.stream_id}"
                ),
            )
            fatal.add_done_callback(_consume_task_exception)
            return
        outcome = (
            RetainedChatRunOutcome.CANCELLED
            if task.cancelled()
            else RetainedChatRunOutcome.FAILED
        )
        if task.cancelled():
            settlement_reason = (
                run.cancellation_reason or RetainedChatRunSettlementReason.CANCELLED
            )
        else:
            settlement_reason = RetainedChatRunSettlementReason.FAILED
        terminal_bytes = b"" if task.cancelled() else _FAILURE_BYTES
        settlement = asyncio.create_task(
            self._settle_or_fail(run, outcome, terminal_bytes, settlement_reason),
            name=f"retained-chat-prestart-settlement:{run.thread_id}:{run.stream_id}",
        )
        settlement.add_done_callback(_consume_task_exception)

    def _report_producer_invariant(
        self,
        run: _RetainedChatRun,
        message: str,
    ) -> None:
        """Report an impossible callback shape without leaking callback errors."""

        exc = RetainedChatRunInvariantError(message)
        logger.error(
            "Retained chat producer ownership invariant failed. phase=%s "
            "thread_id=%s stream_id=%s",
            run.phase.value,
            run.thread_id,
            run.stream_id,
            exc_info=(type(exc), exc, exc.__traceback__),
        )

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
            settled_at = monotonic()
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
            run.begin_terminal_settlement(outcome, settled_at=settled_at)
            self._reserved_terminal_bytes -= len(_FAILURE_BYTES)
            if terminal_bytes:
                run.chunks.append(terminal_bytes)
                run.byte_count += len(terminal_bytes)
                self._retained_bytes += len(terminal_bytes)
            if run.reader_count == 0:
                self._release_buffer_locked(run)
            self._prune_locked(settled_at)
            del self._active_by_thread[run.thread_id]
            lifecycle_metrics = self._lifecycle_metrics_locked()
            run.publish_terminal_settlement()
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
            run.fail_closed(exc)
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
                    or run.phase
                    in {
                        _RetainedChatRunPhase.TERMINAL,
                        _RetainedChatRunPhase.BROKEN,
                    }
                )
            )
            if offset < len(run.chunks):
                return run.chunks[offset]
            if run.phase is _RetainedChatRunPhase.BROKEN:
                run.settled.result()
            if run.phase is not _RetainedChatRunPhase.TERMINAL:
                raise RetainedChatRunInvariantError(
                    "Reader woke outside a terminal retained chat run phase."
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
            if run.phase in {
                _RetainedChatRunPhase.TERMINAL,
                _RetainedChatRunPhase.BROKEN,
            }:
                if not run.settled.done():
                    raise RetainedChatRunInvariantError(
                        "Completed retained chat run has no published settlement."
                    )
            elif run.settled.done():
                raise RetainedChatRunInvariantError(
                    "Active retained chat run has an early settlement."
                )
            if (
                run.phase
                in {
                    _RetainedChatRunPhase.TERMINAL,
                    _RetainedChatRunPhase.BROKEN,
                }
                and run.reader_count == 0
            ):
                self._release_buffer_locked(run)
            self._prune_locked(monotonic())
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
            run.request_cancellation(reason, include_preparation=True)

    async def _await_quiescence(
        self,
        runs: tuple[_RetainedChatRun, ...],
        *,
        project_id: UUID,
        thread_id: UUID | None = None,
    ) -> None:
        settlements = {run.settled for run in runs}
        if not settlements:
            return
        # An unsettled manager-owned task is a known in-process writer, so this
        # bounded gate must fail before SQL deletion. Nested provider cleanup is a
        # separate best-effort boundary in the trusted single-process topology.
        _, pending = await asyncio.wait(
            settlements,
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
        await asyncio.gather(*settlements)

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
        self._runs_by_stream[run.stream_id] = run
        self._active_by_thread[run.thread_id] = run
        self._reserved_terminal_bytes += len(_FAILURE_BYTES)

    async def _release_rejected_reservation(self, run: _RetainedChatRun) -> None:
        async with self._changed:
            run.reject()
            if self._active_by_thread.get(run.thread_id) is run:
                del self._active_by_thread[run.thread_id]
                self._reserved_terminal_bytes -= len(_FAILURE_BYTES)
            if self._runs_by_stream.get(run.stream_id) is run:
                del self._runs_by_stream[run.stream_id]
            self._changed.notify_all()

    def _prune_locked(self, now: float) -> None:
        terminal = [
            run
            for run in self._runs_by_stream.values()
            if run.phase
            in {
                _RetainedChatRunPhase.SETTLING,
                _RetainedChatRunPhase.TERMINAL,
            }
            and run.settled_at is not None
        ]
        terminal.sort(key=lambda run: run.settled_at or 0.0)
        expired = {
            run
            for run in terminal
            if now - (run.settled_at or now) >= self._limits.terminal_ttl_seconds
        }
        overflow = max(0, len(terminal) - self._limits.max_terminal_runs)
        for run in terminal:
            if run in expired:
                self._remove_terminal_index_locked(run, reason="ttl")
                if overflow > 0:
                    overflow -= 1
                continue
            if overflow > 0:
                self._remove_terminal_index_locked(run, reason="capacity")
                overflow -= 1

    def _remove_terminal_index_locked(
        self,
        run: _RetainedChatRun,
        *,
        reason: str,
    ) -> None:
        if self._runs_by_stream.get(run.stream_id) is not run:
            return
        del self._runs_by_stream[run.stream_id]
        if run.reader_count == 0:
            self._release_buffer_locked(run)
        _log_retained_lifecycle(
            event="pruned",
            run=run,
            request_id=run.request_id,
            lifecycle_metrics=self._lifecycle_metrics_locked(),
            prune_reason=reason,
        )

    def _release_buffer_locked(self, run: _RetainedChatRun) -> None:
        if run.byte_count == 0:
            return
        self._retained_bytes -= run.byte_count
        run.byte_count = 0
        run.chunks.clear()

    def _lifecycle_metrics_locked(self) -> dict[str, int]:
        return {
            "active_run_count": len(self._active_by_thread),
            "active_producer_count": sum(
                run.has_active_producer_task for run in self._active_by_thread.values()
            ),
            "retained_stream_count": len(self._runs_by_stream),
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
    "RetainedChatRunExecution",
    "RetainedChatRunDeliveryTerminal",
    "RetainedChatRunInvariantError",
    "RetainedChatRunOutcome",
    "RetainedChatRunSettlementReason",
    "RetainedChatReaderKind",
    "RetainedChatRunReader",
    "get_retained_chat_run_manager",
]
