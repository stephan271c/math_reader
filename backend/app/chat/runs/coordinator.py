"""Process-local ownership, mutation serialization, and chat-run status.

The supported deployment has one trusted user and one chat-serving backend
process. Caller thread/human UUIDs are first-committed-wins identities. A new
execution first reserves one retained task in ``_active``; that task then
prepares the run and commits its preparation transaction under the short local
mutation guard before provider execution. New submit preparation atomically
admits its human/context records. Edit and regenerate instead preserve canonical
history and prepare a replacement applied only with successful assistant
persistence. An exact active submit joins its admission while another
same-thread command fails with 409; different threads may execute concurrently
after the guard releases.

``ThreadEventBroadcaster`` publishes bounded, best-effort events. Subscriptions
own presentation only: missed output is not replayed, reconnect reports running
status without reconstructing a partial assistant, and disconnect never cancels
execution. Canonical assistant identity becomes durable only with the database
commit. Stop cancels the exact local task and database truth decides the race;
delete, Fork, and project deletion fail while a relevant task is active.

The one non-nested local mutation mutex serializes membership and existing-
thread metadata commits. Canonical reads do not acquire metadata authority, and
provider execution happens outside it. Process restart loses active tasks and
live output while preserving canonical messages. Multi-worker execution,
cross-process fencing, and authorization for mutually untrusted users are not
supported.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, field
from typing import Any, Literal
from uuid import UUID

from fastapi import Request
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.chat.enums import ChatMessageRole
from app.chat.exceptions import ChatTurnConflictError, ThreadNotFoundError
from app.chat.repository import ChatRepository
from app.chat.runs.active import (
    ActiveThreadRun,
    ChatRunCommand,
    EditRunCommand,
    RegenerateRunCommand,
    RunAdmission,
    SubmitRunCommand,
    prepared_command_intent,
)
from app.chat.runs.events import ThreadEventBroadcaster, ThreadRunSubscription
from app.chat.runs.regeneration import (
    EligibleRegeneration,
    IneligibleRegeneration,
    RegenerationAvailability,
    UnavailableRegeneration,
)
from app.chat.runs.service import PreparedChatRun
from app.chat.schemas import (
    ChatRegenerateResponseTargetRead,
    ChatRegenerationEligibleRead,
    ChatRegenerationIneligibleRead,
    ChatRegenerationUnavailableRead,
    ChatThreadMessagesChangedEventRead,
    ChatThreadRunCancelledEventRead,
    ChatThreadRunChunkEventRead,
    ChatThreadRunFailedEventRead,
    ChatThreadRunIdleEventRead,
    ChatThreadRunStartedEventRead,
    ChatThreadRunStatusEventRead,
)
from app.chat.streaming.protocol import StartChunk, StreamChunk

STOP_SETTLEMENT_TIMEOUT_SECONDS = 1.0
ELIGIBILITY_TIMEOUT_SECONDS = 1.0
SHUTDOWN_SETTLEMENT_TIMEOUT_SECONDS = 2.0
logger = logging.getLogger(__name__)

type EligibilityLoader = Callable[[], Awaitable[RegenerationAvailability]]
type ChunkPublisher = Callable[[StreamChunk], Awaitable[None]]
type CommitPublisher = Callable[[], Awaitable[None]]
type RunExecutor = Callable[
    [PreparedChatRun, ChunkPublisher, CommitPublisher],
    Awaitable[None],
]
type RunPreparer = Callable[[AsyncSession], Awaitable[PreparedChatRun]]


@dataclass(slots=True, eq=False)
class _ThreadState:
    error: str | None = None
    regeneration: RegenerationAvailability = field(
        default_factory=UnavailableRegeneration
    )
    version: int = 0
    last_run_id: UUID | None = None


class ThreadRunCoordinator:
    """Own retained tasks and the trusted-local process's sole chat write guard."""

    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._session_factory = session_factory
        self._active: dict[UUID, ActiveThreadRun] = {}
        self._states: dict[UUID, _ThreadState] = {}
        self._mutex = asyncio.Lock()
        self._local_chat_mutation_mutex = asyncio.Lock()
        self._events = ThreadEventBroadcaster(self._mutex)
        self._accepting = True
        self._background_tasks: set[asyncio.Task[Any]] = set()

    @asynccontextmanager
    async def local_chat_mutation(self) -> AsyncIterator[None]:
        """Serialize one local chat mutation through its transaction boundary.

        The trusted-local deployment has one chat-serving process, and Celery
        does not mutate ``ChatThread.metadata_json``. Membership changes, run
        reservation/preparation, and existing-thread metadata commits all use
        this one mutex. Model/provider execution must happen after it releases.
        """

        async with self._local_chat_mutation_mutex:
            async with self._mutex:
                if not self._accepting:
                    raise RuntimeError("Chat coordination is closed.")
            yield

    async def ensure_threads_inactive(self, thread_ids: tuple[UUID, ...]) -> None:
        """Fail fast when any relevant thread currently owns a retained task."""

        async with self._mutex:
            if any(thread_id in self._active for thread_id in set(thread_ids)):
                raise ChatTurnConflictError()

    async def remove_threads_runtime(self, thread_ids: tuple[UUID, ...]) -> None:
        """Remove quiescent event/status state without poisoning deleted UUIDs."""

        async with self._mutex:
            unique_ids = set(thread_ids)
            if any(thread_id in self._active for thread_id in unique_ids):
                raise ChatTurnConflictError()
            for thread_id in unique_ids:
                self._states.pop(thread_id, None)
                self._events.remove_thread_locked(thread_id)

    async def admit(
        self,
        *,
        thread_id: UUID,
        command: ChatRunCommand,
        prepare: RunPreparer,
        execute: RunExecutor,
        eligibility_loader: EligibilityLoader,
    ) -> RunAdmission:
        joined_admission: asyncio.Future[RunAdmission] | None = None
        active: ActiveThreadRun | None = None

        async with self.local_chat_mutation():
            async with self._mutex:
                existing = self._active.get(thread_id)
                if (
                    existing is not None
                    and isinstance(command, SubmitRunCommand)
                    and existing.command == command
                ):
                    joined_admission = existing.admission
                elif self._human_id_is_active_in_another_thread_locked(
                    thread_id=thread_id,
                    human_message_id=command.human_message_id,
                ):
                    raise ThreadNotFoundError()

            if joined_admission is None and isinstance(command, SubmitRunCommand):
                canonical = await self._canonical_submit_admission(
                    thread_id=thread_id,
                    human_message_id=command.human_message_id,
                )
                if canonical is not None:
                    return canonical

            if joined_admission is None:
                async with self._mutex:
                    if not self._accepting:
                        raise RuntimeError("Chat run admission is closed.")
                    existing = self._active.get(thread_id)
                    if existing is not None:
                        if (
                            isinstance(command, SubmitRunCommand)
                            and existing.command == command
                        ):
                            joined_admission = existing.admission
                            active = None
                        else:
                            raise ChatTurnConflictError()
                    else:
                        loop = asyncio.get_running_loop()
                        active = ActiveThreadRun(
                            thread_id=thread_id,
                            command=command,
                            admission=loop.create_future(),
                        )
                        active.admission.add_done_callback(_consume_future_exception)
                        state = self._states.setdefault(thread_id, _ThreadState())
                        state.error = None
                        state.regeneration = UnavailableRegeneration()
                        state.version += 1
                        self._active[thread_id] = active
                        active.task = asyncio.create_task(
                            self._coordinate(
                                active=active,
                                prepare=prepare,
                                execute=execute,
                                eligibility_loader=eligibility_loader,
                            ),
                            name=f"chat-run:{thread_id}",
                        )

        admission = joined_admission or (
            active.admission if active is not None else None
        )
        if admission is None:
            raise RuntimeError("Chat admission did not retain or join a task.")
        return await asyncio.shield(admission)

    async def _canonical_submit_admission(
        self,
        *,
        thread_id: UUID,
        human_message_id: UUID,
    ) -> RunAdmission | None:
        async with self._session_factory() as session:
            message = await ChatRepository(session).get_canonical_human_admission(
                thread_id=thread_id,
                human_message_id=human_message_id,
            )
        if message is None:
            return None
        return RunAdmission(
            thread_id=thread_id,
            human_message_id=human_message_id,
        )

    def _human_id_is_active_in_another_thread_locked(
        self,
        *,
        thread_id: UUID,
        human_message_id: UUID,
    ) -> bool:
        return any(
            owner.thread_id != thread_id
            and owner.command.human_message_id == human_message_id
            for owner in self._active.values()
        )

    async def _coordinate(
        self,
        *,
        active: ActiveThreadRun,
        prepare: RunPreparer,
        execute: RunExecutor,
        eligibility_loader: EligibilityLoader,
    ) -> None:
        outcome: Literal["completed", "failed", "cancelled", "rejected"] = "failed"
        error: str | None = None
        assistant_committed = False

        async def committed() -> None:
            nonlocal assistant_committed
            await self._mark_assistant_committed(active)
            assistant_committed = True

        try:
            async with self.local_chat_mutation():
                async with self._session_factory() as session:
                    prepared = await prepare(session)
                    if active.command != prepared_command_intent(prepared):
                        raise RuntimeError(
                            "Prepared chat run does not match the complete command intent."
                        )
                    await _validate_prepared_human_identity(session, prepared)
                    await self._commit_admission(active, prepared, session)

            await execute(
                prepared,
                lambda chunk: self.publish_chunk(active, chunk),
                committed,
            )
            if not assistant_committed:
                raise RuntimeError(
                    "Chat executor returned without a durable assistant commit."
                )
            outcome = "completed"
        except (asyncio.CancelledError, GeneratorExit):
            outcome = "completed" if assistant_committed else "cancelled"
            if not active.admission.done():
                active.admission.cancel()
        except Exception as exc:
            admitted = _admission_succeeded(active.admission)
            if admitted:
                logger.exception("Retained chat run failed.")
            if not active.admission.done():
                active.admission.set_exception(exc)
            outcome = "failed" if admitted else "rejected"
            error = _public_error(exc) if admitted else None
        finally:
            if not active.admission.done():
                active.admission.cancel()
            await self._settle_uninterruptibly(
                active=active,
                outcome=outcome,
                error=error,
                eligibility_loader=eligibility_loader,
            )

    async def _commit_admission(
        self,
        active: ActiveThreadRun,
        prepared: PreparedChatRun,
        session: AsyncSession,
    ) -> None:
        async def commit_publish_and_fulfill() -> None:
            await session.commit()
            async with self._mutex:
                if self._active.get(active.thread_id) is not active:
                    raise asyncio.CancelledError
                state = self._states.setdefault(active.thread_id, _ThreadState())
                state.error = None
                state.regeneration = UnavailableRegeneration()
                state.last_run_id = active.run_id
                state.version += 1
                self._events.publish_locked(
                    thread_id=active.thread_id,
                    event=ChatThreadMessagesChangedEventRead(
                        threadId=active.thread_id,
                        runId=active.run_id,
                    ),
                )
                if not active.admission.done():
                    active.admission.set_result(
                        RunAdmission(
                            thread_id=prepared.thread_id,
                            human_message_id=prepared.human_message_id,
                        )
                    )

        boundary = asyncio.create_task(
            commit_publish_and_fulfill(),
            name=f"chat-admission-commit:{active.thread_id}",
        )
        await _finish_before_propagating_cancellation(boundary)

    async def _mark_assistant_committed(self, active: ActiveThreadRun) -> None:
        async with self._mutex:
            state = self._states.get(active.thread_id)
            if self._active.get(active.thread_id) is not active or state is None:
                raise RuntimeError("Committed chat run lost its active owner.")
            state.version += 1
            self._events.publish_locked(
                thread_id=active.thread_id,
                event=ChatThreadMessagesChangedEventRead(
                    threadId=active.thread_id,
                    runId=active.run_id,
                ),
            )

    async def publish_chunk(
        self,
        active: ActiveThreadRun,
        chunk: StreamChunk,
    ) -> None:
        async with self._mutex:
            if self._active.get(active.thread_id) is not active:
                return
            if isinstance(chunk, StartChunk):
                if chunk.message_id is None:
                    raise RuntimeError(
                        "Chat stream start is missing assistant identity."
                    )
                self._events.publish_locked(
                    thread_id=active.thread_id,
                    event=ChatThreadRunStartedEventRead(
                        threadId=active.thread_id,
                        runId=active.run_id,
                        assistantId=UUID(chunk.message_id),
                    ),
                )
            self._events.publish_locked(
                thread_id=active.thread_id,
                event=ChatThreadRunChunkEventRead(
                    threadId=active.thread_id,
                    runId=active.run_id,
                    chunk=chunk,
                ),
            )

    async def _settle_uninterruptibly(
        self,
        *,
        active: ActiveThreadRun,
        outcome: Literal["completed", "failed", "cancelled", "rejected"],
        error: str | None,
        eligibility_loader: EligibilityLoader,
    ) -> None:
        cleanup = asyncio.create_task(
            self._settle(
                active=active,
                outcome=outcome,
                error=error,
                eligibility_loader=eligibility_loader,
            ),
            name=f"chat-run-settlement:{active.thread_id}",
        )
        await _finish_before_propagating_cancellation(cleanup, propagate=False)

    async def _settle(
        self,
        *,
        active: ActiveThreadRun,
        outcome: Literal["completed", "failed", "cancelled", "rejected"],
        error: str | None,
        eligibility_loader: EligibilityLoader,
    ) -> None:
        thread_id = active.thread_id
        async with self._mutex:
            if self._active.get(thread_id) is not active:
                return
            del self._active[thread_id]
            state = self._states.setdefault(thread_id, _ThreadState())
            state.last_run_id = active.run_id
            state.regeneration = UnavailableRegeneration()
            state.version += 1
            if outcome == "completed":
                state.error = None
            elif outcome == "failed":
                state.error = error
                self._events.publish_locked(
                    thread_id=thread_id,
                    event=ChatThreadRunFailedEventRead(
                        threadId=thread_id,
                        runId=active.run_id,
                        error=error or "The assistant response failed.",
                    ),
                )
            elif outcome == "cancelled":
                state.error = None
                self._events.publish_locked(
                    thread_id=thread_id,
                    event=ChatThreadRunCancelledEventRead(
                        threadId=thread_id,
                        runId=active.run_id,
                    ),
                )
            else:
                state.error = None
            terminal_version = state.version
            self._publish_idle_locked(thread_id, state, run_id=active.run_id)

        self._schedule_eligibility_refresh(
            thread_id=thread_id,
            expected_state=state,
            expected_version=terminal_version,
            loader=eligibility_loader,
        )

    async def stop(self, thread_id: UUID) -> None:
        async with self._mutex:
            active = self._active.get(thread_id)
            task = active.task if active is not None else None
            if task is None:
                return
            if not task.done() and task.cancelling() == 0:
                task.cancel()
        if task is asyncio.current_task():
            return
        await _await_task_bounded(task, STOP_SETTLEMENT_TIMEOUT_SECONDS)

    async def subscribe(
        self,
        thread_id: UUID,
        eligibility_loader: EligibilityLoader,
    ) -> ThreadRunSubscription:
        async with self._mutex:
            if not self._accepting:
                raise RuntimeError("Chat run coordination is closed.")
            state = self._states.setdefault(thread_id, _ThreadState())
            should_load = thread_id not in self._active
            version = state.version

        regeneration = (
            await self._load_eligibility_bounded(eligibility_loader)
            if should_load
            else UnavailableRegeneration()
        )

        async with self._mutex:
            current = self._states.get(thread_id)
            if current is not state:
                raise ThreadNotFoundError()
            if not self._accepting:
                raise RuntimeError("Chat run coordination is closed.")
            if (
                should_load
                and thread_id not in self._active
                and state.version == version
            ):
                state.regeneration = regeneration
                state.version += 1
                self._publish_idle_locked(
                    thread_id,
                    state,
                    run_id=state.last_run_id,
                )
            mailbox = self._events.begin_subscription_locked(thread_id)
            status = self._current_status_locked(thread_id, state)
            subscription = self._events.complete_subscription_locked(
                thread_id=thread_id,
                mailbox=mailbox,
                status=status,
            )
            if subscription is None:
                raise RuntimeError(
                    "Chat event subscription closed during registration."
                )
            return subscription

    async def shutdown(self) -> None:
        async with self._mutex:
            self._accepting = False
            run_tasks: set[asyncio.Task[Any]] = set()
            for active in self._active.values():
                task = active.task
                if task is None:
                    continue
                if not task.done() and task.cancelling() == 0:
                    task.cancel()
                run_tasks.add(task)
            background_tasks = set(self._background_tasks)
            for task in background_tasks:
                task.cancel()

        tasks = run_tasks | background_tasks
        if tasks:
            _done, pending = await asyncio.wait(
                tasks,
                timeout=SHUTDOWN_SETTLEMENT_TIMEOUT_SECONDS,
            )
            if pending:
                raise RuntimeError(
                    "Chat shutdown exceeded the cooperative settlement timeout."
                )
        await self._events.shutdown()

    def _schedule_eligibility_refresh(
        self,
        *,
        thread_id: UUID,
        expected_state: _ThreadState,
        expected_version: int,
        loader: EligibilityLoader,
    ) -> None:
        if not self._accepting:
            return

        async def refresh() -> None:
            regeneration = await self._load_eligibility_bounded(loader)
            async with self._mutex:
                state = self._states.get(thread_id)
                if (
                    state is None
                    or state is not expected_state
                    or thread_id in self._active
                    or state.version != expected_version
                    or not self._accepting
                ):
                    return
                state.regeneration = regeneration
                state.version += 1
                self._publish_idle_locked(
                    thread_id,
                    state,
                    run_id=state.last_run_id,
                )

        self._track_background_task(
            asyncio.create_task(
                refresh(),
                name=f"chat-regeneration-status:{thread_id}",
            )
        )

    async def _load_eligibility_bounded(
        self,
        loader: EligibilityLoader,
    ) -> RegenerationAvailability:
        async with self._mutex:
            if not self._accepting:
                return UnavailableRegeneration()
            task = asyncio.ensure_future(loader())
            self._track_background_task(task)
        try:
            done, _pending = await asyncio.wait(
                {task},
                timeout=ELIGIBILITY_TIMEOUT_SECONDS,
            )
        except asyncio.CancelledError:
            task.cancel()
            raise
        if task not in done:
            task.cancel()
            return UnavailableRegeneration()
        try:
            return task.result()
        except asyncio.CancelledError:
            return UnavailableRegeneration()
        except Exception:
            logger.warning(
                "Regeneration availability lookup failed.",
                exc_info=True,
            )
            return UnavailableRegeneration()

    def _track_background_task(self, task: asyncio.Task[Any]) -> None:
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)
        task.add_done_callback(_consume_background_result)

    def _current_status_locked(
        self,
        thread_id: UUID,
        state: _ThreadState,
    ) -> ChatThreadRunStatusEventRead:
        active = self._active.get(thread_id)
        running = active is not None
        return ChatThreadRunStatusEventRead(
            threadId=thread_id,
            activity="running" if running else "idle",
            activeRunId=active.run_id if active is not None else None,
            error=None if running else state.error,
            regeneration=_serialize_regeneration(
                UnavailableRegeneration() if running else state.regeneration
            ),
        )

    def _publish_idle_locked(
        self,
        thread_id: UUID,
        state: _ThreadState,
        *,
        run_id: UUID | None,
    ) -> None:
        self._events.publish_locked(
            thread_id=thread_id,
            event=ChatThreadRunIdleEventRead(
                threadId=thread_id,
                runId=run_id,
                error=state.error,
                regeneration=_serialize_regeneration(state.regeneration),
            ),
        )


def _serialize_regeneration(regeneration: RegenerationAvailability):
    if isinstance(regeneration, EligibleRegeneration):
        return ChatRegenerationEligibleRead(
            target=ChatRegenerateResponseTargetRead(
                humanMessageId=regeneration.target.human_message_id,
                expectedAssistantMessageId=(
                    regeneration.target.expected_assistant_message_id
                ),
            )
        )
    if isinstance(regeneration, IneligibleRegeneration):
        return ChatRegenerationIneligibleRead()
    return ChatRegenerationUnavailableRead()


async def _validate_prepared_human_identity(
    session: AsyncSession,
    prepared: PreparedChatRun,
) -> None:
    if not session.in_transaction():
        raise RuntimeError("Chat admission requires an active preparation transaction.")
    human_message = await ChatRepository(session).get_message_by_role(
        thread_id=prepared.thread_id,
        message_id=prepared.human_message_id,
        role=ChatMessageRole.human,
    )
    if human_message is None:
        raise RuntimeError("Prepared chat run human message does not match admission.")
    durable_turn_id = human_message.turn_id
    if durable_turn_id is None or UUID(str(durable_turn_id)) != prepared.turn_id:
        raise RuntimeError("Prepared chat run turn does not match admission.")


def _admission_succeeded(admission: asyncio.Future[RunAdmission]) -> bool:
    if not admission.done() or admission.cancelled():
        return False
    return admission.exception() is None


def _consume_future_exception(future: asyncio.Future[Any]) -> None:
    if future.cancelled():
        return
    with suppress(BaseException):
        future.exception()


def _consume_background_result(task: asyncio.Future[Any]) -> None:
    with suppress(BaseException):
        task.result()


async def _finish_before_propagating_cancellation(
    task: asyncio.Task[Any],
    *,
    propagate: bool = True,
) -> Any:
    cancelled = False
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            cancelled = True
    result = task.result()
    if cancelled and propagate:
        raise asyncio.CancelledError
    return result


async def _await_task_bounded(task: asyncio.Task[Any], timeout: float) -> bool:
    if task is asyncio.current_task():
        return task.done()
    try:
        await asyncio.wait_for(asyncio.shield(task), timeout=timeout)
    except asyncio.TimeoutError:
        return False
    except (asyncio.CancelledError, Exception):
        return True
    return True


def get_thread_run_coordinator(request: Request) -> ThreadRunCoordinator:
    coordinator = getattr(request.app.state, "thread_run_coordinator", None)
    if not isinstance(coordinator, ThreadRunCoordinator):
        raise RuntimeError("FastAPI app state is missing thread_run_coordinator.")
    return coordinator


def _public_error(exc: BaseException) -> str:
    del exc
    return "The assistant response failed."


__all__ = [
    "ChatRunCommand",
    "EditRunCommand",
    "RegenerateRunCommand",
    "RunAdmission",
    "SubmitRunCommand",
    "ThreadRunCoordinator",
    "ThreadRunSubscription",
    "get_thread_run_coordinator",
]
