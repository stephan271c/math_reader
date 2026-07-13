"""Process-local ownership and current-state projection for backend chat runs.

Chat concurrency has deliberately separate, non-overlapping authorities:

* this coordinator's sole thread slot orders submit/edit/regenerate, Stop, and
  destructive same-thread mutations;
* project membership is acquired before thread mutation leases (sorted by
  thread UUID when there are several) for create/fork/delete membership changes;
* the repository's short database row lock serializes durable thread-metadata
  merges across sessions and processes;
* the coordinator mutex, monotonic revision, and broadcaster barrier order live
  snapshot publication; and
* caller-provided IDs plus database uniqueness resolve ambiguous create replies.

The coordinator and project membership authority are process-local.  They are
correct for the supported single chat-serving worker deployment and do not
claim to fence a second API worker; only the database metadata boundary is
cross-process.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from contextlib import suppress
from dataclasses import dataclass, field
from typing import Any, Literal
from uuid import UUID

from fastapi import Request
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.chat.enums import ChatMessageRole
from app.chat.exceptions import ChatTurnConflictError, ThreadNotFoundError
from app.chat.repository import ChatRepository
from app.chat.runs.active import (
    ActiveRun,
    ChatRunCommand,
    EditRunCommand,
    RegenerateRunCommand,
    RunAdmission,
    SubmitRunCommand,
)
from app.chat.runs.events import (
    ThreadEventBroadcaster,
    ThreadEventType,
    ThreadRunSubscription,
)
from app.chat.runs.project_membership import (
    ProjectThreadMembershipAuthority,
    ProjectThreadMembershipLease,
)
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
    ChatThreadRunSnapshotRead,
)
from app.chat.streaming.projection import (
    AssistantCommitProjection,
    CapturedLiveAssistant,
)
from app.chat.streaming.protocol import StreamChunk

STOP_SETTLEMENT_TIMEOUT_SECONDS = 1.0
ELIGIBILITY_TIMEOUT_SECONDS = 1.0
SHUTDOWN_SETTLEMENT_TIMEOUT_SECONDS = 2.0
logger = logging.getLogger(__name__)

type RunStatus = Literal["idle", "running", "failed", "cancelled"]
type EligibilityLoader = Callable[[], Awaitable[RegenerationAvailability]]
type ChunkPublisher = Callable[[StreamChunk], Awaitable[None]]
type CommitPublisher = Callable[[], Awaitable[None]]
type CommitReservation = Callable[[], Awaitable[AssistantCommitProjection | None]]
type RunExecutor = Callable[
    [PreparedChatRun, ChunkPublisher, CommitReservation, CommitPublisher],
    Awaitable[None],
]
type RunPreparer = Callable[[AsyncSession], Awaitable[PreparedChatRun]]


@dataclass(slots=True, eq=False)
class ThreadMutationLease:
    coordinator: ThreadRunCoordinator
    thread_id: UUID
    released: bool = False

    async def release(self) -> None:
        if self.released:
            return
        await self.coordinator._release_mutation_lease(self)


@dataclass(slots=True)
class _ThreadState:
    authority: ActiveRun | ThreadMutationLease | None = None
    mutation_waiters: int = 0
    status: Literal["idle", "failed", "cancelled"] = "idle"
    error: str | None = None
    regeneration: RegenerationAvailability = field(
        default_factory=UnavailableRegeneration
    )
    version: int = 0


@dataclass(frozen=True, slots=True)
class _SnapshotProjection:
    thread_id: UUID
    status: RunStatus
    assistant: CapturedLiveAssistant | None
    error: str | None
    regeneration: RegenerationAvailability
    version: int


class ThreadRunCoordinator:
    """Own one exact retained attempt or destructive mutation per thread.

    Run executors are application-owned collaborators and must cooperate with
    task cancellation before the assistant commit reservation. Shutdown is
    bounded and reports a contract violation rather than claiming it can stop
    arbitrary cancellation-resistant Python code.
    """

    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._session_factory = session_factory
        self._states: dict[UUID, _ThreadState] = {}
        self._evicted: set[UUID] = set()
        self._mutex = asyncio.Lock()
        self._authority_changed = asyncio.Condition(self._mutex)
        self._events = ThreadEventBroadcaster(self._mutex)
        self._project_memberships = ProjectThreadMembershipAuthority()
        self._accepting = True
        self._projection_tasks: set[asyncio.Task[Any]] = set()

    async def admit(
        self,
        *,
        thread_id: UUID,
        command: ChatRunCommand,
        prepare: RunPreparer,
        execute: RunExecutor,
        eligibility_loader: EligibilityLoader,
    ) -> RunAdmission:
        loop = asyncio.get_running_loop()
        active = ActiveRun(
            thread_id=thread_id,
            command=command,
            admission=loop.create_future(),
        )
        active.admission.add_done_callback(_consume_future_exception)
        async with self._authority_changed:
            if not self._accepting:
                raise RuntimeError("Chat run admission is closed.")
            if thread_id in self._evicted:
                raise ThreadNotFoundError()
            state = self._states.setdefault(thread_id, _ThreadState())
            if state.authority is not None or state.mutation_waiters:
                raise ChatTurnConflictError()
            state.authority = active
            state.version += 1
            active.task = asyncio.create_task(
                self._coordinate(
                    active=active,
                    prepare=prepare,
                    execute=execute,
                    eligibility_loader=eligibility_loader,
                ),
                name=f"chat-run:{thread_id}",
            )

        try:
            return await asyncio.shield(active.admission)
        except asyncio.CancelledError:
            await self._cancel_from_request(active)
            raise

    async def _coordinate(
        self,
        *,
        active: ActiveRun,
        prepare: RunPreparer,
        execute: RunExecutor,
        eligibility_loader: EligibilityLoader,
    ) -> None:
        outcome: Literal["completed", "failed", "cancelled"] = "failed"
        error: str | None = None
        try:
            async with self._session_factory() as session:
                prepared = await prepare(session)
                await self._commit_admission(active, prepared, session)
            active.ensure_execution_allowed()
            await execute(
                prepared,
                lambda chunk: self.publish_chunk(active, chunk),
                lambda: self.reserve_assistant_commit(active),
                lambda: self.mark_assistant_committed(active),
            )
            async with self._mutex:
                active.verify_executor_completion()
            outcome = "completed"
        except (asyncio.CancelledError, GeneratorExit):
            outcome = "cancelled"
        except Exception as exc:
            if active.is_admitted:
                logger.exception("Retained chat run failed.")
                outcome = "failed"
                error = _public_error(exc)
            elif not active.admission.done():
                active.admission.set_exception(exc)
        finally:
            if not active.is_admitted:
                if not active.admission.done():
                    active.admission.cancel()
                await self._reject_preparation(active)
            else:
                await self._settle_uninterruptibly(
                    active=active,
                    outcome=outcome,
                    error=error,
                    eligibility_loader=eligibility_loader,
                )

    async def _commit_admission(
        self,
        active: ActiveRun,
        prepared: PreparedChatRun,
        session: AsyncSession,
    ) -> None:
        if not active.matches_prepared_intent(prepared):
            raise RuntimeError(
                "Prepared chat run does not match the complete command intent."
            )
        await _validate_prepared_human_identity(session, prepared)
        async with self._mutex:
            if self._active_state(active) is None or not self._accepting:
                raise asyncio.CancelledError
            active.begin_admission_commit(prepared)

        async def commit_publish_and_fulfill() -> None:
            await session.commit()
            async with self._mutex:
                state = self._active_state(active)
                if state is None:
                    raise asyncio.CancelledError
                active.finish_admission_commit(prepared)
                state.status = "idle"
                state.error = None
                state.regeneration = UnavailableRegeneration()
                state.version += 1
                self._publish_current_locked(
                    active.thread_id,
                    state,
                    "thread.messages.changed",
                )
                if not active.admission.done():
                    active.admission.set_result(
                        RunAdmission(
                            thread_id=prepared.thread_id,
                            human_message_id=prepared.human_message_id,
                        )
                    )

        boundary = asyncio.create_task(commit_publish_and_fulfill())
        await _await_uninterruptibly(boundary)

    async def _cancel_from_request(self, active: ActiveRun) -> None:
        async with self._mutex:
            if self._active_state(active) is None:
                return
            if active.cancel_from_request() and active.task is not None:
                active.task.cancel()

    async def _reject_preparation(self, active: ActiveRun) -> None:
        async with self._authority_changed:
            state = self._active_state(active)
            if state is None:
                return
            state.authority = None
            state.version += 1
            self._authority_changed.notify_all()

    async def reserve_assistant_commit(
        self,
        active: ActiveRun,
    ) -> AssistantCommitProjection | None:
        """Order Stop before any durable assistant persistence can begin."""

        async with self._mutex:
            if self._active_state(active) is None:
                raise asyncio.CancelledError
            projection = active.reserve_assistant_commit()
            self._states[active.thread_id].version += 1
            return projection

    async def mark_assistant_committed(self, active: ActiveRun) -> None:
        """Publish canonical message change only after its database commit."""

        async with self._mutex:
            state = self._active_state(active)
            if state is None:
                return
            if not active.mark_assistant_committed():
                return
            state.version += 1
            self._events.retire_snapshot_publisher_locked(active.thread_id)
            self._publish_current_locked(
                active.thread_id,
                state,
                "thread.messages.changed",
            )

    async def publish_chunk(self, active: ActiveRun, chunk: StreamChunk) -> None:
        async with self._mutex:
            state = self._active_state(active)
            if state is None:
                return
            revision = active.apply_chunk(chunk)
            if revision is None:
                return
            self._events.request_snapshot_locked(
                thread_id=active.thread_id,
                revision=revision,
                publisher=lambda requested_revision, watermark: (
                    self._publish_live_snapshot(
                        active,
                        requested_revision,
                        watermark,
                    )
                ),
            )

    async def _publish_live_snapshot(
        self,
        active: ActiveRun,
        requested_revision: int,
        publication_watermark: int,
    ) -> None:
        async with self._mutex:
            state = self._active_state(active)
            if state is None:
                return
            projection = self._capture_projection_locked(active.thread_id, state)
            captured = projection.assistant
            if captured is None or captured.revision < requested_revision:
                return
        snapshot = self._materialize_projection(projection)
        await asyncio.sleep(0)
        async with self._mutex:
            state = self._active_state(active)
            if state is None or not active.permits_live_publication:
                return
            self._events.publish_locked(
                thread_id=active.thread_id,
                event_type="thread.run.snapshot",
                snapshot=snapshot,
                watermark=publication_watermark,
            )

    async def _settle_uninterruptibly(
        self,
        *,
        active: ActiveRun,
        outcome: Literal["completed", "failed", "cancelled"],
        error: str | None,
        eligibility_loader: EligibilityLoader,
    ) -> None:
        cleanup = asyncio.create_task(
            self._settle(
                active=active,
                outcome=outcome,
                error=error,
                eligibility_loader=eligibility_loader,
            )
        )
        await _await_uninterruptibly(cleanup)

    async def _settle(
        self,
        *,
        active: ActiveRun,
        outcome: Literal["completed", "failed", "cancelled"],
        error: str | None,
        eligibility_loader: EligibilityLoader,
    ) -> None:
        thread_id = active.thread_id
        async with self._authority_changed:
            state = self._active_state(active)
            if state is None:
                return
            if active.completion_won:
                outcome = "completed"
                error = None
            active.discard_live_assistant()
            self._events.retire_snapshot_publisher_locked(thread_id)
            if outcome == "completed":
                state.status = "idle"
                state.error = None
                event_type: ThreadEventType = "thread.run.snapshot"
            elif outcome == "failed":
                state.status = "failed"
                state.error = error
                event_type = "thread.run.failed"
            else:
                state.status = "cancelled"
                state.error = None
                event_type = "thread.run.cancelled"
            state.regeneration = UnavailableRegeneration()
            state.authority = None
            state.version += 1
            terminal_version = state.version
            self._publish_current_locked(thread_id, state, event_type)
            self._authority_changed.notify_all()
        self._schedule_eligibility_refresh(
            thread_id=thread_id,
            expected_version=terminal_version,
            loader=eligibility_loader,
        )

    async def stop(self, thread_id: UUID) -> None:
        async with self._mutex:
            state = self._states.get(thread_id)
            active = (
                state.authority
                if state is not None and isinstance(state.authority, ActiveRun)
                else None
            )
            if active is None or active.task is None:
                return
            if active.request_stop():
                active.discard_live_assistant()
                self._events.retire_snapshot_publisher_locked(thread_id)
                active.task.cancel()
            if not active.stop_waits_for_settlement:
                return
            task = active.task
        if task is asyncio.current_task():
            return
        await _await_task_bounded(task, STOP_SETTLEMENT_TIMEOUT_SECONDS)

    async def subscribe(
        self,
        thread_id: UUID,
        eligibility_loader: EligibilityLoader,
    ) -> ThreadRunSubscription:
        while True:
            async with self._mutex:
                if thread_id in self._evicted:
                    raise ThreadNotFoundError()
                if not self._accepting:
                    raise RuntimeError("Chat run coordination is closed.")
                state = self._states.setdefault(thread_id, _ThreadState())
                mailbox = self._events.begin_subscription_locked(thread_id)
                version = state.version
                authority = state.authority
                projection = self._capture_projection_locked(thread_id, state)
                privately_owned = authority is not None
            try:
                regeneration = (
                    projection.regeneration
                    if privately_owned
                    else await self._load_eligibility_bounded(eligibility_loader)
                )
                projection = _SnapshotProjection(
                    thread_id=projection.thread_id,
                    status=projection.status,
                    assistant=projection.assistant,
                    error=projection.error,
                    regeneration=regeneration,
                    version=projection.version,
                )
                snapshot = self._materialize_projection(projection)
                async with self._mutex:
                    state = self._states.get(thread_id)
                    if state is None or thread_id in self._evicted:
                        self._events.abort_subscription_locked(thread_id, mailbox)
                        raise ThreadNotFoundError()
                    if not self._accepting:
                        self._events.abort_subscription_locked(thread_id, mailbox)
                        raise RuntimeError("Chat run coordination is closed.")
                    if mailbox.closed:
                        self._events.abort_subscription_locked(thread_id, mailbox)
                        continue
                    if (
                        not privately_owned
                        and state.version == version
                        and state.authority is authority
                    ):
                        state.regeneration = regeneration
                    subscription = self._events.complete_subscription_locked(
                        thread_id=thread_id,
                        mailbox=mailbox,
                        snapshot=snapshot,
                    )
                    if subscription is not None:
                        return subscription
            except BaseException:
                async with self._mutex:
                    self._events.abort_subscription_locked(thread_id, mailbox)
                raise

    async def evict(self, lease: ThreadMutationLease) -> None:
        await self.evict_all((lease,))

    async def evict_all(self, leases: tuple[ThreadMutationLease, ...]) -> None:
        """Atomically consume exact mutation leases and fence their threads."""

        async with self._authority_changed:
            self._validate_eviction_leases_locked(leases)

            for lease in leases:
                lease.released = True
                thread_id = lease.thread_id
                self._evicted.add(thread_id)
                self._states.pop(thread_id, None)
                self._events.evict_locked(thread_id)
            self._authority_changed.notify_all()

    async def commit_then_evict(
        self,
        *,
        commit: Callable[[], Awaitable[None]],
        leases: tuple[ThreadMutationLease, ...],
    ) -> None:
        """Settle durable deletion and coordinator eviction before cancellation."""

        async def settle() -> None:
            async with self._authority_changed:
                self._validate_eviction_leases_locked(leases)
            await commit()
            await self.evict_all(leases)

        task = asyncio.create_task(settle(), name="chat-thread-deletion-settlement")
        cancelled = False
        while not task.done():
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                cancelled = True
        task.result()
        if cancelled:
            raise asyncio.CancelledError

    def _validate_eviction_leases_locked(
        self,
        leases: tuple[ThreadMutationLease, ...],
    ) -> None:
        thread_ids: set[UUID] = set()
        for lease in leases:
            if lease.coordinator is not self:
                raise RuntimeError(
                    "Thread eviction lease belongs to another coordinator."
                )
            state = self._states.get(lease.thread_id)
            if (
                lease.thread_id in thread_ids
                or lease.released
                or state is None
                or state.authority is not lease
            ):
                raise RuntimeError(
                    "Thread eviction requires its active mutation lease."
                )
            thread_ids.add(lease.thread_id)

    async def acquire_mutation_lease(self, thread_id: UUID) -> ThreadMutationLease:
        """Wait for and reserve the coordinator's sole per-thread authority."""

        async with self._authority_changed:
            if thread_id in self._evicted:
                raise ThreadNotFoundError()
            if not self._accepting:
                raise RuntimeError("Chat run coordination is closed.")
            state = self._states.setdefault(thread_id, _ThreadState())
            state.mutation_waiters += 1
            try:
                await self._authority_changed.wait_for(
                    lambda: (
                        state.authority is None
                        or thread_id in self._evicted
                        or not self._accepting
                    )
                )
                if thread_id in self._evicted:
                    raise ThreadNotFoundError()
                if not self._accepting:
                    raise RuntimeError("Chat run coordination is closed.")
                lease = ThreadMutationLease(
                    coordinator=self,
                    thread_id=thread_id,
                )
                state.authority = lease
                state.version += 1
                return lease
            finally:
                state.mutation_waiters -= 1
                self._authority_changed.notify_all()

    async def acquire_project_membership_lease(
        self,
        project_id: UUID,
    ) -> ProjectThreadMembershipLease:
        """Fence one project's thread membership through its transaction."""

        return await self._project_memberships.acquire(project_id)

    async def _release_mutation_lease(self, lease: ThreadMutationLease) -> None:
        async with self._authority_changed:
            if lease.released:
                return
            state = self._states.get(lease.thread_id)
            if state is not None and state.authority is lease:
                state.authority = None
                state.version += 1
                self._authority_changed.notify_all()
            lease.released = True

    async def shutdown(self) -> None:
        await self._project_memberships.shutdown()
        async with self._authority_changed:
            self._accepting = False
            run_tasks: set[asyncio.Task[Any]] = set()
            for state in self._states.values():
                active = (
                    state.authority if isinstance(state.authority, ActiveRun) else None
                )
                if active is None or active.task is None:
                    continue
                if active.request_stop():
                    active.task.cancel()
                run_tasks.add(active.task)
            projection_tasks = set(self._projection_tasks)
            for task in projection_tasks:
                task.cancel()
            self._authority_changed.notify_all()

        tasks = run_tasks | projection_tasks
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
                    or state.authority is not None
                    or state.version != expected_version
                    or not self._accepting
                ):
                    return
                state.regeneration = regeneration
                state.version += 1
                self._publish_current_locked(
                    thread_id,
                    state,
                    "thread.run.snapshot",
                )

        self._track_projection_task(
            asyncio.create_task(
                refresh(),
                name=f"chat-regeneration-projection:{thread_id}",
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
            self._track_projection_task(task)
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

    def _track_projection_task(self, task: asyncio.Task[Any]) -> None:
        self._projection_tasks.add(task)
        task.add_done_callback(self._projection_tasks.discard)
        task.add_done_callback(_consume_background_result)

    def _active_state(self, active: ActiveRun) -> _ThreadState | None:
        state = self._states.get(active.thread_id)
        return state if state is not None and state.authority is active else None

    def _capture_projection_locked(
        self,
        thread_id: UUID,
        state: _ThreadState,
    ) -> _SnapshotProjection:
        active = state.authority if isinstance(state.authority, ActiveRun) else None
        running = active is not None and active.is_admitted
        assistant = None if active is None else active.capture_live_assistant()
        return _SnapshotProjection(
            thread_id=thread_id,
            status="running" if running else state.status,
            assistant=assistant,
            error=None if running else state.error,
            regeneration=(UnavailableRegeneration() if running else state.regeneration),
            version=state.version,
        )

    def _publish_current_locked(
        self,
        thread_id: UUID,
        state: _ThreadState,
        event_type: ThreadEventType,
    ) -> None:
        projection = self._capture_projection_locked(thread_id, state)
        if projection.assistant is not None:
            raise RuntimeError("Live assistant projection must occur outside mutex.")
        self._events.publish_locked(
            thread_id=thread_id,
            event_type=event_type,
            snapshot=self._materialize_projection(projection),
        )

    @staticmethod
    def _materialize_projection(
        projection: _SnapshotProjection,
    ) -> ChatThreadRunSnapshotRead:
        return ChatThreadRunSnapshotRead(
            threadId=projection.thread_id,
            status=projection.status,
            assistant=(
                None if projection.assistant is None else projection.assistant.read()
            ),
            error=projection.error,
            regeneration=_serialize_regeneration(projection.regeneration),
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


def _consume_future_exception(future: asyncio.Future[Any]) -> None:
    if future.cancelled():
        return
    with suppress(BaseException):
        future.exception()


def _consume_background_result(task: asyncio.Future[Any]) -> None:
    with suppress(BaseException):
        task.result()


async def _await_uninterruptibly(task: asyncio.Task[Any]) -> None:
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            continue
    with suppress(asyncio.CancelledError):
        task.result()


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
    "ProjectThreadMembershipLease",
    "RunAdmission",
    "SubmitRunCommand",
    "ThreadMutationLease",
    "ThreadRunCoordinator",
    "ThreadRunSubscription",
    "get_thread_run_coordinator",
]
