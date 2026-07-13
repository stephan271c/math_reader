"""Process-local ownership and observation for backend-retained chat runs."""

from __future__ import annotations

import asyncio
import json
import logging
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import suppress
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Literal, cast
from uuid import UUID

from fastapi import Request
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.chat.enums import ChatMessageRole
from app.chat.exceptions import ChatTurnConflictError, ThreadNotFoundError
from app.chat.repository import ChatRepository
from app.chat.runs.service import PreparedChatRun
from app.chat.runs.regeneration import RegenerationTarget
from app.chat.schemas import (
    ChatRegenerateResponseTargetRead,
    ChatLiveAssistantRead,
    ChatThreadMessagesChangedEventRead,
    ChatThreadRunCancelledEventRead,
    ChatThreadRunCompletedEventRead,
    ChatThreadRunEventRead,
    ChatThreadRunFailedEventRead,
    ChatThreadRunSnapshotEventRead,
    ChatThreadRunSnapshotRead,
)
from app.chat.streaming.protocol import StreamChunk

MAX_PENDING_SEMANTIC_EVENTS = 16
HUB_CLEANUP_TIMEOUT_SECONDS = 1.0
ELIGIBILITY_TIMEOUT_SECONDS = 1.0
SNAPSHOT_COALESCE_SECONDS = 0.01
logger = logging.getLogger(__name__)

RunStatus = Literal["idle", "running", "completed", "failed", "cancelled"]
TerminalStatus = Literal["completed", "failed", "cancelled"]
RunEventType = Literal[
    "thread.run.snapshot",
    "thread.messages.changed",
    "thread.run.completed",
    "thread.run.failed",
    "thread.run.cancelled",
]
EligibilityLoader = Callable[[], Awaitable[RegenerationTarget | None]]
ChunkPublisher = Callable[[StreamChunk], Awaitable[None]]
CommitPublisher = Callable[[], Awaitable[None]]
CommitReservation = Callable[[], Awaitable[None]]
RunExecutor = Callable[
    [PreparedChatRun, ChunkPublisher, CommitReservation, CommitPublisher],
    Awaitable[None],
]
RunPreparer = Callable[[AsyncSession], Awaitable[PreparedChatRun]]


class _ActiveRunPhase(StrEnum):
    PREPARING = "preparing"
    GENERATING = "generating"
    COMMITTING = "committing"
    TERMINALIZING = "terminalizing"
    CANCELLING = "cancelling"
    QUIESCENT = "quiescent"


@dataclass(slots=True, eq=False)
class _ActiveRun:
    thread_id: UUID
    admission: asyncio.Future[RunAdmission]
    response_acknowledged: asyncio.Event = field(default_factory=asyncio.Event)
    phase: _ActiveRunPhase = _ActiveRunPhase.PREPARING
    task: asyncio.Task | None = None
    prepared: PreparedChatRun | None = None
    admitted: bool = False
    admission_commit_reserved: bool = False
    assistant_committed: bool = False
    assistant_commit_reserved: bool = False
    cancellation_requested: bool = False


@dataclass(frozen=True, slots=True)
class RunAdmission:
    """Durable admission plus the exact response gate for its retained owner."""

    prepared: PreparedChatRun
    _active: _ActiveRun = field(repr=False)

    def acknowledge_response(self) -> None:
        self._active.response_acknowledged.set()


@dataclass(slots=True, eq=False)
class ThreadMutationLease:
    hub: ThreadRunHub
    thread_id: UUID
    released: bool = False

    async def release(self) -> None:
        if self.released:
            return
        self.released = True
        await self.hub._release_mutation_lease(self)


class _SubscriptionClosed(Exception):
    pass


@dataclass(slots=True, eq=False)
class _Mailbox:
    records: deque[tuple[bool, ChatThreadRunEventRead]] = field(default_factory=deque)
    semantic_count: int = 0
    closed: bool = False
    overflowed: bool = False
    wake: asyncio.Event = field(default_factory=asyncio.Event)

    def offer(self, event: ChatThreadRunEventRead, *, semantic: bool) -> bool:
        if self.closed:
            return False
        if semantic:
            if self.semantic_count >= MAX_PENDING_SEMANTIC_EVENTS:
                self.close(overflowed=True)
                return False
            self.semantic_count += 1
            self.records.append((True, event))
        elif self.records and not self.records[-1][0]:
            self.records[-1] = (False, event)
        else:
            self.records.append((False, event))
        self.wake.set()
        return True

    def discard_through(self, sequence: int) -> bool:
        """Rebase an initializing subscriber at its emitted snapshot barrier."""

        if self.closed:
            return False
        retained: deque[tuple[bool, ChatThreadRunEventRead]] = deque()
        semantic_count = 0
        for semantic, event in self.records:
            if event.sequence <= sequence:
                continue
            retained.append((semantic, event))
            semantic_count += int(semantic)
        self.records = retained
        self.semantic_count = semantic_count
        return True

    async def receive(self) -> ChatThreadRunEventRead:
        while True:
            if self.records:
                semantic, event = self.records.popleft()
                if semantic:
                    self.semantic_count -= 1
                return event
            if self.closed:
                raise _SubscriptionClosed
            self.wake.clear()
            await self.wake.wait()

    def close(self, *, overflowed: bool = False) -> None:
        self.closed = True
        self.overflowed = self.overflowed or overflowed
        self.wake.set()


@dataclass(frozen=True, slots=True)
class _AssistantChunkNode:
    payload_json: str
    previous: _AssistantChunkNode | None


@dataclass(frozen=True, slots=True)
class _AssistantProjection:
    head: _AssistantChunkNode | None

    def read(self) -> ChatLiveAssistantRead | None:
        payloads: list[str] = []
        node = self.head
        while node is not None:
            payloads.append(node.payload_json)
            node = node.previous

        assistant = _ProjectedAssistant()
        for payload_json in reversed(payloads):
            assistant.apply(json.loads(payload_json))
        return assistant.read()


@dataclass(frozen=True, slots=True)
class _SnapshotProjection:
    thread_id: UUID
    busy: bool
    status: RunStatus
    assistant: _AssistantProjection | None
    error: str | None
    regeneration_target: RegenerationTarget | None
    version: int


@dataclass(slots=True)
class _LiveAssistant:
    head: _AssistantChunkNode | None = None

    def apply(self, chunk: StreamChunk) -> None:
        self.head = _AssistantChunkNode(
            payload_json=chunk.model_dump_json(by_alias=True, exclude_none=True),
            previous=self.head,
        )

    def capture(self) -> _AssistantProjection:
        return _AssistantProjection(head=self.head)


@dataclass(slots=True)
class _ProjectedAssistant:
    id: UUID | None = None
    metadata: dict | None = None
    parts: list[dict] = field(default_factory=list)

    def apply(self, payload: dict) -> None:
        chunk_type = payload["type"]
        if chunk_type == "start":
            message_id = payload.get("messageId")
            if message_id is not None:
                self.id = UUID(str(message_id))
            self.metadata = payload.get("messageMetadata")
            return
        if chunk_type in {"text-start", "reasoning-start"}:
            self.parts.append(
                {
                    "type": "text" if chunk_type == "text-start" else "reasoning",
                    "id": payload["id"],
                    "text_fragments": [],
                    "state": "streaming",
                }
            )
            return
        if chunk_type in {"text-delta", "reasoning-delta"}:
            part = self._part_by_id(str(payload["id"]))
            if part is not None:
                part["text_fragments"].append(payload["delta"])
            return
        if chunk_type in {"text-end", "reasoning-end"}:
            part = self._part_by_id(str(payload["id"]))
            if part is not None:
                part["state"] = "done"
            return
        if chunk_type == "start-step":
            self.parts.append({"type": "step-start"})
            return
        if chunk_type == "tool-input-available":
            self.parts.append(
                {
                    "type": f"tool-{payload['toolName']}",
                    "toolCallId": payload["toolCallId"],
                    "state": "input-available",
                    "input": payload["input"],
                    **({"title": payload["title"]} if "title" in payload else {}),
                }
            )
            return
        if chunk_type in {"tool-output-available", "tool-output-error"}:
            part = self._tool_part(str(payload["toolCallId"]))
            if part is not None:
                if chunk_type == "tool-output-available":
                    part.update(state="output-available", output=payload["output"])
                else:
                    part.update(state="output-error", errorText=payload["errorText"])
            return
        if chunk_type.startswith("data-"):
            self.parts.append(payload)

    def read(self) -> ChatLiveAssistantRead | None:
        if self.id is None:
            return None
        parts = self.parts
        for part in parts:
            fragments = part.pop("text_fragments", None)
            if fragments is not None:
                part["text"] = "".join(fragments)
        return ChatLiveAssistantRead.model_validate(
            {
                "id": self.id,
                "metadata": None if self.metadata is None else dict(self.metadata),
                "parts": parts,
            }
        )

    def _part_by_id(self, part_id: str) -> dict | None:
        return next(
            (part for part in reversed(self.parts) if part.get("id") == part_id), None
        )

    def _tool_part(self, tool_call_id: str) -> dict | None:
        return next(
            (
                part
                for part in reversed(self.parts)
                if part.get("toolCallId") == tool_call_id
            ),
            None,
        )


@dataclass(slots=True)
class _ThreadState:
    status: RunStatus = "idle"
    error: str | None = None
    regeneration_target: RegenerationTarget | None = None
    assistant: _LiveAssistant | None = None
    authority: _ActiveRun | ThreadMutationLease | None = None
    mutation_waiters: int = 0
    version: int = 0
    sequence: int = 0
    subscribers: set[_Mailbox] = field(default_factory=set)
    snapshot_task: asyncio.Task | None = None


class ThreadRunSubscription:
    def __init__(
        self,
        *,
        hub: ThreadRunHub,
        thread_id: UUID,
        mailbox: _Mailbox,
        initial: ChatThreadRunEventRead,
    ) -> None:
        self._hub = hub
        self._thread_id = thread_id
        self._mailbox = mailbox
        self.initial = initial

    async def events(self) -> AsyncIterator[ChatThreadRunEventRead]:
        try:
            yield self.initial
            while True:
                yield await self._mailbox.receive()
        except _SubscriptionClosed:
            return
        finally:
            await self._hub.unsubscribe(self._thread_id, self._mailbox)


class ThreadRunHub:
    """Own retained chat work and current replaceable state per thread."""

    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
    ) -> None:
        self._session_factory = session_factory
        self._states: dict[UUID, _ThreadState] = {}
        self._evicted: set[UUID] = set()
        self._mutex = asyncio.Lock()
        self._authority_changed = asyncio.Condition(self._mutex)
        self._accepting = True
        self._retained_tasks: set[asyncio.Task] = set()
        self._eligibility_tasks: set[asyncio.Task] = set()

    async def admit(
        self,
        *,
        thread_id: UUID,
        prepare: RunPreparer,
        execute: RunExecutor,
        eligibility_loader: EligibilityLoader,
        wait_for_response_ack: bool = False,
    ) -> RunAdmission:
        request_task = asyncio.current_task()
        if request_task is None:
            raise RuntimeError("Chat admission requires an asyncio task.")

        loop = asyncio.get_running_loop()
        active = _ActiveRun(
            thread_id=thread_id,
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
            active.task = asyncio.create_task(
                self._coordinate(
                    active=active,
                    prepare=prepare,
                    execute=execute,
                    eligibility_loader=eligibility_loader,
                ),
                name=f"chat-run:{thread_id}",
            )
            self._retain_task(active.task)

        # If the ASGI task terminates after commit but before its response
        # wrapper acknowledges, never strand the retained coordinator.
        request_task.add_done_callback(
            lambda _task: (
                active.response_acknowledged.set() if active.admitted else None
            )
        )
        try:
            admission = await asyncio.shield(active.admission)
        except asyncio.CancelledError:
            await self._cancel_from_request(active)
            raise
        if not wait_for_response_ack:
            admission.acknowledge_response()
        return admission

    async def _coordinate(
        self,
        *,
        active: _ActiveRun,
        prepare: RunPreparer,
        execute: RunExecutor,
        eligibility_loader: EligibilityLoader,
    ) -> None:
        status: TerminalStatus = "completed"
        error: str | None = None
        try:
            async with self._session_factory() as session:
                prepared = await prepare(session)
                await self._commit_admission(active, prepared, session)
            await active.response_acknowledged.wait()
            if active.cancellation_requested:
                raise asyncio.CancelledError
            await execute(
                prepared,
                lambda chunk: self.publish_chunk(active, chunk),
                lambda: self.reserve_assistant_commit(active),
                lambda: self.mark_assistant_committed(active),
            )
        except asyncio.CancelledError:
            status = "cancelled"
        except Exception as exc:
            if active.admitted:
                logger.exception("Retained chat run failed.")
                status = "failed"
                error = _public_error(exc)
            else:
                if not active.admission.done():
                    active.admission.set_exception(exc)
        finally:
            if not active.admitted:
                if not active.admission.done():
                    active.admission.cancel()
                await self._reject_preparation(active)
            else:
                await self._settle_uninterruptibly(
                    active=active,
                    status=status,
                    error=error,
                    eligibility_loader=eligibility_loader,
                )

    async def _commit_admission(
        self,
        active: _ActiveRun,
        prepared: PreparedChatRun,
        session: AsyncSession,
    ) -> None:
        if prepared.thread_id != active.thread_id:
            raise RuntimeError("Prepared chat run thread does not match admission.")
        await _validate_prepared_human_identity(session, prepared)
        async with self._mutex:
            state = self._active_state(active)
            if state is None or active.cancellation_requested or not self._accepting:
                raise asyncio.CancelledError
            active.admission_commit_reserved = True

        async def commit_publish_and_fulfill() -> None:
            await session.commit()
            async with self._mutex:
                state = self._active_state(active)
                if state is None:
                    raise asyncio.CancelledError
                active.prepared = prepared
                active.admitted = True
                active.phase = _ActiveRunPhase.GENERATING
                state.status = "running"
                state.error = None
                state.regeneration_target = None
                state.assistant = None
                state.version += 1
                self._publish_state_event_locked(
                    active.thread_id, state, "thread.messages.changed"
                )
                admission = RunAdmission(prepared=prepared, _active=active)
                if not active.admission.done():
                    active.admission.set_result(admission)

        boundary = asyncio.create_task(commit_publish_and_fulfill())
        await _await_uninterruptibly(boundary)

    async def _cancel_from_request(self, active: _ActiveRun) -> None:
        async with self._mutex:
            if self._active_state(active) is None:
                return
            if active.admitted or active.admission_commit_reserved:
                active.response_acknowledged.set()
                return
            active.cancellation_requested = True
            active.phase = _ActiveRunPhase.CANCELLING
            task = active.task
            if task is not None:
                task.cancel()

    async def _reject_preparation(self, active: _ActiveRun) -> None:
        async with self._authority_changed:
            state = self._active_state(active)
            if state is None:
                return
            active.phase = _ActiveRunPhase.QUIESCENT
            state.authority = None
            self._authority_changed.notify_all()

    async def mark_assistant_committed(self, active: _ActiveRun) -> None:
        """Linearize the durable assistant commit before Stop can settle it."""

        async with self._mutex:
            state = self._active_state(active)
            if (
                state is None
                or active.assistant_committed
                or not active.assistant_commit_reserved
            ):
                return
            active.assistant_committed = True
            state.version += 1
            projection = self._capture_projection_locked(active.thread_id, state)
        snapshot = self._materialize_projection(projection)
        # Let mutations queued while the potentially large projection was
        # materialized take the mutex first; version validation below then
        # rejects the older snapshot instead of assigning it a newer sequence.
        await asyncio.sleep(0)
        async with self._mutex:
            state = self._active_state(active)
            if state is None or state.version != projection.version:
                return
            self._publish_event_locked(
                state, "thread.messages.changed", snapshot=snapshot
            )

    async def reserve_assistant_commit(self, active: _ActiveRun) -> None:
        """Order Stop before any durable assistant persistence can begin."""

        async with self._mutex:
            state = self._active_state(active)
            if state is None or active.cancellation_requested:
                raise asyncio.CancelledError
            active.assistant_commit_reserved = True
            active.phase = _ActiveRunPhase.COMMITTING

    async def publish_chunk(
        self,
        active: _ActiveRun,
        chunk: StreamChunk,
    ) -> None:
        async with self._mutex:
            state = self._active_state(active)
            if state is None or active.assistant_committed:
                return
            if active.cancellation_requested:
                raise asyncio.CancelledError
            if state.assistant is None:
                state.assistant = _LiveAssistant()
            # Mutation is delta-sized. Full projection/deep-copy is performed
            # by the coalesced publisher outside this registry mutex.
            state.assistant.apply(chunk)
            state.version += 1
            if state.snapshot_task is None:
                state.snapshot_task = asyncio.create_task(
                    self._publish_coalesced_snapshot(active)
                )

    async def _publish_coalesced_snapshot(self, active: _ActiveRun) -> None:
        await asyncio.sleep(SNAPSHOT_COALESCE_SECONDS)
        async with self._mutex:
            state = self._active_state(active)
            if state is None:
                return
            projection = self._capture_projection_locked(active.thread_id, state)
            state.snapshot_task = None
        snapshot = self._materialize_projection(projection)
        await asyncio.sleep(0)
        async with self._mutex:
            state = self._active_state(active)
            if state is None or state.version != projection.version:
                return
            self._publish_event_locked(state, "thread.run.snapshot", snapshot=snapshot)

    async def _settle_uninterruptibly(
        self,
        *,
        active: _ActiveRun,
        status: TerminalStatus,
        error: str | None,
        eligibility_loader: EligibilityLoader,
    ) -> None:
        cleanup = asyncio.create_task(
            self._settle(
                active=active,
                status=status,
                error=error,
                eligibility_loader=eligibility_loader,
            )
        )
        await _await_uninterruptibly(cleanup)

    async def _settle(
        self,
        *,
        active: _ActiveRun,
        status: TerminalStatus,
        error: str | None,
        eligibility_loader: EligibilityLoader,
    ) -> None:
        thread_id = active.thread_id
        async with self._authority_changed:
            state = self._active_state(active)
            if state is None:
                return
            active.phase = _ActiveRunPhase.TERMINALIZING
            if active.assistant_committed:
                status = "completed"
                error = None
            snapshot_task = state.snapshot_task
            state.snapshot_task = None
            state.status = status
            state.error = error
            state.regeneration_target = None
            state.assistant = None
            state.authority = None
            active.phase = _ActiveRunPhase.QUIESCENT
            state.version += 1
            terminal_version = state.version
            if status == "completed":
                event_type: RunEventType = "thread.run.completed"
            elif status == "failed":
                event_type = "thread.run.failed"
            else:
                event_type = "thread.run.cancelled"
            # Publish the lossless terminal transition before releasing the
            # authority token. Regeneration eligibility is a later replaceable
            # snapshot and never delays ownership cleanup.
            self._publish_state_event_locked(thread_id, state, event_type)
            self._authority_changed.notify_all()
        if snapshot_task is not None:
            snapshot_task.cancel()
            await _await_task_bounded(snapshot_task)
        # Regeneration discovery is database/checkpointer I/O and must never retain
        # thread ownership. It is bounded so Stop and shutdown remain bounded.
        regeneration_target = await self._load_eligibility_bounded(eligibility_loader)
        async with self._mutex:
            state = self._states.get(thread_id)
            if (
                state is None
                or state.authority is not None
                or state.version != terminal_version
            ):
                return
            state.regeneration_target = regeneration_target
            state.version += 1
            self._publish_state_event_locked(thread_id, state, "thread.run.snapshot")

    async def stop(self, thread_id: UUID) -> None:
        async with self._mutex:
            state = self._states.get(thread_id)
            active = (
                state.authority
                if state is not None and isinstance(state.authority, _ActiveRun)
                else None
            )
            task = None if active is None else active.task
            if active is not None and task is not None:
                if active.assistant_commit_reserved:
                    return
                active.cancellation_requested = True
                active.phase = _ActiveRunPhase.CANCELLING
                if active.admission_commit_reserved and not active.admitted:
                    active.response_acknowledged.set()
                else:
                    task.cancel()
        if task is None or active is None:
            return
        if task is asyncio.current_task():
            return
        if not await _await_task_bounded(task):
            # A cancellation-resistant executor still owns this thread.  Its
            # own finally block will settle and release the lock when it really
            # terminates; returning from Stop must not create a second owner.
            self._retain_task(task)

    async def subscribe(
        self,
        thread_id: UUID,
        eligibility_loader: EligibilityLoader,
    ) -> ThreadRunSubscription:
        while True:
            mailbox = _Mailbox()
            async with self._mutex:
                if thread_id in self._evicted:
                    raise ThreadNotFoundError()
                state = self._states.setdefault(thread_id, _ThreadState())
                state.subscribers.add(mailbox)
                version = state.version
                active = (
                    state.authority if isinstance(state.authority, _ActiveRun) else None
                )
                busy = active is not None and active.admitted
                privately_owned = state.authority is not None
                status = state.status
                error = state.error
                existing_regeneration_target = state.regeneration_target
                assistant = (
                    None if state.assistant is None else state.assistant.capture()
                )
            regeneration_target = (
                existing_regeneration_target
                if privately_owned
                else await self._load_eligibility_bounded(eligibility_loader)
            )
            # Projection can grow with the assistant response.  It is safe to
            # materialize outside the registry mutex because _LiveAssistant
            # mutations are synchronous on this event loop; version
            # revalidation below rejects a stale projection.
            assistant_read = None if assistant is None else assistant.read()
            async with self._mutex:
                state = self._states.get(thread_id)
                if state is None or thread_id in self._evicted:
                    mailbox.close()
                    raise ThreadNotFoundError()
                if (
                    state.version != version
                    or self._public_running(state) != busy
                    or mailbox.closed
                ):
                    state.subscribers.discard(mailbox)
                    mailbox.close()
                    continue
                if not privately_owned:
                    state.regeneration_target = regeneration_target
                barrier = state.sequence
                initial = ChatThreadRunSnapshotEventRead(
                    sequence=barrier,
                    snapshot=self._snapshot_from_values(
                        thread_id=thread_id,
                        busy=busy,
                        status=status,
                        assistant=assistant_read,
                        error=error,
                        regeneration_target=(None if busy else regeneration_target),
                    ),
                )
                if not mailbox.discard_through(barrier):
                    state.subscribers.discard(mailbox)
                    continue
                return ThreadRunSubscription(
                    hub=self,
                    thread_id=thread_id,
                    mailbox=mailbox,
                    initial=initial,
                )

    async def unsubscribe(self, thread_id: UUID, mailbox: _Mailbox) -> None:
        async with self._mutex:
            state = self._states.get(thread_id)
            if state is not None:
                state.subscribers.discard(mailbox)
            mailbox.close()

    async def evict(self, thread_id: UUID) -> None:
        async with self._authority_changed:
            self._evicted.add(thread_id)
            state = self._states.pop(thread_id, None)
            if state is not None:
                state.authority = None
                if state.snapshot_task is not None:
                    state.snapshot_task.cancel()
                for mailbox in state.subscribers:
                    mailbox.close()
            self._authority_changed.notify_all()

    async def acquire_mutation_lease(self, thread_id: UUID) -> ThreadMutationLease:
        """Wait for and reserve the hub's single per-thread authority slot."""

        async with self._authority_changed:
            if thread_id in self._evicted:
                raise ThreadNotFoundError()
            state = self._states.setdefault(thread_id, _ThreadState())
            state.mutation_waiters += 1
            try:
                await self._authority_changed.wait_for(lambda: state.authority is None)
                if thread_id in self._evicted:
                    raise ThreadNotFoundError()
                lease = ThreadMutationLease(hub=self, thread_id=thread_id)
                state.authority = lease
                return lease
            finally:
                state.mutation_waiters -= 1
                self._authority_changed.notify_all()

    async def _release_mutation_lease(self, lease: ThreadMutationLease) -> None:
        async with self._authority_changed:
            state = self._states.get(lease.thread_id)
            if state is not None and state.authority is lease:
                state.authority = None
                self._authority_changed.notify_all()

    async def shutdown(self) -> None:
        async with self._mutex:
            self._accepting = False
            owned = [
                state.authority
                for state in self._states.values()
                if isinstance(state.authority, _ActiveRun)
                and state.authority.task is not None
            ]
            for active in owned:
                task = active.task
                if task is None or active.assistant_commit_reserved:
                    continue
                active.cancellation_requested = True
                active.phase = _ActiveRunPhase.CANCELLING
                active.response_acknowledged.set()
                if not active.admission_commit_reserved or active.admitted:
                    task.cancel()
            eligibility_tasks = set(self._eligibility_tasks)
            for task in eligibility_tasks:
                task.cancel()
        tasks = (
            {active.task for active in owned if active.task is not None}
            | set(self._retained_tasks)
            | eligibility_tasks
        )
        # Shutdown is the final owner teardown, unlike the bounded Stop HTTP
        # response.  Do not close application services while an exact retained
        # task can still commit through them.
        await asyncio.gather(*(_await_uninterruptibly(task) for task in tasks))
        async with self._mutex:
            for state in self._states.values():
                if state.snapshot_task is not None:
                    state.snapshot_task.cancel()
                for mailbox in state.subscribers:
                    mailbox.close()
                state.subscribers.clear()

    def _retain_task(self, task: asyncio.Task) -> None:
        self._retained_tasks.add(task)
        task.add_done_callback(self._retained_tasks.discard)

    async def _load_eligibility_bounded(
        self, loader: EligibilityLoader
    ) -> RegenerationTarget | None:
        async with self._mutex:
            if not self._accepting:
                return None
            task = asyncio.ensure_future(loader())
            self._eligibility_tasks.add(task)
            task.add_done_callback(self._eligibility_tasks.discard)
        done, _pending = await asyncio.wait({task}, timeout=ELIGIBILITY_TIMEOUT_SECONDS)
        if task not in done:
            task.cancel()
            task.add_done_callback(_consume_background_result)
            return None
        try:
            return task.result()
        except (Exception, asyncio.CancelledError):
            return None

    def _active_state(self, active: _ActiveRun) -> _ThreadState | None:
        state = self._states.get(active.thread_id)
        return state if state is not None and state.authority is active else None

    @staticmethod
    def _public_running(state: _ThreadState) -> bool:
        return isinstance(state.authority, _ActiveRun) and state.authority.admitted

    def _publish_state_event_locked(
        self,
        thread_id: UUID,
        state: _ThreadState,
        event_type: RunEventType,
    ) -> None:
        if state.assistant is not None:
            raise RuntimeError(
                "Live assistant projection must occur outside hub mutex."
            )
        self._publish_event_locked(
            state,
            event_type,
            snapshot=self._snapshot_from_values(
                thread_id=thread_id,
                busy=self._public_running(state),
                status=state.status,
                assistant=None,
                error=state.error,
                regeneration_target=state.regeneration_target,
            ),
        )

    def _publish_event_locked(
        self,
        state: _ThreadState,
        event_type: RunEventType,
        *,
        snapshot: ChatThreadRunSnapshotRead,
    ) -> None:
        state.sequence += 1
        event_classes = {
            "thread.run.snapshot": ChatThreadRunSnapshotEventRead,
            "thread.messages.changed": ChatThreadMessagesChangedEventRead,
            "thread.run.completed": ChatThreadRunCompletedEventRead,
            "thread.run.failed": ChatThreadRunFailedEventRead,
            "thread.run.cancelled": ChatThreadRunCancelledEventRead,
        }
        event = event_classes[event_type](sequence=state.sequence, snapshot=snapshot)
        semantic = event_type != "thread.run.snapshot"
        for mailbox in tuple(state.subscribers):
            if not mailbox.offer(
                cast(ChatThreadRunEventRead, event), semantic=semantic
            ):
                state.subscribers.discard(mailbox)

    @staticmethod
    def _capture_projection_locked(
        thread_id: UUID, state: _ThreadState
    ) -> _SnapshotProjection:
        return _SnapshotProjection(
            thread_id=thread_id,
            busy=ThreadRunHub._public_running(state),
            status=state.status,
            assistant=(None if state.assistant is None else state.assistant.capture()),
            error=state.error,
            regeneration_target=state.regeneration_target,
            version=state.version,
        )

    @staticmethod
    def _materialize_projection(
        projection: _SnapshotProjection,
    ) -> ChatThreadRunSnapshotRead:
        return ThreadRunHub._snapshot_from_values(
            thread_id=projection.thread_id,
            busy=projection.busy,
            status=projection.status,
            assistant=(
                None if projection.assistant is None else projection.assistant.read()
            ),
            error=projection.error,
            regeneration_target=projection.regeneration_target,
        )

    @staticmethod
    def _snapshot_from_values(
        *,
        thread_id: UUID,
        busy: bool,
        status: RunStatus,
        assistant: ChatLiveAssistantRead | None,
        error: str | None,
        regeneration_target: RegenerationTarget | None,
    ) -> ChatThreadRunSnapshotRead:
        return ChatThreadRunSnapshotRead(
            threadId=thread_id,
            status="running" if busy else status,
            assistant=assistant,
            error=error,
            regenerateResponseTarget=(
                None
                if busy or regeneration_target is None
                else ChatRegenerateResponseTargetRead(
                    humanMessageId=regeneration_target.human_message_id,
                    expectedAssistantMessageId=(
                        regeneration_target.expected_assistant_message_id
                    ),
                )
            ),
        )


def _consume_background_result(task: asyncio.Future) -> None:
    with suppress(BaseException):
        task.result()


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


def _consume_future_exception(future: asyncio.Future) -> None:
    if future.cancelled():
        return
    with suppress(BaseException):
        future.exception()


async def _await_uninterruptibly(task: asyncio.Task) -> None:
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            continue
    with suppress(asyncio.CancelledError):
        task.result()


async def _await_task_bounded(task: asyncio.Task) -> bool:
    if task is asyncio.current_task():
        return task.done()
    try:
        await asyncio.wait_for(
            asyncio.shield(task), timeout=HUB_CLEANUP_TIMEOUT_SECONDS
        )
    except asyncio.TimeoutError:
        return False
    except asyncio.CancelledError:
        return True
    except Exception:
        return True
    return True


def get_thread_run_hub(request: Request) -> ThreadRunHub:
    hub = getattr(request.app.state, "thread_run_hub", None)
    if not isinstance(hub, ThreadRunHub):
        raise RuntimeError("FastAPI app state is missing thread_run_hub.")
    return hub


def _public_error(exc: BaseException) -> str:
    del exc
    return "The assistant response failed. Regenerate the response when ready."


__all__ = [
    "MAX_PENDING_SEMANTIC_EVENTS",
    "RunAdmission",
    "ThreadMutationLease",
    "ThreadRunHub",
    "ThreadRunSubscription",
    "get_thread_run_hub",
]
