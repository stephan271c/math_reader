"""Per-thread snapshot broadcasting mechanics for retained chat runs."""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from typing import Literal, cast
from uuid import UUID

from app.chat.schemas import (
    ChatThreadMessagesChangedEventRead,
    ChatThreadRunCancelledEventRead,
    ChatThreadRunEventRead,
    ChatThreadRunFailedEventRead,
    ChatThreadRunSnapshotEventRead,
    ChatThreadRunSnapshotRead,
)

MAX_PENDING_SEMANTIC_EVENTS = 16
SNAPSHOT_COALESCE_SECONDS = 0.01

type ThreadEventType = Literal[
    "thread.run.snapshot",
    "thread.messages.changed",
    "thread.run.failed",
    "thread.run.cancelled",
]
type SnapshotPublisher = Callable[[int, int], Awaitable[None]]


class _SubscriptionClosed(Exception):
    pass


@dataclass(slots=True, eq=False)
class _Mailbox:
    """Connection queue fenced at its atomically captured initial watermark."""

    initial_watermark: int
    records: deque[tuple[bool, int, ChatThreadRunEventRead]] = field(
        default_factory=deque
    )
    semantic_count: int = 0
    closed: bool = False
    wake: asyncio.Event = field(default_factory=asyncio.Event)

    def offer(
        self,
        event: ChatThreadRunEventRead,
        *,
        semantic: bool,
        watermark: int,
    ) -> bool:
        if self.closed:
            return False
        if watermark <= self.initial_watermark:
            return True
        if semantic:
            if self.semantic_count >= MAX_PENDING_SEMANTIC_EVENTS:
                self.close()
                return False
            self.semantic_count += 1
            self.records.append((True, watermark, event))
        elif self.records and not self.records[-1][0]:
            self.records[-1] = (False, watermark, event)
        else:
            self.records.append((False, watermark, event))
        self.wake.set()
        return True

    def activate_at_snapshot(self) -> bool:
        """Retain events queued strictly after the captured initial snapshot."""

        return not self.closed

    async def receive(self) -> ChatThreadRunEventRead:
        while True:
            if self.records:
                semantic, _watermark, event = self.records.popleft()
                if semantic:
                    self.semantic_count -= 1
                return event
            if self.closed:
                raise _SubscriptionClosed
            self.wake.clear()
            await self.wake.wait()

    def close(self) -> None:
        self.closed = True
        self.wake.set()


@dataclass(slots=True)
class _ThreadChannel:
    subscribers: set[_Mailbox] = field(default_factory=set)
    event_watermark: int = 0
    snapshot_task: asyncio.Task[None] | None = None
    requested_snapshot_revision: int | None = None
    requested_snapshot_watermark: int | None = None
    snapshot_publisher: SnapshotPublisher | None = None


class ThreadRunSubscription:
    def __init__(
        self,
        *,
        broadcaster: ThreadEventBroadcaster,
        thread_id: UUID,
        mailbox: _Mailbox,
        initial: ChatThreadRunSnapshotEventRead,
    ) -> None:
        self._broadcaster = broadcaster
        self._thread_id = thread_id
        self._mailbox = mailbox
        self._close_task: asyncio.Task[None] | None = None
        self.initial = initial

    @property
    def closed(self) -> bool:
        return self._mailbox.closed

    async def __aenter__(self) -> ThreadRunSubscription:
        return self

    async def __aexit__(self, *_exc_info: object) -> None:
        await self.close()

    async def close(self) -> None:
        """Idempotently release this mailbox, even if iteration never began."""

        if self._close_task is None:
            self._close_task = asyncio.create_task(
                self._broadcaster.unsubscribe(self._thread_id, self._mailbox),
                name=f"chat-events-unsubscribe:{self._thread_id}",
            )
        await asyncio.shield(self._close_task)

    async def events(self) -> AsyncIterator[ChatThreadRunEventRead]:
        try:
            if self._close_task is not None:
                return
            yield self.initial
            while True:
                yield await self._mailbox.receive()
        except _SubscriptionClosed:
            return
        finally:
            await self.close()


class ThreadEventBroadcaster:
    """Own subscriber mailboxes, snapshot coalescing, and SSE ordering barriers."""

    def __init__(self, mutex: asyncio.Lock) -> None:
        self._mutex = mutex
        self._channels: dict[UUID, _ThreadChannel] = {}

    def begin_subscription_locked(self, thread_id: UUID) -> _Mailbox:
        channel = self._channels.setdefault(thread_id, _ThreadChannel())
        mailbox = _Mailbox(initial_watermark=channel.event_watermark)
        channel.subscribers.add(mailbox)
        return mailbox

    def abort_subscription_locked(self, thread_id: UUID, mailbox: _Mailbox) -> None:
        channel = self._channels.get(thread_id)
        if channel is not None:
            channel.subscribers.discard(mailbox)
        mailbox.close()

    def complete_subscription_locked(
        self,
        *,
        thread_id: UUID,
        mailbox: _Mailbox,
        snapshot: ChatThreadRunSnapshotRead,
    ) -> ThreadRunSubscription | None:
        if not mailbox.activate_at_snapshot():
            self.abort_subscription_locked(thread_id, mailbox)
            return None
        return ThreadRunSubscription(
            broadcaster=self,
            thread_id=thread_id,
            mailbox=mailbox,
            initial=ChatThreadRunSnapshotEventRead(snapshot=snapshot),
        )

    def publish_locked(
        self,
        *,
        thread_id: UUID,
        event_type: ThreadEventType,
        snapshot: ChatThreadRunSnapshotRead,
        watermark: int | None = None,
    ) -> None:
        event_classes = {
            "thread.run.snapshot": ChatThreadRunSnapshotEventRead,
            "thread.messages.changed": ChatThreadMessagesChangedEventRead,
            "thread.run.failed": ChatThreadRunFailedEventRead,
            "thread.run.cancelled": ChatThreadRunCancelledEventRead,
        }
        event = cast(
            ChatThreadRunEventRead,
            event_classes[event_type](snapshot=snapshot),
        )
        channel = self._channels.get(thread_id)
        if channel is None:
            return
        if watermark is None:
            channel.event_watermark += 1
            watermark = channel.event_watermark
        elif watermark > channel.event_watermark:
            raise RuntimeError("Snapshot publication watermark was not reserved.")
        semantic = event_type != "thread.run.snapshot"
        for mailbox in tuple(channel.subscribers):
            if not mailbox.offer(
                event,
                semantic=semantic,
                watermark=watermark,
            ):
                channel.subscribers.discard(mailbox)

    def request_snapshot_locked(
        self,
        *,
        thread_id: UUID,
        revision: int,
        publisher: SnapshotPublisher,
    ) -> None:
        channel = self._channels.setdefault(thread_id, _ThreadChannel())
        if not channel.subscribers:
            return
        requested = channel.requested_snapshot_revision
        if requested is None or revision > requested:
            # Reserve ordering when the live projection changes, not when its
            # possibly slow materialization eventually reaches publication.
            channel.event_watermark += 1
            channel.requested_snapshot_revision = revision
            channel.requested_snapshot_watermark = channel.event_watermark
            channel.snapshot_publisher = publisher
        if channel.snapshot_task is not None:
            return
        task = asyncio.create_task(
            self._publish_coalesced(thread_id),
            name=f"chat-events-snapshot:{thread_id}",
        )
        channel.snapshot_task = task

    async def _publish_coalesced(
        self,
        thread_id: UUID,
    ) -> None:
        task = asyncio.current_task()
        try:
            await asyncio.sleep(SNAPSHOT_COALESCE_SECONDS)
            while True:
                async with self._mutex:
                    channel = self._channels.get(thread_id)
                    if channel is None or channel.snapshot_task is not task:
                        return
                    revision = channel.requested_snapshot_revision
                    watermark = channel.requested_snapshot_watermark
                    publisher = channel.snapshot_publisher
                    channel.requested_snapshot_revision = None
                    channel.requested_snapshot_watermark = None
                    channel.snapshot_publisher = None
                if revision is None or watermark is None or publisher is None:
                    return
                await publisher(revision, watermark)
                async with self._mutex:
                    channel = self._channels.get(thread_id)
                    if channel is None or channel.snapshot_task is not task:
                        return
                    if channel.requested_snapshot_revision is None:
                        channel.snapshot_task = None
                        return
        finally:
            async with self._mutex:
                channel = self._channels.get(thread_id)
                if channel is not None and channel.snapshot_task is task:
                    channel.snapshot_task = None

    def retire_snapshot_publisher_locked(self, thread_id: UUID) -> None:
        """Fence one run's pending live replacements before terminal publication."""

        channel = self._channels.get(thread_id)
        if channel is None:
            return
        task = channel.snapshot_task
        channel.snapshot_task = None
        channel.requested_snapshot_revision = None
        channel.requested_snapshot_watermark = None
        channel.snapshot_publisher = None
        if task is not None:
            task.cancel()

    async def unsubscribe(self, thread_id: UUID, mailbox: _Mailbox) -> None:
        async with self._mutex:
            channel = self._channels.get(thread_id)
            if channel is not None:
                channel.subscribers.discard(mailbox)
            mailbox.close()

    def evict_locked(self, thread_id: UUID) -> None:
        channel = self._channels.pop(thread_id, None)
        if channel is None:
            return
        if channel.snapshot_task is not None:
            channel.snapshot_task.cancel()
        for mailbox in channel.subscribers:
            mailbox.close()

    async def shutdown(self) -> None:
        async with self._mutex:
            tasks: list[asyncio.Task[None]] = []
            for channel in self._channels.values():
                if channel.snapshot_task is not None:
                    channel.snapshot_task.cancel()
                    tasks.append(channel.snapshot_task)
                    channel.snapshot_task = None
                channel.requested_snapshot_revision = None
                channel.requested_snapshot_watermark = None
                channel.snapshot_publisher = None
                for mailbox in channel.subscribers:
                    mailbox.close()
                channel.subscribers.clear()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)


__all__ = [
    "MAX_PENDING_SEMANTIC_EVENTS",
    "ThreadEventBroadcaster",
    "ThreadEventType",
    "ThreadRunSubscription",
]
