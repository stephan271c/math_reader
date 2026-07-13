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
type SnapshotPublisher = Callable[[], Awaitable[None]]


class _SubscriptionClosed(Exception):
    pass


@dataclass(slots=True, eq=False)
class _Mailbox:
    records: deque[tuple[bool, ChatThreadRunEventRead]] = field(default_factory=deque)
    semantic_count: int = 0
    closed: bool = False
    wake: asyncio.Event = field(default_factory=asyncio.Event)

    def offer(self, event: ChatThreadRunEventRead, *, semantic: bool) -> bool:
        if self.closed:
            return False
        if semantic:
            if self.semantic_count >= MAX_PENDING_SEMANTIC_EVENTS:
                self.close()
                return False
            self.semantic_count += 1
            self.records.append((True, event))
        elif self.records and not self.records[-1][0]:
            self.records[-1] = (False, event)
        else:
            self.records.append((False, event))
        self.wake.set()
        return True

    def rebase_at_snapshot(self) -> bool:
        """Discard events already represented by the complete initial snapshot."""

        if self.closed:
            return False
        self.records.clear()
        self.semantic_count = 0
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

    def close(self) -> None:
        self.closed = True
        self.wake.set()


@dataclass(slots=True)
class _ThreadChannel:
    subscribers: set[_Mailbox] = field(default_factory=set)
    snapshot_task: asyncio.Task[None] | None = None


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
        mailbox = _Mailbox()
        self._channels.setdefault(thread_id, _ThreadChannel()).subscribers.add(mailbox)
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
        if not mailbox.rebase_at_snapshot():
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
        semantic = event_type != "thread.run.snapshot"
        for mailbox in tuple(channel.subscribers):
            if not mailbox.offer(event, semantic=semantic):
                channel.subscribers.discard(mailbox)

    def request_snapshot_locked(
        self,
        *,
        thread_id: UUID,
        publisher: SnapshotPublisher,
    ) -> None:
        channel = self._channels.setdefault(thread_id, _ThreadChannel())
        if channel.snapshot_task is not None:
            return
        task = asyncio.create_task(
            self._publish_coalesced(thread_id, publisher),
            name=f"chat-events-snapshot:{thread_id}",
        )
        channel.snapshot_task = task

    async def _publish_coalesced(
        self,
        thread_id: UUID,
        publisher: SnapshotPublisher,
    ) -> None:
        await asyncio.sleep(SNAPSHOT_COALESCE_SECONDS)
        task = asyncio.current_task()
        async with self._mutex:
            channel = self._channels.get(thread_id)
            if channel is None or channel.snapshot_task is not task:
                return
            # Clear before projection work so a concurrent chunk schedules the
            # next replacement rather than being hidden behind a stale snapshot.
            channel.snapshot_task = None
        await publisher()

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
