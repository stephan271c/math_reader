"""Bounded, best-effort presentation events for retained local chat runs.

Each subscriber owns one lossy mailbox. Overflow or disconnect retires only
that mailbox; it cannot cancel, slow, or otherwise mutate backend execution.
Events are not durable history and reconnect never reconstructs missed output.
"""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from uuid import UUID

from app.chat.schemas import ChatThreadRunEventRead, ChatThreadRunStatusEventRead

MAX_PENDING_EVENTS = 256


class _SubscriptionClosed(Exception):
    pass


@dataclass(slots=True, eq=False)
class _Mailbox:
    """One bounded FIFO queue whose overflow affects only its subscriber."""

    records: deque[ChatThreadRunEventRead] = field(default_factory=deque)
    closed: bool = False
    wake: asyncio.Event = field(default_factory=asyncio.Event)

    def offer(self, event: ChatThreadRunEventRead) -> bool:
        if self.closed:
            return False
        if len(self.records) >= MAX_PENDING_EVENTS:
            self.close()
            return False
        self.records.append(event)
        self.wake.set()
        return True

    async def receive(self) -> ChatThreadRunEventRead:
        while True:
            if self.records:
                return self.records.popleft()
            if self.closed:
                raise _SubscriptionClosed
            self.wake.clear()
            await self.wake.wait()

    def close(self) -> None:
        self.closed = True
        self.records.clear()
        self.wake.set()


@dataclass(slots=True)
class _ThreadChannel:
    subscribers: set[_Mailbox] = field(default_factory=set)


class ThreadRunSubscription:
    def __init__(
        self,
        *,
        broadcaster: ThreadEventBroadcaster,
        thread_id: UUID,
        mailbox: _Mailbox,
        initial: ChatThreadRunStatusEventRead,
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
    """Own bounded subscriber mailboxes and non-blocking FIFO publication."""

    def __init__(self, mutex: asyncio.Lock) -> None:
        self._mutex = mutex
        self._channels: dict[UUID, _ThreadChannel] = {}

    def begin_subscription_locked(self, thread_id: UUID) -> _Mailbox:
        channel = self._channels.setdefault(thread_id, _ThreadChannel())
        mailbox = _Mailbox()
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
        status: ChatThreadRunStatusEventRead,
    ) -> ThreadRunSubscription | None:
        if mailbox.closed:
            self.abort_subscription_locked(thread_id, mailbox)
            return None
        return ThreadRunSubscription(
            broadcaster=self,
            thread_id=thread_id,
            mailbox=mailbox,
            initial=status,
        )

    def publish_locked(
        self,
        *,
        thread_id: UUID,
        event: ChatThreadRunEventRead,
    ) -> None:
        if event.thread_id != thread_id:
            raise RuntimeError("Thread event identity does not match its channel.")
        channel = self._channels.get(thread_id)
        if channel is None:
            return
        for mailbox in tuple(channel.subscribers):
            if not mailbox.offer(event):
                channel.subscribers.discard(mailbox)

    async def unsubscribe(self, thread_id: UUID, mailbox: _Mailbox) -> None:
        async with self._mutex:
            channel = self._channels.get(thread_id)
            if channel is not None:
                channel.subscribers.discard(mailbox)
            mailbox.close()

    def remove_thread_locked(self, thread_id: UUID) -> None:
        """Close and forget quiescent subscribers for a deleted thread."""

        channel = self._channels.pop(thread_id, None)
        if channel is None:
            return
        for mailbox in channel.subscribers:
            mailbox.close()

    async def shutdown(self) -> None:
        async with self._mutex:
            for channel in self._channels.values():
                for mailbox in channel.subscribers:
                    mailbox.close()
                channel.subscribers.clear()


__all__ = [
    "MAX_PENDING_EVENTS",
    "ThreadEventBroadcaster",
    "ThreadRunSubscription",
]
