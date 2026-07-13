from __future__ import annotations

import asyncio
from uuid import uuid4

from app.chat.runs.events import MAX_PENDING_EVENTS, ThreadEventBroadcaster
from app.chat.schemas import (
    ChatRegenerationUnavailableRead,
    ChatThreadRunIdleEventRead,
    ChatThreadRunStatusEventRead,
)


def _status(thread_id) -> ChatThreadRunStatusEventRead:
    return ChatThreadRunStatusEventRead(
        threadId=thread_id,
        activity="idle",
        regeneration=ChatRegenerationUnavailableRead(),
    )


def _idle(thread_id, sequence: int) -> ChatThreadRunIdleEventRead:
    return ChatThreadRunIdleEventRead(
        threadId=thread_id,
        error=str(sequence),
        regeneration=ChatRegenerationUnavailableRead(),
    )


async def test_bounded_overflow_retires_only_the_slow_subscriber() -> None:
    mutex = asyncio.Lock()
    broadcaster = ThreadEventBroadcaster(mutex)
    thread_id = uuid4()

    async with mutex:
        slow = broadcaster.begin_subscription_locked(thread_id)
        fast = broadcaster.begin_subscription_locked(thread_id)
        slow_subscription = broadcaster.complete_subscription_locked(
            thread_id=thread_id,
            mailbox=slow,
            status=_status(thread_id),
        )
        fast_subscription = broadcaster.complete_subscription_locked(
            thread_id=thread_id,
            mailbox=fast,
            status=_status(thread_id),
        )
    assert slow_subscription is not None
    assert fast_subscription is not None

    received: list[int] = []
    for sequence in range(MAX_PENDING_EVENTS + 1):
        async with mutex:
            broadcaster.publish_locked(
                thread_id=thread_id,
                event=_idle(thread_id, sequence),
            )
        fast_event = await fast.receive()
        received.append(int(fast_event.error or "-1"))

    assert slow.closed is True
    assert fast.closed is False
    assert received == list(range(MAX_PENDING_EVENTS + 1))

    await slow_subscription.close()
    await fast_subscription.close()
    await broadcaster.shutdown()


async def test_subscription_delivery_is_fifo_for_accepted_events() -> None:
    mutex = asyncio.Lock()
    broadcaster = ThreadEventBroadcaster(mutex)
    thread_id = uuid4()
    async with mutex:
        mailbox = broadcaster.begin_subscription_locked(thread_id)
        subscription = broadcaster.complete_subscription_locked(
            thread_id=thread_id,
            mailbox=mailbox,
            status=_status(thread_id),
        )
        for sequence in range(5):
            broadcaster.publish_locked(
                thread_id=thread_id,
                event=_idle(thread_id, sequence),
            )
    assert subscription is not None

    events = subscription.events()
    initial = await anext(events)
    assert initial.type == "thread.run.status"
    delivered = [await anext(events) for _ in range(5)]
    assert [event.error for event in delivered] == [str(index) for index in range(5)]

    await events.aclose()
    await broadcaster.shutdown()
