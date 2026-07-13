from __future__ import annotations

import asyncio
from uuid import uuid4

from app.chat.runs import events as events_module
from app.chat.runs.events import ThreadEventBroadcaster
from app.chat.schemas import (
    ChatRegenerationUnavailableRead,
    ChatThreadRunSnapshotRead,
)


def _snapshot(thread_id, revision: int) -> ChatThreadRunSnapshotRead:
    return ChatThreadRunSnapshotRead(
        threadId=thread_id,
        status="failed",
        error=f"revision-{revision}",
        regeneration=ChatRegenerationUnavailableRead(),
    )


async def test_snapshot_publisher_coalesces_to_latest_pending_revision(
    monkeypatch,
) -> None:
    monkeypatch.setattr(events_module, "SNAPSHOT_COALESCE_SECONDS", 0)
    mutex = asyncio.Lock()
    broadcaster = ThreadEventBroadcaster(mutex)
    thread_id = uuid4()
    first_started = asyncio.Event()
    release_first = asyncio.Event()
    latest_published = asyncio.Event()
    published: list[int] = []

    async def publish(revision: int, _watermark: int) -> None:
        published.append(revision)
        if revision == 1:
            first_started.set()
            await release_first.wait()
        if revision == 3:
            latest_published.set()

    async with mutex:
        broadcaster.begin_subscription_locked(thread_id)
        broadcaster.request_snapshot_locked(
            thread_id=thread_id,
            revision=1,
            publisher=publish,
        )

    await asyncio.wait_for(first_started.wait(), timeout=1)
    async with mutex:
        broadcaster.request_snapshot_locked(
            thread_id=thread_id,
            revision=2,
            publisher=publish,
        )
        broadcaster.request_snapshot_locked(
            thread_id=thread_id,
            revision=3,
            publisher=publish,
        )
    release_first.set()

    await asyncio.wait_for(latest_published.wait(), timeout=1)
    assert published == [1, 3]
    await broadcaster.shutdown()


async def test_terminal_fence_cancels_inflight_live_publisher(monkeypatch) -> None:
    monkeypatch.setattr(events_module, "SNAPSHOT_COALESCE_SECONDS", 0)
    mutex = asyncio.Lock()
    broadcaster = ThreadEventBroadcaster(mutex)
    thread_id = uuid4()
    started = asyncio.Event()
    cancelled = asyncio.Event()
    completed = False

    async def publish(_revision: int, _watermark: int) -> None:
        nonlocal completed
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()
        completed = True

    async with mutex:
        broadcaster.begin_subscription_locked(thread_id)
        broadcaster.request_snapshot_locked(
            thread_id=thread_id,
            revision=1,
            publisher=publish,
        )

    await asyncio.wait_for(started.wait(), timeout=1)
    async with mutex:
        broadcaster.retire_snapshot_publisher_locked(thread_id)

    await asyncio.wait_for(cancelled.wait(), timeout=1)
    assert completed is False
    await broadcaster.shutdown()


async def test_initial_capture_suppresses_delayed_older_live_publication(
    monkeypatch,
) -> None:
    monkeypatch.setattr(events_module, "SNAPSHOT_COALESCE_SECONDS", 0)
    mutex = asyncio.Lock()
    broadcaster = ThreadEventBroadcaster(mutex)
    thread_id = uuid4()
    old_captured = asyncio.Event()
    release_old = asyncio.Event()
    published = {revision: asyncio.Event() for revision in (1, 2, 3)}

    async def publish(revision: int, watermark: int) -> None:
        captured = _snapshot(thread_id, revision)
        if revision == 1:
            old_captured.set()
            await release_old.wait()
        async with mutex:
            broadcaster.publish_locked(
                thread_id=thread_id,
                event_type="thread.run.snapshot",
                snapshot=captured,
                watermark=watermark,
            )
        published[revision].set()

    async with mutex:
        broadcaster.begin_subscription_locked(thread_id)
        broadcaster.request_snapshot_locked(
            thread_id=thread_id,
            revision=1,
            publisher=publish,
        )

    await asyncio.wait_for(old_captured.wait(), timeout=1)
    async with mutex:
        broadcaster.request_snapshot_locked(
            thread_id=thread_id,
            revision=2,
            publisher=publish,
        )
        mailbox = broadcaster.begin_subscription_locked(thread_id)
        subscription = broadcaster.complete_subscription_locked(
            thread_id=thread_id,
            mailbox=mailbox,
            snapshot=_snapshot(thread_id, 2),
        )
    assert subscription is not None

    events = subscription.events()
    initial = await anext(events)
    assert initial.snapshot.error == "revision-2"
    release_old.set()
    await asyncio.wait_for(published[2].wait(), timeout=1)

    next_event = asyncio.create_task(anext(events))
    await asyncio.sleep(0)
    assert not next_event.done()

    async with mutex:
        broadcaster.request_snapshot_locked(
            thread_id=thread_id,
            revision=3,
            publisher=publish,
        )
    await asyncio.wait_for(published[3].wait(), timeout=1)
    newer = await asyncio.wait_for(next_event, timeout=1)
    assert newer.snapshot.error == "revision-3"

    await events.aclose()
    await broadcaster.shutdown()
