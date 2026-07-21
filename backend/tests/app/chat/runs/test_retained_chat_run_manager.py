from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator
from typing import cast
from uuid import UUID, uuid4

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from app.chat.exceptions import ChatRunActiveError, ChatRunCapacityError
from app.chat.runs.retained import (
    RetainedChatRunLimits,
    RetainedChatRunManager,
    RetainedChatRunOutcome,
    RetainedChatRunReader,
)
from app.chat.runs.service import CanonicalRunBase, PreparedChatRun
from app.chat.streaming.protocol import (
    ErrorChunk,
    StartChunk,
    StreamChunk,
    TextDeltaChunk,
    encode_ui_done,
    encode_ui_sse_chunk,
)
from tests.app.chat_agent_helpers import _prepared_pdf_chat_context


class _PreparationAuthority:
    def __init__(self) -> None:
        self.calls = 0

    async def prepare_stream(self, *, thread_id, prepare):
        self.calls += 1
        prepared = await prepare(cast(AsyncSession, object()))
        if prepared.thread_id != thread_id:
            raise RuntimeError("test preparation changed thread")
        return prepared


def _prepared(thread_id: UUID, *, project_id: UUID | None = None) -> PreparedChatRun:
    return PreparedChatRun(
        thread_id=thread_id,
        human_message_id=uuid4(),
        turn_id=uuid4(),
        agent_input={"messages": []},
        context=_prepared_pdf_chat_context(project_id=project_id or uuid4()),
        canonical_base=CanonicalRunBase.initial(),
    )


async def _start(
    manager: RetainedChatRunManager,
    prepared: PreparedChatRun,
    stream_factory,
):
    async def prepare(_session: AsyncSession) -> PreparedChatRun:
        return prepared

    return await manager.start(
        thread_id=prepared.thread_id,
        request_id=f"req-{prepared.thread_id}",
        prepare=prepare,
        stream_factory=stream_factory,
    )


async def _bytes(reader: RetainedChatRunReader) -> bytes:
    chunks = [chunk async for chunk in reader]
    return b"".join(chunks)


async def test_reader_detach_does_not_cancel_and_replay_follows_new_bytes() -> None:
    authority = _PreparationAuthority()
    manager = RetainedChatRunManager(authority)
    prepared = _prepared(uuid4())
    release = asyncio.Event()
    producer_finished = asyncio.Event()

    first_chunk = StartChunk(messageId=str(uuid4()))
    second_chunk = TextDeltaChunk(id="text-1", delta="continued")

    async def stream(_prepared: PreparedChatRun) -> AsyncGenerator[StreamChunk, None]:
        yield first_chunk
        await release.wait()
        yield second_chunk
        producer_finished.set()

    admitted = await _start(manager, prepared, stream)
    first_bytes = await anext(admitted.reader)
    assert first_bytes == encode_ui_sse_chunk(first_chunk).encode()
    await admitted.reader.aclose()
    assert await manager.is_thread_active(prepared.thread_id)

    fast = await manager.resume(
        thread_id=prepared.thread_id,
        stream_id=admitted.stream_id,
    )
    slow = await manager.resume(
        thread_id=prepared.thread_id,
        stream_id=admitted.stream_id,
    )
    assert fast is not None
    assert slow is not None
    assert await anext(fast) == first_bytes

    release.set()
    fast_tail = await _bytes(fast)
    await asyncio.wait_for(producer_finished.wait(), timeout=1)
    # The untouched reader cannot backpressure producer settlement.
    assert not await manager.is_thread_active(prepared.thread_id)
    slow_bytes = await _bytes(slow)

    expected = (
        encode_ui_sse_chunk(first_chunk)
        + encode_ui_sse_chunk(second_chunk)
        + encode_ui_done()
    ).encode()
    assert first_bytes + fast_tail == expected
    assert slow_bytes == expected
    await manager.shutdown()


async def test_cancelled_reader_close_finishes_accounting_once() -> None:
    first_chunk = StartChunk(messageId=str(uuid4()))
    encoded_chunk = encode_ui_sse_chunk(first_chunk).encode()
    failure_contract = (
        encode_ui_sse_chunk(ErrorChunk(errorText="The assistant response failed."))
        + encode_ui_done()
    ).encode()
    manager = RetainedChatRunManager(
        _PreparationAuthority(),
        limits=RetainedChatRunLimits(
            max_stream_bytes=len(encoded_chunk) + len(failure_contract),
            max_active_runs=1,
            max_total_bytes=len(encoded_chunk) + len(failure_contract),
            terminal_ttl_seconds=0,
        ),
    )
    release = asyncio.Event()

    async def blocked(_prepared: PreparedChatRun) -> AsyncGenerator[StreamChunk, None]:
        yield first_chunk
        await release.wait()

    prepared = _prepared(uuid4())
    admitted = await _start(manager, prepared, blocked)
    assert await anext(admitted.reader) == encoded_chunk

    close_entered = asyncio.Event()

    async def close_reader() -> None:
        close_entered.set()
        await admitted.reader.aclose()

    async with manager._changed:
        close_task = asyncio.create_task(close_reader())
        await close_entered.wait()
        close_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await close_task

    # The shielded manager cleanup completes even though its caller disappeared.
    await admitted.reader.aclose()
    observer = await manager.resume(
        thread_id=prepared.thread_id,
        stream_id=admitted.stream_id,
    )
    assert observer is not None
    release.set()
    await _bytes(observer)
    assert not await manager.is_thread_active(prepared.thread_id)

    # Exact capacity succeeds only if the first terminal buffer was released.
    followup = await _start(manager, _prepared(uuid4()), blocked)
    assert await anext(followup.reader) == encoded_chunk
    await followup.reader.aclose()
    await manager.shutdown()


async def test_completion_failure_and_cancellation_wake_readers() -> None:
    manager = RetainedChatRunManager(_PreparationAuthority())

    async def completed(
        _prepared: PreparedChatRun,
    ) -> AsyncGenerator[StreamChunk, None]:
        yield TextDeltaChunk(id="text", delta="ok")

    complete_prepared = _prepared(uuid4())
    complete = await _start(manager, complete_prepared, completed)
    assert (
        await _bytes(complete.reader)
        == (
            encode_ui_sse_chunk(TextDeltaChunk(id="text", delta="ok"))
            + encode_ui_done()
        ).encode()
    )
    assert (
        await manager.cancel(
            thread_id=complete_prepared.thread_id,
            stream_id=complete.stream_id,
        )
        is RetainedChatRunOutcome.COMPLETED
    )

    async def failed(_prepared: PreparedChatRun) -> AsyncGenerator[StreamChunk, None]:
        yield TextDeltaChunk(id="text", delta="partial")
        raise RuntimeError("private provider detail")

    failed_prepared = _prepared(uuid4())
    failure = await _start(manager, failed_prepared, failed)
    failure_bytes = await _bytes(failure.reader)
    assert (
        failure_bytes
        == (
            encode_ui_sse_chunk(TextDeltaChunk(id="text", delta="partial"))
            + encode_ui_sse_chunk(
                ErrorChunk(errorText="The assistant response failed.")
            )
            + encode_ui_done()
        ).encode()
    )
    assert b"private provider detail" not in failure_bytes

    waiting = asyncio.Event()

    async def blocked(_prepared: PreparedChatRun) -> AsyncGenerator[StreamChunk, None]:
        yield TextDeltaChunk(id="text", delta="partial")
        waiting.set()
        await asyncio.Event().wait()

    cancelled_prepared = _prepared(uuid4())
    cancelled = await _start(manager, cancelled_prepared, blocked)
    assert await anext(cancelled.reader)
    await asyncio.wait_for(waiting.wait(), timeout=1)
    attached = await manager.resume(
        thread_id=cancelled_prepared.thread_id,
        stream_id=cancelled.stream_id,
    )
    assert attached is not None
    outcome = await manager.cancel(
        thread_id=cancelled_prepared.thread_id,
        stream_id=cancelled.stream_id,
    )
    assert outcome is RetainedChatRunOutcome.CANCELLED
    assert await _bytes(cancelled.reader) == b""
    assert (
        await _bytes(attached)
        == encode_ui_sse_chunk(TextDeltaChunk(id="text", delta="partial")).encode()
    )
    await manager.shutdown()


async def test_cancellation_reports_completion_when_stream_commit_won() -> None:
    manager = RetainedChatRunManager(_PreparationAuthority())
    prepared = _prepared(uuid4())
    persistence_started = asyncio.Event()

    async def commit_wins(
        _prepared: PreparedChatRun,
    ) -> AsyncGenerator[StreamChunk, None]:
        yield TextDeltaChunk(id="text", delta="durable")
        persistence_started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            # Mirrors stream_chat_run after its cancellation-shielded commit.
            return

    admitted = await _start(manager, prepared, commit_wins)
    assert await anext(admitted.reader)
    await asyncio.wait_for(persistence_started.wait(), timeout=1)
    assert (
        await manager.cancel(
            thread_id=prepared.thread_id,
            stream_id=admitted.stream_id,
        )
        is RetainedChatRunOutcome.COMPLETED
    )
    assert await _bytes(admitted.reader) == encode_ui_done().encode()
    await manager.shutdown()


async def test_thread_reservation_conflicts_but_different_threads_progress() -> None:
    authority = _PreparationAuthority()
    manager = RetainedChatRunManager(authority)
    release = asyncio.Event()
    started: set[UUID] = set()
    both_started = asyncio.Event()

    async def blocked(prepared: PreparedChatRun) -> AsyncGenerator[StreamChunk, None]:
        started.add(prepared.thread_id)
        if len(started) == 2:
            both_started.set()
        yield StartChunk(messageId=str(uuid4()))
        await release.wait()

    first_prepared = _prepared(uuid4())
    first = await _start(manager, first_prepared, blocked)
    with pytest.raises(ChatRunActiveError):
        await _start(manager, _prepared(first_prepared.thread_id), blocked)

    second_prepared = _prepared(uuid4())
    second = await _start(manager, second_prepared, blocked)
    await asyncio.wait_for(both_started.wait(), timeout=1)
    release.set()
    await asyncio.gather(_bytes(first.reader), _bytes(second.reader))
    assert started == {first_prepared.thread_id, second_prepared.thread_id}
    assert authority.calls == 2
    await manager.shutdown()


async def test_preparation_failure_releases_reservation_without_starting_task() -> None:
    manager = RetainedChatRunManager(_PreparationAuthority())
    thread_id = uuid4()
    execution_count = 0

    async def reject(_session: AsyncSession) -> PreparedChatRun:
        raise RuntimeError("preparation failed")

    async def stream(_prepared: PreparedChatRun) -> AsyncGenerator[StreamChunk, None]:
        nonlocal execution_count
        execution_count += 1
        yield StartChunk(messageId=str(uuid4()))

    with pytest.raises(RuntimeError, match="preparation failed"):
        await manager.start(
            thread_id=thread_id,
            request_id=f"req-{thread_id}",
            prepare=reject,
            stream_factory=stream,
        )

    assert not await manager.is_thread_active(thread_id)
    followup = await _start(manager, _prepared(thread_id), stream)
    await _bytes(followup.reader)
    assert execution_count == 1
    await manager.shutdown()


async def test_active_and_byte_limits_fail_safely_without_task_leaks() -> None:
    failure_contract = (
        encode_ui_sse_chunk(ErrorChunk(errorText="The assistant response failed."))
        + encode_ui_done()
    ).encode()
    authority = _PreparationAuthority()
    limits = RetainedChatRunLimits(
        max_stream_bytes=len(failure_contract) + 32,
        max_active_runs=1,
        max_total_bytes=len(failure_contract) + 32,
        max_terminal_runs=1,
    )
    manager = RetainedChatRunManager(authority, limits=limits)
    release = asyncio.Event()

    async def oversized(
        _prepared: PreparedChatRun,
    ) -> AsyncGenerator[StreamChunk, None]:
        yield TextDeltaChunk(id="text", delta="x" * 1000)
        await release.wait()

    first_prepared = _prepared(uuid4())
    first = await _start(manager, first_prepared, oversized)
    with pytest.raises(ChatRunCapacityError):
        await _start(manager, _prepared(uuid4()), oversized)
    # Capacity rejection happens before preparation.
    assert authority.calls == 1
    assert await _bytes(first.reader) == failure_contract
    assert not await manager.is_thread_active(first_prepared.thread_id)
    await manager.shutdown()


async def test_terminal_pruning_never_removes_active_stream() -> None:
    manager = RetainedChatRunManager(
        _PreparationAuthority(),
        limits=RetainedChatRunLimits(
            max_terminal_runs=0,
            terminal_ttl_seconds=0,
        ),
    )
    prepared = _prepared(uuid4())
    release = asyncio.Event()

    async def blocked(_prepared: PreparedChatRun) -> AsyncGenerator[StreamChunk, None]:
        yield StartChunk(messageId=str(uuid4()))
        await release.wait()

    admitted = await _start(manager, prepared, blocked)
    assert await anext(admitted.reader)
    await manager.prune()
    replay = await manager.resume(
        thread_id=prepared.thread_id,
        stream_id=admitted.stream_id,
    )
    assert replay is not None
    release.set()
    await asyncio.gather(_bytes(admitted.reader), _bytes(replay))
    assert (
        await manager.cancel(
            thread_id=prepared.thread_id,
            stream_id=admitted.stream_id,
        )
        is None
    )
    await manager.shutdown()


async def test_shutdown_stops_admission_and_settles_producers() -> None:
    manager = RetainedChatRunManager(_PreparationAuthority())
    prepared = _prepared(uuid4())
    closed = asyncio.Event()

    async def blocked(_prepared: PreparedChatRun) -> AsyncGenerator[StreamChunk, None]:
        try:
            yield StartChunk(messageId=str(uuid4()))
            await asyncio.Event().wait()
        finally:
            closed.set()

    admitted = await _start(manager, prepared, blocked)
    assert await anext(admitted.reader)
    await manager.shutdown()
    await asyncio.wait_for(closed.wait(), timeout=1)
    assert not await manager.is_thread_active(prepared.thread_id)
    assert await _bytes(admitted.reader) == b""
    with pytest.raises(ChatRunCapacityError, match="closed"):
        await _start(manager, _prepared(uuid4()), blocked)


async def test_shutdown_invalidates_preparation_before_task_promotion() -> None:
    manager = RetainedChatRunManager(_PreparationAuthority())
    prepared = _prepared(uuid4())
    preparation_started = asyncio.Event()
    release_preparation = asyncio.Event()
    execution_count = 0

    async def prepare(_session: AsyncSession) -> PreparedChatRun:
        preparation_started.set()
        await release_preparation.wait()
        return prepared

    async def stream(_prepared: PreparedChatRun) -> AsyncGenerator[StreamChunk, None]:
        nonlocal execution_count
        execution_count += 1
        yield StartChunk(messageId=str(uuid4()))

    admission = asyncio.create_task(
        manager.start(
            thread_id=prepared.thread_id,
            request_id=f"req-{prepared.thread_id}",
            prepare=prepare,
            stream_factory=stream,
        )
    )
    await asyncio.wait_for(preparation_started.wait(), timeout=1)
    await manager.shutdown()
    release_preparation.set()

    with pytest.raises(ChatRunCapacityError, match="closed"):
        await admission
    assert execution_count == 0
    assert not await manager.is_thread_active(prepared.thread_id)
