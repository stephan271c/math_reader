from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, Iterator
import logging
from typing import cast
from uuid import UUID, uuid4

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from app.chat.exceptions import ChatRunCapacityError
from app.chat.runs.execution import RetainedChatRunExecution
from app.chat.runs.retained import (
    RetainedChatRunLimits,
    RetainedChatRunManager,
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

    async def prepare_stream(self, *, thread_id: UUID, prepare):
        self.calls += 1
        prepared = await prepare(cast(AsyncSession, object()))
        if prepared.thread_id != thread_id:
            raise RuntimeError("test preparation changed thread")
        return prepared


@pytest.fixture
def retained_caplog(
    caplog: pytest.LogCaptureFixture,
) -> Iterator[pytest.LogCaptureFixture]:
    app_logger = logging.getLogger("app")
    app_logger.addHandler(caplog.handler)
    caplog.set_level(logging.INFO, logger="app.chat.runs.retained")
    try:
        yield caplog
    finally:
        app_logger.removeHandler(caplog.handler)


def _prepared(thread_id: UUID) -> PreparedChatRun:
    return PreparedChatRun(
        thread_id=thread_id,
        human_message_id=uuid4(),
        turn_id=uuid4(),
        agent_input={"messages": []},
        context=_prepared_pdf_chat_context(project_id=uuid4()),
        canonical_base=CanonicalRunBase.initial(),
    )


async def _start(manager, prepared, stream_factory):
    async def prepare(_session: AsyncSession) -> PreparedChatRun:
        return prepared

    return await manager.start(
        thread_id=prepared.thread_id,
        project_id=prepared.context.project_id,
        request_id=f"req-{prepared.thread_id}",
        prepare=prepare,
        stream_factory=_managed_stream_factory(stream_factory),
    )


def _managed_stream_factory(stream_factory):
    def managed_stream(
        run: PreparedChatRun,
        _execution: RetainedChatRunExecution,
    ) -> AsyncGenerator[StreamChunk, None]:
        return stream_factory(run)

    return managed_stream


async def _bytes(reader: RetainedChatRunReader) -> bytes:
    return b"".join([chunk async for chunk in reader])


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


async def test_shutdown_timeout_emits_cancellation_failure_metrics(
    retained_caplog: pytest.LogCaptureFixture,
) -> None:
    caplog = retained_caplog
    manager = RetainedChatRunManager(
        _PreparationAuthority(),
        limits=RetainedChatRunLimits(shutdown_timeout_seconds=0.01),
    )
    prepared = _prepared(uuid4())
    release = asyncio.Event()

    async def stubborn(_prepared: PreparedChatRun) -> AsyncGenerator[StreamChunk, None]:
        yield StartChunk(messageId=str(uuid4()))
        while not release.is_set():
            try:
                await release.wait()
            except asyncio.CancelledError:
                asyncio.current_task().uncancel()

    admitted = await _start(manager, prepared, stubborn)
    await anext(admitted.reader)
    with pytest.raises(RuntimeError, match="shutdown timeout"):
        await manager.shutdown()

    timeout_record = next(
        record
        for record in caplog.records
        if getattr(record, "chat_lifecycle_event", None) == "cancellation_timeout"
    )
    assert timeout_record.timeout_kind == "shutdown"
    assert timeout_record.pending_count == 1
    assert timeout_record.active_lifecycle_count == 1

    release.set()
    await _bytes(admitted.reader)
    await manager.shutdown()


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
            project_id=prepared.context.project_id,
            request_id=f"req-{prepared.thread_id}",
            prepare=prepare,
            stream_factory=_managed_stream_factory(stream),
        )
    )
    await asyncio.wait_for(preparation_started.wait(), timeout=1)
    await manager.shutdown()

    with pytest.raises(asyncio.CancelledError):
        await admission
    assert execution_count == 0
    assert not await manager.is_thread_active(prepared.thread_id)
