from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, Iterator
import logging
from typing import Any, cast
from uuid import UUID, uuid4

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

import app.chat.runs.retained as retained_module
from app.chat.exceptions import (
    ChatRunActiveError,
    ChatRunCapacityError,
    ChatRunQuiescenceError,
)
from app.chat.runs.retained import (
    RetainedChatRunInvariantError,
    RetainedChatRunExecution,
    RetainedChatRunLimits,
    RetainedChatRunManager,
    RetainedChatRunOutcome,
    RetainedChatRunReader,
    RetainedChatRunSettlementReason,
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


@pytest.fixture
def retained_caplog(
    caplog: pytest.LogCaptureFixture,
) -> Iterator[pytest.LogCaptureFixture]:
    """Capture app logs despite the configured first-party propagation boundary."""

    app_logger = logging.getLogger("app")
    app_logger.addHandler(caplog.handler)
    caplog.set_level(logging.INFO, logger="app.chat.runs.retained")
    try:
        yield caplog
    finally:
        app_logger.removeHandler(caplog.handler)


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

    async def stream(
        _prepared: PreparedChatRun,
    ) -> AsyncGenerator[StreamChunk, None]:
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


async def test_lifecycle_logs_report_bounded_counts_and_request_correlation(
    retained_caplog: pytest.LogCaptureFixture,
) -> None:
    caplog = retained_caplog
    manager = RetainedChatRunManager(_PreparationAuthority())
    prepared = _prepared(uuid4())
    release = asyncio.Event()
    sensitive_markers = (
        "private-prompt-sentinel",
        "private-tool-payload-sentinel",
        "private-provider-output-sentinel",
    )

    async def blocked(_prepared: PreparedChatRun) -> AsyncGenerator[StreamChunk, None]:
        yield StartChunk(messageId=str(uuid4()))
        yield TextDeltaChunk(id="private", delta="|".join(sensitive_markers))
        await release.wait()

    admitted = await _start(manager, prepared, blocked)
    await anext(admitted.reader)
    await admitted.reader.aclose()
    resumed = await manager.resume(
        thread_id=prepared.thread_id,
        stream_id=admitted.stream_id,
        request_id="req-resume",
    )
    assert resumed is not None
    release.set()
    await _bytes(resumed)
    assert (
        await manager.resume(
            thread_id=prepared.thread_id,
            stream_id=admitted.stream_id,
            request_id="req-miss",
        )
        is None
    )

    records = {
        record.chat_lifecycle_event: record
        for record in caplog.records
        if hasattr(record, "chat_lifecycle_event")
    }
    admitted_record = records["admitted"]
    assert admitted_record.active_run_count == 1
    assert admitted_record.active_producer_count == 1
    assert admitted_record.retained_stream_count == 1
    assert admitted_record.request_id == f"req-{prepared.thread_id}"
    assert admitted_record.project_id == prepared.context.project_id
    assert admitted_record.thread_id == prepared.thread_id
    assert admitted_record.stream_id == admitted.stream_id

    attached_record = records["resume_attached"]
    assert attached_record.request_id == "req-resume"
    assert attached_record.parent_request_id == f"req-{prepared.thread_id}"
    assert attached_record.reader_count == 1

    settled_record = records["settled"]
    assert settled_record.delivery_outcome == "completed"
    assert not settled_record.durable_commit_won
    assert settled_record.settlement_reason == "completed"
    assert settled_record.active_run_count == 0
    assert settled_record.active_producer_count == 0
    assert records["resume_missed"].request_id == "req-miss"
    assert records["resume_missed"].parent_request_id == f"req-{prepared.thread_id}"
    assert records["resume_missed"].project_id == prepared.context.project_id
    assert records["resume_missed"].resume_miss_reason == "terminal"
    rendered_records = "\n".join(
        f"{record.getMessage()} {vars(record)!r}" for record in caplog.records
    )
    for marker in sensitive_markers:
        assert marker not in rendered_records
    await manager.shutdown()


@pytest.mark.parametrize(
    ("action", "expected_reason"),
    (
        ("stop", "explicit_stop"),
        ("delete", "destructive_deletion"),
        ("shutdown", "shutdown_cancelled"),
    ),
)
async def test_cancelled_lifecycle_logs_identify_the_owner_action(
    action: str,
    expected_reason: str,
    retained_caplog: pytest.LogCaptureFixture,
) -> None:
    caplog = retained_caplog
    manager = RetainedChatRunManager(_PreparationAuthority())
    prepared = _prepared(uuid4())

    async def blocked(_prepared: PreparedChatRun) -> AsyncGenerator[StreamChunk, None]:
        yield StartChunk(messageId=str(uuid4()))
        await asyncio.Event().wait()

    admitted = await _start(manager, prepared, blocked)
    await anext(admitted.reader)
    if action == "stop":
        await manager.cancel(
            thread_id=prepared.thread_id,
            stream_id=admitted.stream_id,
            request_id="req-stop",
        )
    elif action == "delete":
        async with manager.quiesce_thread(
            thread_id=prepared.thread_id,
            project_id=prepared.context.project_id,
        ):
            pass
    else:
        await manager.shutdown()

    settled = [
        record
        for record in caplog.records
        if getattr(record, "chat_lifecycle_event", None) == "settled"
    ]
    assert settled
    assert {record.delivery_outcome for record in settled} == {"cancelled"}
    assert {record.settlement_reason for record in settled} == {expected_reason}
    assert {record.active_producer_count for record in settled} == {0}
    await _bytes(admitted.reader)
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


async def test_settlement_failure_wakes_waiters_and_leaves_thread_failed_closed(
    monkeypatch: pytest.MonkeyPatch,
    retained_caplog: pytest.LogCaptureFixture,
) -> None:
    manager = RetainedChatRunManager(_PreparationAuthority())
    prepared = _prepared(uuid4())
    settlement_error = RuntimeError("settlement invariant")
    settlement_entered = asyncio.Event()
    release_settlement = asyncio.Event()

    async def fail_settlement(*_args: object, **_kwargs: object) -> None:
        settlement_entered.set()
        await release_settlement.wait()
        raise settlement_error

    monkeypatch.setattr(manager, "_settle", fail_settlement)

    async def completed(
        _prepared: PreparedChatRun,
    ) -> AsyncGenerator[StreamChunk, None]:
        yield TextDeltaChunk(id="text", delta="complete before settlement")

    admitted = await _start(manager, prepared, completed)
    run = manager._runs_by_stream[admitted.stream_id]
    producer_task = run.task
    assert producer_task is not None
    reader_task = asyncio.create_task(_bytes(admitted.reader))
    await asyncio.wait_for(settlement_entered.wait(), timeout=1)
    stop_task = asyncio.create_task(
        manager.cancel(
            thread_id=prepared.thread_id,
            stream_id=admitted.stream_id,
        )
    )

    with pytest.raises(ChatRunActiveError):
        await _start(manager, _prepared(prepared.thread_id), completed)
    assert not reader_task.done()
    assert not stop_task.done()
    release_settlement.set()

    with pytest.raises(RuntimeError, match="settlement invariant") as reader_failure:
        await asyncio.wait_for(reader_task, timeout=1)
    assert reader_failure.value is settlement_error
    await admitted.reader.aclose()
    with pytest.raises(RuntimeError, match="settlement invariant") as stop_failure:
        await asyncio.wait_for(stop_task, timeout=1)
    assert stop_failure.value is settlement_error

    done, pending = await asyncio.wait((producer_task,), timeout=1)
    assert done == {producer_task}
    assert not pending
    assert producer_task.exception() is settlement_error
    assert run.settled.done()
    assert run.settled.exception() is settlement_error
    assert run.delivery_outcome is None
    assert manager._active_by_thread[prepared.thread_id] is run

    with pytest.raises(ChatRunActiveError):
        await _start(manager, _prepared(prepared.thread_id), completed)
    with pytest.raises(RuntimeError, match="settlement invariant"):
        await asyncio.wait_for(
            manager.cancel(
                thread_id=prepared.thread_id,
                stream_id=admitted.stream_id,
            ),
            timeout=1,
        )
    with pytest.raises(RuntimeError, match="settlement invariant"):
        async with manager.quiesce_thread(
            thread_id=prepared.thread_id,
            project_id=prepared.context.project_id,
        ):
            pytest.fail("fatal settlement must prevent destructive mutation")
    with pytest.raises(RuntimeError, match="settlement invariant"):
        await asyncio.wait_for(manager.shutdown(), timeout=1)

    assert not [
        record
        for record in retained_caplog.records
        if "Task exception was never retrieved" in record.getMessage()
    ]


async def test_producer_exit_before_settlement_fails_every_waiter_closed(
    monkeypatch: pytest.MonkeyPatch,
    retained_caplog: pytest.LogCaptureFixture,
) -> None:
    manager = RetainedChatRunManager(_PreparationAuthority())
    prepared = _prepared(uuid4())
    producer_entered = asyncio.Event()
    release_producer = asyncio.Event()

    async def skip_settlement(*_args: object, **_kwargs: object) -> None:
        return

    monkeypatch.setattr(manager, "_settle_or_fail", skip_settlement)

    async def completed(
        _prepared: PreparedChatRun,
    ) -> AsyncGenerator[StreamChunk, None]:
        yield TextDeltaChunk(id="text", delta="producer exited")
        producer_entered.set()
        await release_producer.wait()

    admitted = await _start(manager, prepared, completed)
    run = manager._runs_by_stream[admitted.stream_id]
    producer_task = run.task
    assert producer_task is not None
    assert await anext(admitted.reader)
    await asyncio.wait_for(producer_entered.wait(), timeout=1)
    reader_task = asyncio.create_task(_bytes(admitted.reader))
    release_producer.set()

    with pytest.raises(
        RetainedChatRunInvariantError,
        match="producer exited without resolving settlement",
    ) as reader_failure:
        await asyncio.wait_for(reader_task, timeout=1)
    await admitted.reader.aclose()
    stop_task = asyncio.create_task(
        manager.cancel(
            thread_id=prepared.thread_id,
            stream_id=admitted.stream_id,
        )
    )
    with pytest.raises(RetainedChatRunInvariantError) as stop_failure:
        await asyncio.wait_for(stop_task, timeout=1)
    assert stop_failure.value is reader_failure.value

    with pytest.raises(RetainedChatRunInvariantError) as quiescence_failure:
        async with manager.quiesce_thread(
            thread_id=prepared.thread_id,
            project_id=prepared.context.project_id,
        ):
            pytest.fail("broken producer entered destructive mutation")
    assert quiescence_failure.value is reader_failure.value
    with pytest.raises(ChatRunActiveError):
        await _start(manager, _prepared(prepared.thread_id), completed)
    assert await manager.is_thread_active(prepared.thread_id)

    done, pending = await asyncio.wait((producer_task,), timeout=1)
    assert done == {producer_task}
    assert not pending
    assert producer_task.exception() is None
    assert run.settled.exception() is reader_failure.value
    with pytest.raises(RetainedChatRunInvariantError) as shutdown_failure:
        await manager.shutdown()
    assert shutdown_failure.value is reader_failure.value
    assert not [
        record
        for record in retained_caplog.records
        if "Task exception was never retrieved" in record.getMessage()
        or "Future exception was never retrieved" in record.getMessage()
    ]


@pytest.mark.parametrize(
    "phase",
    (
        retained_module._RetainedChatRunPhase.SCHEDULED,
        retained_module._RetainedChatRunPhase.PRODUCING,
    ),
)
@pytest.mark.parametrize("cancelled_settlement", (False, True))
async def test_producer_callback_rejects_phase_future_disagreement(
    phase: retained_module._RetainedChatRunPhase,
    cancelled_settlement: bool,
    retained_caplog: pytest.LogCaptureFixture,
) -> None:
    manager = RetainedChatRunManager(_PreparationAuthority())

    async def producer() -> None:
        return

    producer_task = asyncio.create_task(producer())
    await producer_task
    settlement = asyncio.get_running_loop().create_future()
    if cancelled_settlement:
        settlement.cancel()
    else:
        settlement.set_result(RetainedChatRunOutcome.COMPLETED)
    run = retained_module._RetainedChatRun(
        stream_id=uuid4(),
        thread_id=uuid4(),
        project_id=uuid4(),
        request_id="impossible-state",
        execution=RetainedChatRunExecution(),
        settled=settlement,
        admission_task=None,
        phase=phase,
        task=producer_task,
    )
    manager._runs_by_stream[run.stream_id] = run
    manager._active_by_thread[run.thread_id] = run
    manager._reserved_terminal_bytes = len(retained_module._FAILURE_BYTES)
    snapshot = (
        run.phase,
        run.task,
        run.delivery_outcome,
        run.settled_at,
        manager._runs_by_stream.copy(),
        manager._active_by_thread.copy(),
        manager._reserved_terminal_bytes,
        manager._retained_bytes,
    )

    manager._producer_task_done(run, producer_task)

    assert (
        run.phase,
        run.task,
        run.delivery_outcome,
        run.settled_at,
        manager._runs_by_stream,
        manager._active_by_thread,
        manager._reserved_terminal_bytes,
        manager._retained_bytes,
    ) == snapshot
    invariant_record = next(
        record
        for record in retained_caplog.records
        if record.exc_info is not None
        and isinstance(record.exc_info[1], RetainedChatRunInvariantError)
    )
    assert "phase disagrees with its owned state" in str(invariant_record.exc_info[1])


async def test_terminal_publication_uses_the_selected_aggregate_outcome() -> None:
    async def producer() -> None:
        await asyncio.Event().wait()

    producer_task = asyncio.create_task(producer())
    settlement = asyncio.get_running_loop().create_future()
    run = retained_module._RetainedChatRun(
        stream_id=uuid4(),
        thread_id=uuid4(),
        project_id=uuid4(),
        request_id="publication",
        execution=RetainedChatRunExecution(),
        settled=settlement,
        admission_task=None,
        phase=retained_module._RetainedChatRunPhase.SETTLING,
        task=producer_task,
        delivery_outcome=RetainedChatRunOutcome.COMPLETED,
        settled_at=1.0,
    )

    run.publish_terminal_settlement()

    assert run.phase is retained_module._RetainedChatRunPhase.TERMINAL
    assert run.task is None
    assert settlement.result() is RetainedChatRunOutcome.COMPLETED
    producer_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await producer_task


async def test_invalid_terminal_publication_fails_before_mutation() -> None:
    settlement = asyncio.get_running_loop().create_future()
    run = retained_module._RetainedChatRun(
        stream_id=uuid4(),
        thread_id=uuid4(),
        project_id=uuid4(),
        request_id="invalid-publication",
        execution=RetainedChatRunExecution(),
        settled=settlement,
        admission_task=None,
        phase=retained_module._RetainedChatRunPhase.SETTLING,
        task=None,
        delivery_outcome=RetainedChatRunOutcome.COMPLETED,
        settled_at=1.0,
    )
    snapshot = (
        run.phase,
        run.task,
        run.delivery_outcome,
        run.settled_at,
        run.settled.done(),
    )

    with pytest.raises(
        RetainedChatRunInvariantError,
        match="Cannot publish an incomplete retained chat settlement",
    ):
        run.publish_terminal_settlement()

    assert (
        run.phase,
        run.task,
        run.delivery_outcome,
        run.settled_at,
        run.settled.done(),
    ) == snapshot
    settlement.cancel()


async def test_prepublication_manager_failure_retains_accounting_and_ownership_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager = RetainedChatRunManager(_PreparationAuthority())
    prepared = _prepared(uuid4())
    chunk = TextDeltaChunk(id="text", delta="selected before manager failure")
    pruning_error = RuntimeError("terminal pruning failed")
    prune_calls = 0
    original_prune = manager._prune_locked

    def reject_settlement_prune(now: float) -> None:
        nonlocal prune_calls
        if any(
            run.phase is retained_module._RetainedChatRunPhase.SETTLING
            for run in manager._runs_by_stream.values()
        ):
            prune_calls += 1
            if prune_calls == 1:
                raise pruning_error
        original_prune(now)

    monkeypatch.setattr(manager, "_prune_locked", reject_settlement_prune)

    async def completed(
        _prepared: PreparedChatRun,
    ) -> AsyncGenerator[StreamChunk, None]:
        yield chunk

    admitted = await _start(manager, prepared, completed)
    run = manager._runs_by_stream[admitted.stream_id]
    prune_calls = 0
    with pytest.raises(RuntimeError, match="terminal pruning failed") as failure:
        await run.settled
    assert failure.value is pruning_error

    encoded_chunk = encode_ui_sse_chunk(chunk).encode()
    snapshot = (
        run.phase,
        manager._retained_bytes,
        manager._reserved_terminal_bytes,
        tuple(run.chunks),
        run.byte_count,
        manager._runs_by_stream.get(run.stream_id),
        manager._active_by_thread.get(run.thread_id),
        run.delivery_outcome,
        run.settled_at,
        run.settled.exception(),
        prune_calls,
    )
    assert snapshot == (
        retained_module._RetainedChatRunPhase.BROKEN,
        len(encoded_chunk) + len(retained_module._DONE_BYTES),
        0,
        (encoded_chunk, retained_module._DONE_BYTES),
        len(encoded_chunk) + len(retained_module._DONE_BYTES),
        run,
        run,
        None,
        None,
        pruning_error,
        1,
    )

    with pytest.raises(RetainedChatRunInvariantError):
        await manager._settle(
            run,
            RetainedChatRunOutcome.FAILED,
            retained_module._FAILURE_BYTES,
            RetainedChatRunSettlementReason.FAILED,
        )
    assert (
        run.phase,
        manager._retained_bytes,
        manager._reserved_terminal_bytes,
        tuple(run.chunks),
        run.byte_count,
        manager._runs_by_stream.get(run.stream_id),
        manager._active_by_thread.get(run.thread_id),
        run.delivery_outcome,
        run.settled_at,
        run.settled.exception(),
        prune_calls,
    ) == snapshot
    with pytest.raises(RuntimeError) as stop_failure:
        await manager.cancel(
            thread_id=prepared.thread_id,
            stream_id=admitted.stream_id,
        )
    assert stop_failure.value is pruning_error
    await admitted.reader.aclose()
    with pytest.raises(RuntimeError) as shutdown_failure:
        await manager.shutdown()
    assert shutdown_failure.value is pruning_error


@pytest.mark.parametrize(
    "phase",
    (
        retained_module._RetainedChatRunPhase.SCHEDULED,
        retained_module._RetainedChatRunPhase.PRODUCING,
        retained_module._RetainedChatRunPhase.SETTLING,
    ),
)
async def test_fail_closed_wakes_waiters_from_each_owned_failure_phase(
    phase: retained_module._RetainedChatRunPhase,
) -> None:
    async def producer() -> None:
        await asyncio.Event().wait()

    producer_task = asyncio.create_task(producer())
    if phase is retained_module._RetainedChatRunPhase.SCHEDULED:
        producer_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await producer_task
    settlement = asyncio.get_running_loop().create_future()
    terminal_selected = phase is retained_module._RetainedChatRunPhase.SETTLING
    run = retained_module._RetainedChatRun(
        stream_id=uuid4(),
        thread_id=uuid4(),
        project_id=uuid4(),
        request_id="fail-closed",
        execution=RetainedChatRunExecution(),
        settled=settlement,
        admission_task=None,
        phase=phase,
        task=producer_task,
        delivery_outcome=(RetainedChatRunOutcome.FAILED if terminal_selected else None),
        settled_at=1.0 if terminal_selected else None,
    )
    failure = RuntimeError(f"{phase.value} failure")

    run.fail_closed(failure)

    assert run.phase is retained_module._RetainedChatRunPhase.BROKEN
    assert run.delivery_outcome is None
    assert run.settled_at is None
    with pytest.raises(RuntimeError) as waiter_failure:
        await settlement
    assert waiter_failure.value is failure
    if not producer_task.done():
        producer_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await producer_task


@pytest.mark.parametrize(
    "phase",
    (
        retained_module._RetainedChatRunPhase.PREPARING,
        retained_module._RetainedChatRunPhase.REJECTED,
        retained_module._RetainedChatRunPhase.TERMINAL,
        retained_module._RetainedChatRunPhase.BROKEN,
    ),
)
async def test_fail_closed_rejects_unowned_source_phase_before_mutation(
    phase: retained_module._RetainedChatRunPhase,
) -> None:
    settlement = asyncio.get_running_loop().create_future()
    run = retained_module._RetainedChatRun(
        stream_id=uuid4(),
        thread_id=uuid4(),
        project_id=uuid4(),
        request_id="invalid-fail-closed",
        execution=RetainedChatRunExecution(),
        settled=settlement,
        admission_task=(
            asyncio.current_task()
            if phase is retained_module._RetainedChatRunPhase.PREPARING
            else None
        ),
        phase=phase,
    )
    snapshot = (
        run.phase,
        run.admission_task,
        run.task,
        run.delivery_outcome,
        run.settled_at,
        run.settled.done(),
    )

    with pytest.raises(
        RetainedChatRunInvariantError,
        match="Cannot fail-close",
    ):
        run.fail_closed(RuntimeError("invalid source"))

    assert (
        run.phase,
        run.admission_task,
        run.task,
        run.delivery_outcome,
        run.settled_at,
        run.settled.done(),
    ) == snapshot
    settlement.cancel()


async def test_resume_fails_fast_for_nonterminal_inactive_index() -> None:
    manager = RetainedChatRunManager(_PreparationAuthority())
    prepared = _prepared(uuid4())
    release = asyncio.Event()

    async def blocked(_prepared: PreparedChatRun) -> AsyncGenerator[StreamChunk, None]:
        yield StartChunk(messageId=str(uuid4()))
        await release.wait()

    admitted = await _start(manager, prepared, blocked)
    assert await anext(admitted.reader)
    assert (
        await manager.resume(
            thread_id=prepared.thread_id,
            stream_id=uuid4(),
        )
        is None
    )
    assert (
        await manager.resume(
            thread_id=uuid4(),
            stream_id=admitted.stream_id,
        )
        is None
    )

    run = manager._runs_by_stream[admitted.stream_id]
    async with manager._changed:
        del manager._active_by_thread[prepared.thread_id]
    try:
        with pytest.raises(
            RetainedChatRunInvariantError,
            match="Known nonterminal retained chat run is not active",
        ):
            await manager.resume(
                thread_id=prepared.thread_id,
                stream_id=admitted.stream_id,
            )
    finally:
        async with manager._changed:
            manager._active_by_thread[prepared.thread_id] = run
            manager._changed.notify_all()

    release.set()
    await _bytes(admitted.reader)
    assert (
        await manager.resume(
            thread_id=prepared.thread_id,
            stream_id=admitted.stream_id,
        )
        is None
    )
    await manager.shutdown()


async def test_valid_append_updates_buffer_and_accounting_once() -> None:
    manager = RetainedChatRunManager(_PreparationAuthority())
    current_task = cast(asyncio.Task[None], asyncio.current_task())
    run = retained_module._RetainedChatRun(
        stream_id=uuid4(),
        thread_id=uuid4(),
        project_id=uuid4(),
        request_id="valid-append",
        execution=RetainedChatRunExecution(),
        settled=asyncio.get_running_loop().create_future(),
        admission_task=None,
        phase=retained_module._RetainedChatRunPhase.PRODUCING,
        task=current_task,
    )
    manager._runs_by_stream[run.stream_id] = run
    manager._active_by_thread[run.thread_id] = run
    manager._reserved_terminal_bytes = len(retained_module._FAILURE_BYTES)
    chunk = b"one retained chunk"

    await manager._append(run, chunk)

    assert run.chunks == [chunk]
    assert run.byte_count == len(chunk)
    assert manager._retained_bytes == len(chunk)
    assert manager._reserved_terminal_bytes == len(retained_module._FAILURE_BYTES)
    run.settled.cancel()


@pytest.mark.parametrize("invalid_owner", ("phase", "task", "active_index"))
async def test_invalid_append_fails_before_buffer_or_accounting_mutation(
    invalid_owner: str,
) -> None:
    manager = RetainedChatRunManager(_PreparationAuthority())
    current_task = cast(asyncio.Task[None], asyncio.current_task())

    async def parked_producer() -> None:
        await asyncio.Event().wait()

    other_task = (
        asyncio.create_task(parked_producer()) if invalid_owner == "task" else None
    )
    run = retained_module._RetainedChatRun(
        stream_id=uuid4(),
        thread_id=uuid4(),
        project_id=uuid4(),
        request_id=f"invalid-{invalid_owner}-append",
        execution=RetainedChatRunExecution(),
        settled=asyncio.get_running_loop().create_future(),
        admission_task=None,
        phase=(
            retained_module._RetainedChatRunPhase.SCHEDULED
            if invalid_owner == "phase"
            else retained_module._RetainedChatRunPhase.PRODUCING
        ),
        task=other_task or current_task,
    )
    manager._runs_by_stream[run.stream_id] = run
    if invalid_owner != "active_index":
        manager._active_by_thread[run.thread_id] = run
    manager._reserved_terminal_bytes = len(retained_module._FAILURE_BYTES)
    snapshot = (
        tuple(run.chunks),
        run.byte_count,
        run.execution.delivery_terminal,
        manager._retained_bytes,
        manager._reserved_terminal_bytes,
        manager._runs_by_stream.copy(),
        manager._active_by_thread.copy(),
    )
    error = (
        "inactive retained chat run"
        if invalid_owner == "active_index"
        else "outside retained chat production"
    )

    with pytest.raises(RetainedChatRunInvariantError, match=error):
        await manager._append(run, b"must not be retained")

    assert (
        tuple(run.chunks),
        run.byte_count,
        run.execution.delivery_terminal,
        manager._retained_bytes,
        manager._reserved_terminal_bytes,
        manager._runs_by_stream,
        manager._active_by_thread,
    ) == snapshot
    run.settled.cancel()
    if other_task is not None:
        other_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await other_task


async def test_terminal_append_and_duplicate_settlement_fail_before_mutation(
    retained_caplog: pytest.LogCaptureFixture,
) -> None:
    manager = RetainedChatRunManager(_PreparationAuthority())
    prepared = _prepared(uuid4())
    chunk = TextDeltaChunk(id="text", delta="complete")

    async def completed(
        _prepared: PreparedChatRun,
    ) -> AsyncGenerator[StreamChunk, None]:
        yield chunk

    admitted = await _start(manager, prepared, completed)
    run = manager._runs_by_stream[admitted.stream_id]
    assert (
        await asyncio.wait_for(run.settled, timeout=1)
        is RetainedChatRunOutcome.COMPLETED
    )
    settled_records = {
        id(record): record
        for record in retained_caplog.records
        if getattr(record, "chat_lifecycle_event", None) == "settled"
        and getattr(record, "stream_id", None) == admitted.stream_id
    }
    assert len(settled_records) == 1
    settled_record = next(iter(settled_records.values()))
    assert settled_record.delivery_outcome == "completed"
    assert settled_record.settlement_reason == "completed"
    snapshot = (
        manager._retained_bytes,
        manager._reserved_terminal_bytes,
        tuple(run.chunks),
        run.byte_count,
        run.delivery_outcome,
        run.settled_at,
        manager._runs_by_stream.get(run.stream_id),
        manager._active_by_thread.get(run.thread_id),
        run.settled.result(),
    )

    with pytest.raises(
        RetainedChatRunInvariantError,
        match="Cannot append to a settled retained chat run",
    ):
        await manager._append(run, b"late")
    with pytest.raises(RetainedChatRunInvariantError):
        await manager._settle(
            run,
            RetainedChatRunOutcome.FAILED,
            b"",
            RetainedChatRunSettlementReason.FAILED,
        )

    assert (
        manager._retained_bytes,
        manager._reserved_terminal_bytes,
        tuple(run.chunks),
        run.byte_count,
        run.delivery_outcome,
        run.settled_at,
        manager._runs_by_stream.get(run.stream_id),
        manager._active_by_thread.get(run.thread_id),
        run.settled.result(),
    ) == snapshot
    assert {
        id(record): record
        for record in retained_caplog.records
        if getattr(record, "chat_lifecycle_event", None) == "settled"
        and getattr(record, "stream_id", None) == admitted.stream_id
    } == settled_records
    assert (
        await _bytes(admitted.reader)
        == (encode_ui_sse_chunk(chunk) + encode_ui_done()).encode()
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


async def test_immediate_stop_awaits_run_settlement_before_producer_starts() -> None:
    manager = RetainedChatRunManager(_PreparationAuthority())
    prepared = _prepared(uuid4())
    producer_entered = False

    async def stream(
        _prepared: PreparedChatRun,
    ) -> AsyncGenerator[StreamChunk, None]:
        nonlocal producer_entered
        producer_entered = True
        yield StartChunk(messageId=str(uuid4()))

    admitted = await _start(manager, prepared, stream)

    assert (
        await manager.cancel(
            thread_id=prepared.thread_id,
            stream_id=admitted.stream_id,
        )
        is RetainedChatRunOutcome.CANCELLED
    )
    assert not producer_entered
    assert await _bytes(admitted.reader) == b""
    await manager.shutdown()


async def test_stop_after_commit_waits_for_terminal_append(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager = RetainedChatRunManager(_PreparationAuthority())
    prepared = _prepared(uuid4())
    append_entered = asyncio.Event()
    release_append = asyncio.Event()
    stop_requested = asyncio.Event()
    original_append = manager._append

    async def blocked_append(run: Any, chunk: bytes) -> None:
        append_entered.set()
        await release_append.wait()
        await original_append(run, chunk)

    monkeypatch.setattr(manager, "_append", blocked_append)
    original_log = retained_module._log_retained_lifecycle

    def observed_log(**fields: Any) -> None:
        if fields["event"] == "stop_requested":
            stop_requested.set()
        original_log(**fields)

    monkeypatch.setattr(
        "app.chat.runs.retained._log_retained_lifecycle",
        observed_log,
    )

    chunk = TextDeltaChunk(id="text", delta="durable")

    async def committed(
        _prepared: PreparedChatRun,
        execution: RetainedChatRunExecution,
    ) -> AsyncGenerator[StreamChunk, None]:
        execution.mark_durable_commit_won()
        yield chunk

    async def prepare(_session: AsyncSession) -> PreparedChatRun:
        return prepared

    admitted = await manager.start(
        thread_id=prepared.thread_id,
        project_id=prepared.context.project_id,
        request_id=f"req-{prepared.thread_id}",
        prepare=prepare,
        stream_factory=committed,
    )
    await append_entered.wait()
    stop_task = asyncio.create_task(
        manager.cancel(
            thread_id=prepared.thread_id,
            stream_id=admitted.stream_id,
        )
    )
    await stop_requested.wait()
    assert not stop_task.done()

    release_append.set()
    assert await stop_task is RetainedChatRunOutcome.COMPLETED
    assert (
        await _bytes(admitted.reader)
        == (encode_ui_sse_chunk(chunk) + encode_ui_done()).encode()
    )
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


async def test_thread_quiescence_cancels_preparation_and_fences_replacement() -> None:
    manager = RetainedChatRunManager(_PreparationAuthority())
    project_id = uuid4()
    prepared = _prepared(uuid4(), project_id=project_id)
    preparation_started = asyncio.Event()

    async def prepare(_session: AsyncSession) -> PreparedChatRun:
        preparation_started.set()
        await asyncio.Event().wait()
        return prepared

    async def stream(
        _prepared: PreparedChatRun,
    ) -> AsyncGenerator[StreamChunk, None]:
        yield StartChunk(messageId=str(uuid4()))

    admission = asyncio.create_task(
        manager.start(
            thread_id=prepared.thread_id,
            project_id=project_id,
            request_id="reservation",
            prepare=prepare,
            stream_factory=_managed_stream_factory(stream),
        )
    )
    await asyncio.wait_for(preparation_started.wait(), timeout=1)

    async with manager.quiesce_thread(
        thread_id=prepared.thread_id,
        project_id=project_id,
    ):
        assert not await manager.is_thread_active(prepared.thread_id)
        with pytest.raises(ChatRunCapacityError, match="fenced"):
            await _start(
                manager,
                _prepared(prepared.thread_id, project_id=project_id),
                stream,
            )

    with pytest.raises(asyncio.CancelledError):
        await admission
    replacement = await _start(
        manager,
        _prepared(prepared.thread_id, project_id=project_id),
        stream,
    )
    await _bytes(replacement.reader)
    await manager.shutdown()


async def test_immediate_thread_quiescence_settles_prestart_cancellation() -> None:
    manager = RetainedChatRunManager(_PreparationAuthority())
    project_id = uuid4()
    prepared = _prepared(uuid4(), project_id=project_id)
    producer_entered = False

    async def stream(
        _prepared: PreparedChatRun,
    ) -> AsyncGenerator[StreamChunk, None]:
        nonlocal producer_entered
        producer_entered = True
        yield StartChunk(messageId=str(uuid4()))

    admission = await _start(manager, prepared, stream)

    # Do not yield to or read from the newly published producer before fencing it.
    async with manager.quiesce_thread(
        thread_id=prepared.thread_id,
        project_id=project_id,
    ):
        assert not producer_entered
        assert not await manager.is_thread_active(prepared.thread_id)
        await manager.remove_thread_lifecycle((prepared.thread_id,))

    assert await _bytes(admission.reader) == b""
    await manager.shutdown()


async def test_project_quiescence_settles_only_owned_runs_and_forgets_lifecycle() -> (
    None
):
    manager = RetainedChatRunManager(_PreparationAuthority())
    project_id = uuid4()
    other_project_id = uuid4()
    release_other = asyncio.Event()

    async def blocked(prepared: PreparedChatRun) -> AsyncGenerator[StreamChunk, None]:
        yield StartChunk(messageId=str(uuid4()))
        if prepared.context.project_id == other_project_id:
            await release_other.wait()
        else:
            await asyncio.Event().wait()

    owned = [
        _prepared(uuid4(), project_id=project_id),
        _prepared(uuid4(), project_id=project_id),
    ]
    unrelated = _prepared(uuid4(), project_id=other_project_id)
    owned_admissions = [await _start(manager, prepared, blocked) for prepared in owned]
    unrelated_admission = await _start(manager, unrelated, blocked)
    for admission in (*owned_admissions, unrelated_admission):
        assert await anext(admission.reader)

    async with manager.quiesce_project(project_id):
        for prepared in owned:
            assert not await manager.is_thread_active(prepared.thread_id)
        assert await manager.is_thread_active(unrelated.thread_id)
        with pytest.raises(ChatRunCapacityError, match="fenced"):
            await _start(manager, _prepared(uuid4(), project_id=project_id), blocked)
        await manager.remove_thread_lifecycle(
            tuple(prepared.thread_id for prepared in owned)
        )

    for admission in owned_admissions:
        assert await _bytes(admission.reader) == b""
    release_other.set()
    await _bytes(unrelated_admission.reader)
    await manager.shutdown()


async def test_fork_fence_rejects_active_source_and_blocks_new_admission() -> None:
    manager = RetainedChatRunManager(_PreparationAuthority())
    project_id = uuid4()
    prepared = _prepared(uuid4(), project_id=project_id)
    release = asyncio.Event()

    async def blocked(_prepared: PreparedChatRun) -> AsyncGenerator[StreamChunk, None]:
        yield StartChunk(messageId=str(uuid4()))
        await release.wait()

    admission = await _start(manager, prepared, blocked)
    assert await anext(admission.reader)
    with pytest.raises(ChatRunActiveError):
        async with manager.fence_fork_source(
            thread_id=prepared.thread_id,
            project_id=project_id,
        ):
            pytest.fail("active source entered its fork fence")

    release.set()
    await _bytes(admission.reader)
    async with manager.fence_fork_source(
        thread_id=prepared.thread_id,
        project_id=project_id,
    ):
        with pytest.raises(ChatRunCapacityError, match="fenced"):
            await _start(
                manager,
                _prepared(prepared.thread_id, project_id=project_id),
                blocked,
            )
    await manager.shutdown()


async def test_quiescence_timeout_leaves_stubborn_producer_indexed(
    retained_caplog: pytest.LogCaptureFixture,
) -> None:
    caplog = retained_caplog
    project_id = uuid4()
    manager = RetainedChatRunManager(
        _PreparationAuthority(),
        limits=RetainedChatRunLimits(quiescence_timeout_seconds=0.01),
    )
    prepared = _prepared(uuid4(), project_id=project_id)
    release = asyncio.Event()

    async def stubborn(_prepared: PreparedChatRun) -> AsyncGenerator[StreamChunk, None]:
        yield StartChunk(messageId=str(uuid4()))
        while not release.is_set():
            try:
                await release.wait()
            except asyncio.CancelledError:
                asyncio.current_task().uncancel()

    admission = await _start(manager, prepared, stubborn)
    assert await anext(admission.reader)
    with pytest.raises(ChatRunQuiescenceError):
        async with manager.quiesce_thread(
            thread_id=prepared.thread_id,
            project_id=project_id,
        ):
            pytest.fail("timed-out producer entered destructive mutation")
    assert await manager.is_thread_active(prepared.thread_id)
    timeout_record = next(
        record
        for record in caplog.records
        if getattr(record, "chat_lifecycle_event", None) == "quiescence_timeout"
    )
    assert timeout_record.timeout_kind == "destructive_deletion"
    assert timeout_record.pending_count == 1
    assert timeout_record.active_producer_count == 1
    assert timeout_record.project_id == project_id
    assert timeout_record.thread_id == prepared.thread_id

    release.set()
    await _bytes(admission.reader)
    await manager.shutdown()


async def test_stop_delete_race_shares_settlement_and_stale_stop_spares_replacement() -> (
    None
):
    manager = RetainedChatRunManager(_PreparationAuthority())
    project_id = uuid4()
    prepared = _prepared(uuid4(), project_id=project_id)

    async def blocked(_prepared: PreparedChatRun) -> AsyncGenerator[StreamChunk, None]:
        yield StartChunk(messageId=str(uuid4()))
        await asyncio.Event().wait()

    admission = await _start(manager, prepared, blocked)
    assert await anext(admission.reader)

    stop = asyncio.create_task(
        manager.cancel(
            thread_id=prepared.thread_id,
            stream_id=admission.stream_id,
        )
    )

    async def delete() -> None:
        async with manager.quiesce_thread(
            thread_id=prepared.thread_id,
            project_id=project_id,
        ):
            await manager.remove_thread_lifecycle((prepared.thread_id,))

    deletion = asyncio.create_task(delete())
    outcome, _ = await asyncio.gather(stop, deletion)
    assert outcome is RetainedChatRunOutcome.CANCELLED
    assert await _bytes(admission.reader) == b""

    release_replacement = asyncio.Event()

    async def replacement_stream(
        _prepared: PreparedChatRun,
    ) -> AsyncGenerator[StreamChunk, None]:
        yield StartChunk(messageId=str(uuid4()))
        await release_replacement.wait()

    replacement = await _start(
        manager,
        _prepared(prepared.thread_id, project_id=project_id),
        replacement_stream,
    )
    assert await anext(replacement.reader)
    assert (
        await manager.cancel(
            thread_id=prepared.thread_id,
            stream_id=admission.stream_id,
        )
        is None
    )
    assert await manager.is_thread_active(prepared.thread_id)
    release_replacement.set()
    await _bytes(replacement.reader)
    await manager.shutdown()


async def test_preparation_failure_releases_reservation_without_starting_task() -> None:
    manager = RetainedChatRunManager(_PreparationAuthority())
    thread_id = uuid4()
    execution_count = 0

    async def reject(_session: AsyncSession) -> PreparedChatRun:
        raise RuntimeError("preparation failed")

    async def stream(
        _prepared: PreparedChatRun,
    ) -> AsyncGenerator[StreamChunk, None]:
        nonlocal execution_count
        execution_count += 1
        yield StartChunk(messageId=str(uuid4()))

    with pytest.raises(RuntimeError, match="preparation failed"):
        await manager.start(
            thread_id=thread_id,
            project_id=uuid4(),
            request_id=f"req-{thread_id}",
            prepare=reject,
            stream_factory=_managed_stream_factory(stream),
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
    first_run = manager._runs_by_stream[first.stream_id]
    with pytest.raises(ChatRunCapacityError):
        await _start(manager, _prepared(uuid4()), oversized)
    # Capacity rejection happens before preparation.
    assert authority.calls == 1
    assert (
        await asyncio.wait_for(first_run.settled, timeout=1)
        is RetainedChatRunOutcome.FAILED
    )
    assert first_run.chunks == [failure_contract]
    assert first_run.byte_count == len(failure_contract)
    assert manager._retained_bytes == len(failure_contract)
    assert manager._reserved_terminal_bytes == 0
    assert await _bytes(first.reader) == failure_contract
    assert manager._retained_bytes == 0
    assert not await manager.is_thread_active(first_prepared.thread_id)
    await manager.shutdown()


async def test_terminal_pruning_never_removes_active_stream(
    retained_caplog: pytest.LogCaptureFixture,
) -> None:
    caplog = retained_caplog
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
    prune_record = next(
        record
        for record in caplog.records
        if getattr(record, "chat_lifecycle_event", None) == "pruned"
    )
    assert prune_record.prune_reason == "ttl"
    assert prune_record.retained_stream_count == 0
    assert prune_record.retained_bytes > 0
    detached_records = [
        record
        for record in caplog.records
        if getattr(record, "chat_lifecycle_event", None) == "consumer_detached"
    ]
    assert detached_records[-1].retained_bytes == 0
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
    assert timeout_record.active_producer_count == 1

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
