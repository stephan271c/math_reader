from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, Iterator
from contextlib import contextmanager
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
from app.chat.runs.execution import (
    RetainedChatRunExecution,
    RetainedChatRunOutcome,
)
from app.chat.runs.retained import (
    RetainedChatRunCursorError,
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

    async def prepare_stream(self, *, thread_id, prepare):
        self.calls += 1
        prepared = await prepare(cast(AsyncSession, object()))
        if prepared.thread_id != thread_id:
            raise RuntimeError("test preparation changed thread")
        return prepared


class _ThrowingFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        del record
        raise RuntimeError("retained lifecycle formatting unavailable")


class _ThrowingRetainedLogHandler(logging.Handler):
    def __init__(
        self,
        *,
        lifecycle_events: set[str] | None = None,
        message_prefix: str | None = None,
        fail_during_format: bool = False,
    ) -> None:
        super().__init__()
        self._lifecycle_events = lifecycle_events
        self._message_prefix = message_prefix
        self._fail_during_format = fail_during_format
        if fail_during_format:
            self.setFormatter(_ThrowingFormatter())

    def emit(self, record: logging.LogRecord) -> None:
        event = getattr(record, "chat_lifecycle_event", None)
        if self._lifecycle_events is not None and event not in self._lifecycle_events:
            return
        if self._message_prefix is not None and not record.getMessage().startswith(
            self._message_prefix
        ):
            return
        if self._fail_during_format:
            self.format(record)
        raise RuntimeError("retained lifecycle emission unavailable")


@contextmanager
def _throwing_retained_log_sink(
    handler: logging.Handler,
) -> Iterator[None]:
    original_level = retained_module.logger.level
    retained_module.logger.setLevel(logging.INFO)
    retained_module.logger.addHandler(handler)
    try:
        yield
    finally:
        retained_module.logger.removeHandler(handler)
        retained_module.logger.setLevel(original_level)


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


def test_execution_delivery_terminal_is_first_wins() -> None:
    execution = RetainedChatRunExecution()

    failure = execution.select_delivery_failure("BufferFailure")
    execution.record_durable_commit_success()

    assert execution.select_delivery_cancellation("CancelledError") is failure
    assert execution.select_delivery_failure("LaterFailure") is failure
    assert execution.select_delivery_completion() is failure
    assert failure.outcome is RetainedChatRunOutcome.FAILED
    assert failure.error_type == "BufferFailure"


def test_execution_cancellation_after_commit_selects_completion() -> None:
    execution = RetainedChatRunExecution()
    execution.record_durable_commit_success()

    terminal = execution.select_delivery_cancellation("CancelledError")

    assert terminal.outcome is RetainedChatRunOutcome.COMPLETED
    assert terminal.error_type is None


def _prepared(
    thread_id: UUID,
    *,
    project_id: UUID | None = None,
) -> PreparedChatRun:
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


async def test_cancelled_start_releases_gated_preparation_for_replacement() -> None:
    manager = RetainedChatRunManager(
        _PreparationAuthority(),
        limits=RetainedChatRunLimits(max_active_runs=1),
    )
    prepared = _prepared(uuid4())
    preparation_started = asyncio.Event()

    async def gated_prepare(_session: AsyncSession) -> PreparedChatRun:
        preparation_started.set()
        await asyncio.Event().wait()
        return prepared

    async def stream(
        _prepared: PreparedChatRun,
    ) -> AsyncGenerator[StreamChunk, None]:
        yield StartChunk(messageId=str(uuid4()))

    initiating_start = asyncio.create_task(
        manager.start(
            thread_id=prepared.thread_id,
            project_id=prepared.context.project_id,
            request_id="cancelled-initiator",
            prepare=gated_prepare,
            stream_factory=_managed_stream_factory(stream),
        )
    )
    await asyncio.wait_for(preparation_started.wait(), timeout=1)
    assert await manager.is_thread_active(prepared.thread_id)

    initiating_start.cancel()
    with pytest.raises(asyncio.CancelledError):
        await initiating_start

    assert not await manager.is_thread_active(prepared.thread_id)
    replacement = await _start(manager, prepared, stream)
    assert (await _bytes(replacement.reader)).endswith(encode_ui_done().encode())
    await manager.shutdown()


async def test_stop_rejects_preparer_that_swallows_lifecycle_cancellation() -> None:
    manager = RetainedChatRunManager(_PreparationAuthority())
    prepared = _prepared(uuid4())
    preparation_started = asyncio.Event()
    cancellation_swallowed = asyncio.Event()
    provider_entered = False

    async def cancellation_resistant_prepare(
        _session: AsyncSession,
    ) -> PreparedChatRun:
        preparation_started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancellation_swallowed.set()
        return prepared

    async def stream(
        _prepared: PreparedChatRun,
    ) -> AsyncGenerator[StreamChunk, None]:
        nonlocal provider_entered
        provider_entered = True
        yield StartChunk(messageId=str(uuid4()))

    initiating_start = asyncio.create_task(
        manager.start(
            thread_id=prepared.thread_id,
            project_id=prepared.context.project_id,
            request_id="swallowed-preparation-cancellation",
            prepare=cancellation_resistant_prepare,
            stream_factory=_managed_stream_factory(stream),
        )
    )
    await asyncio.wait_for(preparation_started.wait(), timeout=1)

    assert (
        await manager.cancel_active(thread_id=prepared.thread_id)
        is RetainedChatRunOutcome.CANCELLED
    )
    await asyncio.wait_for(cancellation_swallowed.wait(), timeout=1)
    with pytest.raises(asyncio.CancelledError):
        await initiating_start
    assert not provider_entered
    assert not await manager.is_thread_active(prepared.thread_id)
    await manager.shutdown()


async def test_active_replay_unindexes_at_settlement_and_readers_own_tail() -> None:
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
        cursor=0,
    )
    slow = await manager.resume(
        thread_id=prepared.thread_id,
        stream_id=admitted.stream_id,
        cursor=0,
    )
    assert fast is not None
    assert slow is not None
    assert await anext(fast) == first_bytes

    release.set()
    fast_tail = await _bytes(fast)
    await asyncio.wait_for(producer_finished.wait(), timeout=1)
    # The untouched reader cannot backpressure producer settlement.
    assert not await manager.is_thread_active(prepared.thread_id)
    assert (
        await manager.resume(
            thread_id=prepared.thread_id,
            stream_id=admitted.stream_id,
            cursor=0,
        )
        is None
    )

    expected = (
        encode_ui_sse_chunk(first_chunk)
        + encode_ui_sse_chunk(second_chunk)
        + encode_ui_done()
    ).encode()
    assert first_bytes + fast_tail == expected
    slow_bytes = await _bytes(slow)
    assert slow_bytes == expected
    await manager.shutdown()


async def test_settled_capability_cannot_attach_to_replacement_run() -> None:
    manager = RetainedChatRunManager(_PreparationAuthority())
    prepared = _prepared(uuid4())

    async def settled_stream(
        _prepared: PreparedChatRun,
    ) -> AsyncGenerator[StreamChunk, None]:
        yield StartChunk(messageId=str(uuid4()))

    first = await _start(manager, prepared, settled_stream)
    await _bytes(first.reader)
    assert not await manager.is_thread_active(prepared.thread_id)

    release_replacement = asyncio.Event()
    replacement_chunk = StartChunk(messageId=str(uuid4()))

    async def replacement_stream(
        _prepared: PreparedChatRun,
    ) -> AsyncGenerator[StreamChunk, None]:
        yield replacement_chunk
        await release_replacement.wait()

    replacement = await _start(manager, prepared, replacement_stream)
    assert (
        await manager.resume(
            thread_id=prepared.thread_id,
            stream_id=first.stream_id,
            cursor=0,
        )
        is None
    )

    replacement_reader = await manager.resume(
        thread_id=prepared.thread_id,
        stream_id=replacement.stream_id,
        cursor=0,
    )
    assert replacement_reader is not None
    assert (
        await anext(replacement_reader)
        == encode_ui_sse_chunk(replacement_chunk).encode()
    )

    release_replacement.set()
    await _bytes(replacement.reader)
    await _bytes(replacement_reader)
    await manager.shutdown()


async def test_resume_cursor_transfers_only_the_event_aligned_suffix() -> None:
    manager = RetainedChatRunManager(_PreparationAuthority())
    prepared = _prepared(uuid4())
    release = asyncio.Event()
    first_two_buffered = asyncio.Event()

    first_chunk = StartChunk(messageId=str(uuid4()))
    second_chunk = TextDeltaChunk(id="text-1", delta="middle")
    third_chunk = TextDeltaChunk(id="text-1", delta="tail")
    first_bytes = encode_ui_sse_chunk(first_chunk).encode()
    second_bytes = encode_ui_sse_chunk(second_chunk).encode()
    third_bytes = encode_ui_sse_chunk(third_chunk).encode()

    async def stream(
        _prepared: PreparedChatRun,
    ) -> AsyncGenerator[StreamChunk, None]:
        yield first_chunk
        yield second_chunk
        first_two_buffered.set()
        await release.wait()
        yield third_chunk

    admitted = await _start(manager, prepared, stream)
    assert await anext(admitted.reader) == first_bytes
    await asyncio.wait_for(first_two_buffered.wait(), timeout=1)
    await admitted.reader.aclose()

    from_zero = await manager.resume(
        thread_id=prepared.thread_id,
        stream_id=admitted.stream_id,
        cursor=0,
    )
    from_middle = await manager.resume(
        thread_id=prepared.thread_id,
        stream_id=admitted.stream_id,
        cursor=len(first_bytes),
    )
    from_current_end = await manager.resume(
        thread_id=prepared.thread_id,
        stream_id=admitted.stream_id,
        cursor=len(first_bytes) + len(second_bytes),
    )
    assert from_zero is not None
    assert from_middle is not None
    assert from_current_end is not None

    exact_end_next = asyncio.create_task(anext(from_current_end))
    await asyncio.sleep(0)
    assert not exact_end_next.done()

    release.set()
    assert await exact_end_next == third_bytes
    done_bytes = encode_ui_done().encode()
    assert await _bytes(from_current_end) == done_bytes
    assert await _bytes(from_middle) == second_bytes + third_bytes + done_bytes
    assert (
        await _bytes(from_zero) == first_bytes + second_bytes + third_bytes + done_bytes
    )
    await manager.shutdown()


async def test_resume_rejects_active_stream_owned_by_another_thread() -> None:
    manager = RetainedChatRunManager(_PreparationAuthority())
    prepared = _prepared(uuid4())
    release = asyncio.Event()
    started = StartChunk(messageId=str(uuid4()))

    async def stream(
        _prepared: PreparedChatRun,
    ) -> AsyncGenerator[StreamChunk, None]:
        yield started
        await release.wait()

    admitted = await _start(manager, prepared, stream)
    assert await anext(admitted.reader) == encode_ui_sse_chunk(started).encode()
    await admitted.reader.aclose()

    assert (
        await manager.resume(
            thread_id=uuid4(),
            stream_id=admitted.stream_id,
            cursor=0,
        )
        is None
    )
    canonical_reader = await manager.resume(
        thread_id=prepared.thread_id,
        stream_id=admitted.stream_id,
        cursor=0,
    )
    assert canonical_reader is not None

    release.set()
    assert (await _bytes(canonical_reader)).endswith(encode_ui_done().encode())
    await manager.shutdown()


@pytest.mark.parametrize(
    "cursor_factory",
    [
        lambda end: end + 1,
        lambda _end: 1,
    ],
)
async def test_resume_rejects_invalid_cursor_without_attaching_reader(
    cursor_factory,
) -> None:
    manager = RetainedChatRunManager(_PreparationAuthority())
    prepared = _prepared(uuid4())
    release = asyncio.Event()
    first_chunk = StartChunk(messageId=str(uuid4()))
    first_bytes = encode_ui_sse_chunk(first_chunk).encode()

    async def stream(
        _prepared: PreparedChatRun,
    ) -> AsyncGenerator[StreamChunk, None]:
        yield first_chunk
        await release.wait()

    admitted = await _start(manager, prepared, stream)
    assert await anext(admitted.reader) == first_bytes
    await admitted.reader.aclose()
    run = manager._active_runs_by_stream[admitted.stream_id]
    assert run.reader_count == 0

    cursor = cursor_factory(len(first_bytes))
    with pytest.raises(RetainedChatRunCursorError):
        await manager.resume(
            thread_id=prepared.thread_id,
            stream_id=admitted.stream_id,
            cursor=cursor,
        )

    assert run.reader_count == 0

    exact_end = await manager.resume(
        thread_id=prepared.thread_id,
        stream_id=admitted.stream_id,
        cursor=len(first_bytes),
    )
    assert exact_end is not None
    release.set()
    assert await _bytes(exact_end) == encode_ui_done().encode()
    await manager.shutdown()


async def test_observation_generation_reports_current_manager_ownership() -> None:
    manager = RetainedChatRunManager(_PreparationAuthority())
    prepared = _prepared(uuid4())
    release = asyncio.Event()
    generation, running = await manager.observation_sample(prepared.thread_id)
    assert generation == 0
    assert not running

    async def blocked(_prepared: PreparedChatRun) -> AsyncGenerator[StreamChunk, None]:
        yield StartChunk(messageId=str(uuid4()))
        await release.wait()

    admitted = await _start(manager, prepared, blocked)
    await manager.wait_for_observation_change(prepared.thread_id, generation)
    started_generation, running = await manager.observation_sample(prepared.thread_id)
    assert started_generation == 2
    assert running

    release.set()
    await _bytes(admitted.reader)
    await manager.wait_for_observation_change(
        prepared.thread_id,
        started_generation,
    )
    settled_generation, running = await manager.observation_sample(prepared.thread_id)
    assert settled_generation == 3
    assert not running
    await manager.shutdown()


async def test_slow_observation_wait_coalesces_to_latest_generation() -> None:
    manager = RetainedChatRunManager(_PreparationAuthority())
    prepared = _prepared(uuid4())
    release = asyncio.Event()
    sampled_generation, running = await manager.observation_sample(prepared.thread_id)
    assert sampled_generation == 0
    assert not running

    async def blocked(_prepared: PreparedChatRun) -> AsyncGenerator[StreamChunk, None]:
        yield StartChunk(messageId=str(uuid4()))
        await release.wait()

    admitted = await _start(manager, prepared, blocked)
    assert await manager.is_thread_active(prepared.thread_id)

    release.set()
    body = await _bytes(admitted.reader)
    assert body.endswith(encode_ui_done().encode())
    await manager.wait_for_observation_change(
        prepared.thread_id,
        sampled_generation,
    )
    latest_generation, running = await manager.observation_sample(prepared.thread_id)
    assert latest_generation == 3
    assert not running
    assert not await manager.is_thread_active(prepared.thread_id)
    await manager.shutdown()


async def test_observation_disconnect_does_not_cancel_producer() -> None:
    manager = RetainedChatRunManager(_PreparationAuthority())
    prepared = _prepared(uuid4())
    release = asyncio.Event()

    async def blocked(_prepared: PreparedChatRun) -> AsyncGenerator[StreamChunk, None]:
        yield StartChunk(messageId=str(uuid4()))
        await release.wait()

    admitted = await _start(manager, prepared, blocked)
    generation, running = await manager.observation_sample(prepared.thread_id)
    assert running
    waiter = asyncio.create_task(
        manager.wait_for_observation_change(prepared.thread_id, generation)
    )
    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter
    await admitted.reader.aclose()
    assert await manager.is_thread_active(prepared.thread_id)

    release.set()
    while await manager.is_thread_active(prepared.thread_id):
        await asyncio.sleep(0)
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
        cursor=0,
        request_id="req-resume",
    )
    assert resumed is not None
    release.set()
    await _bytes(resumed)
    assert (
        await manager.resume(
            thread_id=prepared.thread_id,
            stream_id=admitted.stream_id,
            cursor=0,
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
    assert admitted_record.active_lifecycle_count == 1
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
    assert settled_record.active_lifecycle_count == 0
    assert records["resume_missed"].request_id == "req-miss"
    assert getattr(records["resume_missed"], "parent_request_id", None) is None
    assert getattr(records["resume_missed"], "project_id", None) is None
    assert records["resume_missed"].resume_miss_reason == "inactive"
    rendered_records = "\n".join(
        f"{record.getMessage()} {vars(record)!r}" for record in caplog.records
    )
    for marker in sensitive_markers:
        assert marker not in rendered_records
    await manager.shutdown()


@pytest.mark.parametrize(
    ("event", "fail_during_format"),
    (("admitted", True), ("settled", False)),
)
async def test_lifecycle_sink_failure_preserves_admission_and_completion(
    event: str,
    fail_during_format: bool,
) -> None:
    manager = RetainedChatRunManager(_PreparationAuthority())
    prepared = _prepared(uuid4())
    provider_ran = asyncio.Event()
    chunk = TextDeltaChunk(id="text", delta="complete")

    async def completed(
        _prepared: PreparedChatRun,
    ) -> AsyncGenerator[StreamChunk, None]:
        provider_ran.set()
        yield chunk

    handler = _ThrowingRetainedLogHandler(
        lifecycle_events={event},
        fail_during_format=fail_during_format,
    )
    with _throwing_retained_log_sink(handler):
        admitted = await _start(manager, prepared, completed)
        run = admitted.reader._run
        body = await _bytes(admitted.reader)

    assert provider_ran.is_set()
    assert body == (encode_ui_sse_chunk(chunk) + encode_ui_done()).encode()
    assert run.terminal_outcome is RetainedChatRunOutcome.COMPLETED
    assert run.reader_count == 0
    assert run.replay.byte_count == 0
    assert not await manager.is_thread_active(prepared.thread_id)
    await manager.shutdown()


async def test_lifecycle_sink_failure_preserves_resume_stop_and_reader_accounting() -> (
    None
):
    manager = RetainedChatRunManager(_PreparationAuthority())
    prepared = _prepared(uuid4())
    blocked = asyncio.Event()
    chunk = StartChunk(messageId=str(uuid4()))
    encoded_chunk = encode_ui_sse_chunk(chunk).encode()

    async def stream(
        _prepared: PreparedChatRun,
    ) -> AsyncGenerator[StreamChunk, None]:
        yield chunk
        await blocked.wait()

    handler = _ThrowingRetainedLogHandler(
        lifecycle_events={
            "admitted",
            "consumer_detached",
            "resume_attached",
            "stop_requested",
            "settled",
            "stop_settled",
        }
    )
    with _throwing_retained_log_sink(handler):
        admitted = await _start(manager, prepared, stream)
        run = admitted.reader._run
        assert await anext(admitted.reader) == encoded_chunk
        await admitted.reader.aclose()
        assert run.reader_count == 0

        resumed = await manager.resume(
            thread_id=prepared.thread_id,
            stream_id=admitted.stream_id,
            cursor=0,
            request_id="throwing-resume-log",
        )
        assert resumed is not None
        assert run.reader_count == 1
        assert (
            await manager.cancel_active(
                thread_id=prepared.thread_id,
                request_id="throwing-stop-log",
            )
            is RetainedChatRunOutcome.CANCELLED
        )
        assert await _bytes(resumed) == encoded_chunk

    assert run.reader_count == 0
    assert run.replay.byte_count == 0
    assert not await manager.is_thread_active(prepared.thread_id)
    blocked.set()
    await manager.shutdown()


@pytest.mark.parametrize(
    "failure", (RuntimeError("diagnostic sentinel"), RuntimeError())
)
async def test_lifecycle_failure_logs_safe_error_code_and_correlation(
    failure: RuntimeError,
    retained_caplog: pytest.LogCaptureFixture,
) -> None:
    manager = RetainedChatRunManager(_PreparationAuthority())
    prepared = _prepared(uuid4())

    async def failed(
        _prepared: PreparedChatRun,
    ) -> AsyncGenerator[StreamChunk, None]:
        if False:
            yield StartChunk(messageId=str(uuid4()))
        raise failure

    admitted = await _start(manager, prepared, failed)
    body = await _bytes(admitted.reader)

    assert (
        body
        == (
            encode_ui_sse_chunk(ErrorChunk(errorText="The assistant response failed."))
            + encode_ui_done()
        ).encode()
    )
    failure_record = next(
        record
        for record in retained_caplog.records
        if record.getMessage().startswith("Retained chat lifecycle failed.")
    )
    failure_records = {
        id(record)
        for record in retained_caplog.records
        if record.getMessage().startswith("Retained chat lifecycle failed.")
    }
    assert len(failure_records) == 1
    assert failure_record.exc_info is not None
    assert failure_record.exc_info[1] is failure
    rendered = retained_caplog.text
    assert "Traceback" in rendered
    assert "error_type=RuntimeError" in rendered
    assert "failure_stage=retained_producer" in rendered
    assert "failure_code=unexpected_exception" in rendered
    assert f"thread_id={prepared.thread_id}" in rendered
    assert f"project_id={prepared.context.project_id}" in rendered
    assert f"stream_id={admitted.stream_id}" in rendered
    assert f"producer_request_id=req-{prepared.thread_id}" in rendered
    assert "diagnostic sentinel" not in failure_record.getMessage()
    await manager.shutdown()


async def test_lifecycle_failure_settles_when_failure_logger_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager = RetainedChatRunManager(_PreparationAuthority())
    prepared = _prepared(uuid4())
    producer_error = RuntimeError("private provider detail")

    async def failed(
        _prepared: PreparedChatRun,
    ) -> AsyncGenerator[StreamChunk, None]:
        if False:
            yield StartChunk(messageId=str(uuid4()))
        raise producer_error

    def fail_retained_log(message: str, *_args: object, **_kwargs: object) -> None:
        if message.startswith("%s thread_id="):
            raise RuntimeError("logging unavailable")

    monkeypatch.setattr(retained_module.logger, "error", fail_retained_log)

    admitted = await _start(manager, prepared, failed)
    run = admitted.reader._run
    body = await _bytes(admitted.reader)

    assert (
        body
        == (
            encode_ui_sse_chunk(ErrorChunk(errorText="The assistant response failed."))
            + encode_ui_done()
        ).encode()
    )
    failure = run.execution.failure
    assert failure is not None
    assert failure.exception is producer_error
    assert failure.failure_stage == "retained_producer"
    assert failure.failure_code == "unexpected_exception"
    assert not await manager.is_thread_active(prepared.thread_id)
    assert (
        await manager.resume(
            thread_id=prepared.thread_id,
            stream_id=admitted.stream_id,
            cursor=0,
        )
        is None
    )
    await manager.shutdown()


async def test_producer_cleanup_error_and_sink_failure_preserve_producer_exception() -> (
    None
):
    manager = RetainedChatRunManager(_PreparationAuthority())
    prepared = _prepared(uuid4())
    producer_error = RuntimeError("provider failed")

    class BrokenStream:
        def __aiter__(self) -> BrokenStream:
            return self

        async def __anext__(self) -> StreamChunk:
            raise producer_error

        async def aclose(self) -> None:
            raise RuntimeError("producer cleanup failed")

    def failed_stream(_prepared: PreparedChatRun) -> BrokenStream:
        return BrokenStream()

    handler = _ThrowingRetainedLogHandler(
        message_prefix="Retained chat producer stream cleanup failed."
    )
    with _throwing_retained_log_sink(handler):
        admitted = await _start(manager, prepared, failed_stream)
        run = admitted.reader._run
        body = await _bytes(admitted.reader)

    assert (
        body
        == (
            encode_ui_sse_chunk(ErrorChunk(errorText="The assistant response failed."))
            + encode_ui_done()
        ).encode()
    )
    failure = run.execution.failure
    assert failure is not None
    assert failure.exception is producer_error
    assert failure.failure_stage == "retained_producer"
    assert not await manager.is_thread_active(prepared.thread_id)
    await manager.shutdown()


async def test_producer_cleanup_error_and_sink_failure_preserve_completion() -> None:
    manager = RetainedChatRunManager(_PreparationAuthority())
    prepared = _prepared(uuid4())
    chunk = TextDeltaChunk(id="text", delta="complete")

    class CompletedStream:
        def __init__(self) -> None:
            self._chunk: StreamChunk | None = chunk

        def __aiter__(self) -> CompletedStream:
            return self

        async def __anext__(self) -> StreamChunk:
            if self._chunk is None:
                raise StopAsyncIteration
            next_chunk = self._chunk
            self._chunk = None
            return next_chunk

        async def aclose(self) -> None:
            raise RuntimeError("producer cleanup failed")

    def completed_stream(_prepared: PreparedChatRun) -> CompletedStream:
        return CompletedStream()

    handler = _ThrowingRetainedLogHandler(
        message_prefix="Retained chat producer stream cleanup failed."
    )
    with _throwing_retained_log_sink(handler):
        admitted = await _start(manager, prepared, completed_stream)
        body = await _bytes(admitted.reader)

    assert body == (encode_ui_sse_chunk(chunk) + encode_ui_done()).encode()
    assert admitted.reader._run.terminal_outcome is RetainedChatRunOutcome.COMPLETED
    assert not await manager.is_thread_active(prepared.thread_id)
    await manager.shutdown()


async def test_producer_cleanup_cancellation_and_sink_failure_preserve_stop() -> None:
    manager = RetainedChatRunManager(_PreparationAuthority())
    prepared = _prepared(uuid4())
    producer_entered = asyncio.Event()

    class BlockingStream:
        def __aiter__(self) -> BlockingStream:
            return self

        async def __anext__(self) -> StreamChunk:
            producer_entered.set()
            await asyncio.Event().wait()
            raise StopAsyncIteration

        async def aclose(self) -> None:
            raise asyncio.CancelledError("producer cleanup cancelled")

    def blocked_stream(_prepared: PreparedChatRun) -> BlockingStream:
        return BlockingStream()

    handler = _ThrowingRetainedLogHandler(
        message_prefix="Retained chat producer cleanup was cancelled"
    )
    with _throwing_retained_log_sink(handler):
        admitted = await _start(manager, prepared, blocked_stream)
        await asyncio.wait_for(producer_entered.wait(), timeout=1)
        outcome = await manager.cancel_active(thread_id=prepared.thread_id)
        body = await _bytes(admitted.reader)

    assert outcome is RetainedChatRunOutcome.CANCELLED
    assert body == b""
    assert not await manager.is_thread_active(prepared.thread_id)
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
        await manager.cancel_active(
            thread_id=prepared.thread_id,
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
    assert {record.active_lifecycle_count for record in settled} == {0}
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
        cursor=0,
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
        await manager.cancel_active(
            thread_id=complete_prepared.thread_id,
        )
        is None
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
        cursor=0,
    )
    assert attached is not None
    outcome = await manager.cancel_active(
        thread_id=cancelled_prepared.thread_id,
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

    def fail_settlement_log(message: str, *_args: object, **_kwargs: object) -> None:
        if message.startswith("%s thread_id="):
            raise RuntimeError("logging unavailable")

    monkeypatch.setattr(retained_module.logger, "error", fail_settlement_log)

    async def completed(
        _prepared: PreparedChatRun,
    ) -> AsyncGenerator[StreamChunk, None]:
        yield TextDeltaChunk(id="text", delta="complete before settlement")

    admitted = await _start(manager, prepared, completed)
    reader_task = asyncio.create_task(_bytes(admitted.reader))
    await asyncio.wait_for(settlement_entered.wait(), timeout=1)
    stop_task = asyncio.create_task(
        manager.cancel_active(
            thread_id=prepared.thread_id,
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
    failure = admitted.reader._run.execution.failure
    assert failure is not None
    assert failure.exception is settlement_error
    assert failure.failure_stage == "retained_settlement"
    assert failure.failure_code == "retained_settlement_failed"
    await admitted.reader.aclose()
    with pytest.raises(RuntimeError, match="settlement invariant") as stop_failure:
        await asyncio.wait_for(stop_task, timeout=1)
    assert stop_failure.value is settlement_error

    assert await manager.is_thread_active(prepared.thread_id)
    with pytest.raises(ChatRunActiveError):
        await _start(manager, _prepared(prepared.thread_id), completed)
    with pytest.raises(RuntimeError, match="settlement invariant"):
        await asyncio.wait_for(
            manager.cancel_active(
                thread_id=prepared.thread_id,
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
        await manager.cancel_active(
            thread_id=prepared.thread_id,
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
        await manager.cancel_active(
            thread_id=prepared.thread_id,
        )
        is RetainedChatRunOutcome.CANCELLED
    )
    assert not producer_entered
    assert await _bytes(admitted.reader) == b""
    await manager.shutdown()


async def test_stop_after_commit_waits_for_failing_terminal_append(
    monkeypatch: pytest.MonkeyPatch,
    retained_caplog: pytest.LogCaptureFixture,
) -> None:
    failure_contract = (
        encode_ui_sse_chunk(ErrorChunk(errorText="The assistant response failed."))
        + encode_ui_done()
    ).encode()
    manager = RetainedChatRunManager(
        _PreparationAuthority(),
        limits=RetainedChatRunLimits(max_stream_bytes=len(failure_contract)),
    )
    prepared = _prepared(uuid4())
    append_entered = asyncio.Event()
    release_append = asyncio.Event()
    original_append = manager._append

    async def blocked_append(run: Any, chunk: bytes) -> None:
        append_entered.set()
        await release_append.wait()
        await original_append(run, chunk)

    monkeypatch.setattr(manager, "_append", blocked_append)

    chunk = TextDeltaChunk(id="text", delta="durable")

    async def committed(
        _prepared: PreparedChatRun,
        execution: RetainedChatRunExecution,
    ) -> AsyncGenerator[StreamChunk, None]:
        execution.record_durable_commit_success()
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
        manager.cancel_active(
            thread_id=prepared.thread_id,
        )
    )
    for _ in range(10):
        if any(
            getattr(record, "chat_lifecycle_event", None) == "stop_requested"
            for record in retained_caplog.records
        ):
            break
        await asyncio.sleep(0)
    else:
        pytest.fail("Stop did not reach the active post-commit run")
    assert not stop_task.done()

    release_append.set()
    assert await stop_task is RetainedChatRunOutcome.FAILED
    assert await _bytes(admitted.reader) == failure_contract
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


async def test_different_threads_prepare_and_generate_concurrently() -> None:
    manager = RetainedChatRunManager(_PreparationAuthority())
    prepared_runs = [_prepared(uuid4()), _prepared(uuid4())]
    preparing: set[UUID] = set()
    generating: set[UUID] = set()
    both_preparing = asyncio.Event()
    both_generating = asyncio.Event()
    release_preparation = asyncio.Event()
    release_generation = asyncio.Event()

    async def start_one(prepared: PreparedChatRun):
        async def prepare(_session: AsyncSession) -> PreparedChatRun:
            preparing.add(prepared.thread_id)
            if len(preparing) == 2:
                both_preparing.set()
            await release_preparation.wait()
            return prepared

        async def stream(
            _prepared: PreparedChatRun,
        ) -> AsyncGenerator[StreamChunk, None]:
            generating.add(prepared.thread_id)
            if len(generating) == 2:
                both_generating.set()
            yield StartChunk(messageId=str(uuid4()))
            await release_generation.wait()

        return await manager.start(
            thread_id=prepared.thread_id,
            project_id=prepared.context.project_id,
            request_id=f"concurrent-{prepared.thread_id}",
            prepare=prepare,
            stream_factory=_managed_stream_factory(stream),
        )

    starts = [asyncio.create_task(start_one(prepared)) for prepared in prepared_runs]
    await asyncio.wait_for(both_preparing.wait(), timeout=1)
    release_preparation.set()
    admissions = await asyncio.gather(*starts)
    await asyncio.wait_for(both_generating.wait(), timeout=1)
    release_generation.set()
    await asyncio.gather(*(_bytes(admission.reader) for admission in admissions))
    assert preparing == generating == {run.thread_id for run in prepared_runs}
    await manager.shutdown()


async def test_thread_quiescence_cancels_preparation_and_pauses_all_admission() -> None:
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

    unrelated_prepared = _prepared(uuid4(), project_id=uuid4())

    async def observe_deleted_thread(_session: AsyncSession) -> PreparedChatRun:
        raise RuntimeError("canonical thread was deleted")

    async with manager.quiesce_thread(
        thread_id=prepared.thread_id,
        project_id=project_id,
    ):
        assert not await manager.is_thread_active(prepared.thread_id)
        deleted_thread_task = asyncio.create_task(
            manager.start(
                thread_id=prepared.thread_id,
                project_id=project_id,
                request_id="post-delete-admission",
                prepare=observe_deleted_thread,
                stream_factory=_managed_stream_factory(stream),
            )
        )
        unrelated_task = asyncio.create_task(
            _start(manager, unrelated_prepared, stream)
        )
        await asyncio.sleep(0)
        assert not deleted_thread_task.done()
        assert not unrelated_task.done()

    with pytest.raises(asyncio.CancelledError):
        await admission
    with pytest.raises(RuntimeError, match="canonical thread was deleted"):
        await deleted_thread_task
    unrelated = await unrelated_task
    await _bytes(unrelated.reader)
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

    # Do not yield to or read from the newly published producer before quiescing it.
    async with manager.quiesce_thread(
        thread_id=prepared.thread_id,
        project_id=project_id,
    ):
        assert not producer_entered
        assert not await manager.is_thread_active(prepared.thread_id)

    assert await _bytes(admission.reader) == b""
    await manager.shutdown()


async def test_project_quiescence_settles_only_owned_runs() -> None:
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

    waiting_prepared = _prepared(uuid4(), project_id=other_project_id)
    async with manager.quiesce_project(project_id):
        for prepared in owned:
            assert not await manager.is_thread_active(prepared.thread_id)
        assert await manager.is_thread_active(unrelated.thread_id)
        waiting_task = asyncio.create_task(_start(manager, waiting_prepared, blocked))
        await asyncio.sleep(0)
        assert not waiting_task.done()

    for admission in owned_admissions:
        assert await _bytes(admission.reader) == b""
    waiting = await waiting_task
    assert await anext(waiting.reader)
    release_other.set()
    await asyncio.gather(
        _bytes(unrelated_admission.reader),
        _bytes(waiting.reader),
    )
    await manager.shutdown()


async def test_stable_fork_rejects_active_source_and_pauses_new_admission() -> None:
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
        async with manager.stable_fork_source(
            thread_id=prepared.thread_id,
        ):
            pytest.fail("active source entered stable Fork boundary")

    release.set()
    await _bytes(admission.reader)
    async with manager.stable_fork_source(
        thread_id=prepared.thread_id,
    ):
        source_task = asyncio.create_task(
            _start(
                manager,
                _prepared(prepared.thread_id, project_id=project_id),
                blocked,
            )
        )
        unrelated_task = asyncio.create_task(
            _start(manager, _prepared(uuid4()), blocked)
        )
        await asyncio.sleep(0)
        assert not source_task.done()
        assert not unrelated_task.done()
    source, unrelated = await asyncio.gather(source_task, unrelated_task)
    release.set()
    await asyncio.gather(_bytes(source.reader), _bytes(unrelated.reader))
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
    assert timeout_record.active_lifecycle_count == 1
    assert timeout_record.project_id == project_id
    assert timeout_record.thread_id == prepared.thread_id

    async def completed(
        _prepared: PreparedChatRun,
    ) -> AsyncGenerator[StreamChunk, None]:
        yield StartChunk(messageId=str(uuid4()))

    unrelated = await _start(manager, _prepared(uuid4()), completed)
    await _bytes(unrelated.reader)

    release.set()
    await _bytes(admission.reader)
    await manager.shutdown()


async def test_quiescence_timeout_result_survives_lifecycle_sink_failure() -> None:
    manager = RetainedChatRunManager(
        _PreparationAuthority(),
        limits=RetainedChatRunLimits(quiescence_timeout_seconds=0.01),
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

    admission = await _start(manager, prepared, stubborn)
    assert await anext(admission.reader)
    handler = _ThrowingRetainedLogHandler(lifecycle_events={"quiescence_timeout"})
    with _throwing_retained_log_sink(handler):
        with pytest.raises(ChatRunQuiescenceError):
            async with manager.quiesce_thread(
                thread_id=prepared.thread_id,
                project_id=prepared.context.project_id,
            ):
                pytest.fail("timed-out producer entered destructive mutation")

    assert await manager.is_thread_active(prepared.thread_id)
    release.set()
    await _bytes(admission.reader)
    await manager.shutdown()


async def test_stop_delete_race_shares_settlement_and_delayed_stop_targets_replacement() -> (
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
        manager.cancel_active(
            thread_id=prepared.thread_id,
        )
    )

    async def delete() -> None:
        async with manager.quiesce_thread(
            thread_id=prepared.thread_id,
            project_id=project_id,
        ):
            pass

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
        await manager.cancel_active(
            thread_id=prepared.thread_id,
        )
        is RetainedChatRunOutcome.CANCELLED
    )
    assert not await manager.is_thread_active(prepared.thread_id)
    release_replacement.set()
    assert await _bytes(replacement.reader) == b""
    await manager.shutdown()


async def test_stop_cancels_blocked_preparation_and_releases_thread_reservation() -> (
    None
):
    manager = RetainedChatRunManager(_PreparationAuthority())
    thread_id = uuid4()
    project_id = uuid4()
    preparation_entered = asyncio.Event()
    preparation_cancelled = asyncio.Event()
    producer_starts = 0

    async def blocked_prepare(_session: AsyncSession) -> PreparedChatRun:
        preparation_entered.set()
        try:
            await asyncio.Event().wait()
        finally:
            preparation_cancelled.set()
        raise AssertionError("blocked preparation unexpectedly resumed")

    async def stream(
        _prepared: PreparedChatRun,
    ) -> AsyncGenerator[StreamChunk, None]:
        nonlocal producer_starts
        producer_starts += 1
        yield StartChunk(messageId=str(uuid4()))

    admission = asyncio.create_task(
        manager.start(
            thread_id=thread_id,
            project_id=project_id,
            request_id=f"req-{thread_id}",
            prepare=blocked_prepare,
            stream_factory=_managed_stream_factory(stream),
        )
    )
    await asyncio.wait_for(preparation_entered.wait(), timeout=1)

    assert (
        await manager.cancel_active(thread_id=thread_id)
        is RetainedChatRunOutcome.CANCELLED
    )
    with pytest.raises(asyncio.CancelledError):
        await admission
    assert preparation_cancelled.is_set()
    assert producer_starts == 0
    assert not await manager.is_thread_active(thread_id)

    followup = await _start(
        manager,
        _prepared(thread_id, project_id=project_id),
        stream,
    )
    await _bytes(followup.reader)
    assert producer_starts == 1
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


async def test_prepared_project_mismatch_releases_owner_without_provider() -> None:
    manager = RetainedChatRunManager(_PreparationAuthority())
    thread_id = uuid4()
    admitted_project_id = uuid4()
    mismatched = _prepared(thread_id, project_id=uuid4())
    provider_calls = 0

    async def prepare(_session: AsyncSession) -> PreparedChatRun:
        return mismatched

    async def stream(
        _prepared: PreparedChatRun,
    ) -> AsyncGenerator[StreamChunk, None]:
        nonlocal provider_calls
        provider_calls += 1
        yield StartChunk(messageId=str(uuid4()))

    with pytest.raises(RuntimeError, match="changed project identity"):
        await manager.start(
            thread_id=thread_id,
            project_id=admitted_project_id,
            request_id=f"req-{thread_id}",
            prepare=prepare,
            stream_factory=_managed_stream_factory(stream),
        )

    assert provider_calls == 0
    assert not await manager.is_thread_active(thread_id)

    followup = await _start(
        manager,
        _prepared(thread_id, project_id=admitted_project_id),
        stream,
    )
    await _bytes(followup.reader)
    assert provider_calls == 1
    await manager.shutdown()


async def test_shutdown_rejects_admission_waiting_on_destructive_gate() -> None:
    manager = RetainedChatRunManager(_PreparationAuthority())
    project_id = uuid4()
    boundary_entered = asyncio.Event()
    release_boundary = asyncio.Event()

    async def destructive_boundary() -> None:
        async with manager.quiesce_thread(
            thread_id=uuid4(),
            project_id=project_id,
        ):
            boundary_entered.set()
            await release_boundary.wait()

    async def completed(
        _prepared: PreparedChatRun,
    ) -> AsyncGenerator[StreamChunk, None]:
        yield StartChunk(messageId=str(uuid4()))

    destructive = asyncio.create_task(destructive_boundary())
    await asyncio.wait_for(boundary_entered.wait(), timeout=1)
    waiting_admission = asyncio.create_task(
        _start(manager, _prepared(uuid4(), project_id=project_id), completed)
    )
    await asyncio.sleep(0)
    assert not waiting_admission.done()

    await asyncio.wait_for(manager.shutdown(), timeout=1)
    release_boundary.set()
    await asyncio.wait_for(destructive, timeout=1)
    with pytest.raises(ChatRunCapacityError, match="admission is closed"):
        await asyncio.wait_for(waiting_admission, timeout=1)
