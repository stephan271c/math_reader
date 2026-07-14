from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from uuid import UUID, uuid4

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from app.chat.agent.checkpoint_history import (
    CanonicalCheckpointError,
    CanonicalCheckpointRef,
)
from app.chat.enums import ChatMessageRole
from app.chat.repository import ChatRepository
from app.chat.runs.coordinator import SubmitRunCommand, ThreadRunCoordinator
from app.chat.runs.regeneration import IneligibleRegeneration
from app.chat.runs.service import CanonicalRunBase, PreparedChatRun
from app.chat.streaming import response as streaming_response
from tests.app.chat_agent_helpers import _pdf_chat_context


class _EmptyAgent:
    async def astream(self, *args, **kwargs) -> AsyncIterator[object]:
        del args, kwargs
        if False:
            yield None


class _BlockingAgent:
    def __init__(self) -> None:
        self.started = asyncio.Event()

    async def astream(self, *args, **kwargs) -> AsyncIterator[object]:
        del args, kwargs
        self.started.set()
        await asyncio.Event().wait()
        if False:
            yield None


class _CheckpointHistory:
    async def canonical_ref_for_completed_assistant(self, **kwargs):
        return CanonicalCheckpointRef(
            checkpoint_id="checkpoint-1",
            turn_id=kwargs["turn_id"],
            producer_assistant_run_id=kwargs["assistant_run_id"],
        )


class _CancellationSwallowingAgent:
    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.cancellation_seen = asyncio.Event()

    async def astream(self, *args, **kwargs) -> AsyncIterator[object]:
        del args, kwargs
        self.started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            self.cancellation_seen.set()
        if False:
            yield None


def _publisher():
    async def publish(_chunk) -> None:
        pass

    return publish


async def test_assistant_commit_and_lifecycle_callback_settle_before_cancellation(
    monkeypatch,
) -> None:
    persist_started = asyncio.Event()
    release_persist = asyncio.Event()
    callback_finished = asyncio.Event()
    statuses: list[str] = []

    async def persist(**kwargs) -> None:
        del kwargs
        persist_started.set()
        await release_persist.wait()

    async def record_timing(**kwargs) -> None:
        statuses.append(kwargs["status"])

    async def committed() -> None:
        callback_finished.set()

    monkeypatch.setattr(streaming_response, "persist_assistant_message", persist)
    monkeypatch.setattr(streaming_response, "record_chat_stream_timing", record_timing)
    prepared = PreparedChatRun(
        thread_id=uuid4(),
        human_message_id=uuid4(),
        turn_id=uuid4(),
        agent_input={"messages": []},
        context=_pdf_chat_context(project_id=str(uuid4())),
        canonical_base=CanonicalRunBase.initial(),
    )
    publish = _publisher()
    task = asyncio.create_task(
        streaming_response.execute_chat_run(
            agent=_EmptyAgent(),
            observability_service=object(),
            request_id="req-cancel-during-assistant-commit",
            prepared=prepared,
            publish=publish,
            committed=committed,
            checkpoint_history=_CheckpointHistory(),
        )
    )
    await persist_started.wait()
    task.cancel()
    release_persist.set()

    await task
    assert callback_finished.is_set()
    assert statuses == []


async def test_cancellation_before_assistant_commit_skips_timing(
    monkeypatch,
) -> None:
    agent = _BlockingAgent()
    statuses: list[str] = []

    async def record_timing(**kwargs) -> None:
        statuses.append(kwargs["status"])

    monkeypatch.setattr(streaming_response, "record_chat_stream_timing", record_timing)
    task = asyncio.create_task(
        streaming_response.execute_chat_run(
            agent=agent,
            observability_service=object(),
            request_id="req-cancel-before-commit",
            prepared=_prepared(),
            publish=lambda _chunk: asyncio.sleep(0),
            committed=lambda: asyncio.sleep(0),
            checkpoint_history=_CheckpointHistory(),
        )
    )
    await agent.started.wait()
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task
    assert statuses == []


async def test_missing_completed_checkpoint_aborts_assistant_persistence(
    monkeypatch,
) -> None:
    persistence_calls: list[dict] = []

    class MissingCheckpointHistory:
        async def canonical_ref_for_completed_assistant(self, **kwargs):
            del kwargs
            raise CanonicalCheckpointError("missing completed checkpoint")

    async def persist(**kwargs) -> None:
        persistence_calls.append(kwargs)

    async def record_timing(**kwargs) -> None:
        del kwargs

    monkeypatch.setattr(streaming_response, "persist_assistant_message", persist)
    monkeypatch.setattr(streaming_response, "record_chat_stream_timing", record_timing)
    publish = _publisher()

    with pytest.raises(CanonicalCheckpointError, match="missing completed checkpoint"):
        await streaming_response.execute_chat_run(
            agent=_EmptyAgent(),
            observability_service=object(),
            request_id="req-missing-checkpoint",
            prepared=_prepared(),
            publish=publish,
            committed=lambda: asyncio.sleep(0),
            checkpoint_history=MissingCheckpointHistory(),
        )

    assert persistence_calls == []


async def test_stop_wins_before_real_execute_persistence_when_provider_swallows_cancel(
    monkeypatch,
    session_factory,
    app_factory,
) -> None:
    coordinator = ThreadRunCoordinator(session_factory)
    _, thread_id = await app_factory.create_thread()
    prepared = _prepared(thread_id)
    agent = _CancellationSwallowingAgent()
    persistence_calls: list[dict] = []
    checkpoint_calls = 0

    async def persist(**kwargs) -> None:
        persistence_calls.append(kwargs)

    async def record_timing(**kwargs) -> None:
        del kwargs

    class CheckpointHistory:
        async def canonical_ref_for_completed_assistant(self, **kwargs):
            nonlocal checkpoint_calls
            checkpoint_calls += 1
            return CanonicalCheckpointRef(
                checkpoint_id="must-not-be-read",
                turn_id=kwargs["turn_id"],
                producer_assistant_run_id=kwargs["assistant_run_id"],
            )

    monkeypatch.setattr(streaming_response, "persist_assistant_message", persist)
    monkeypatch.setattr(streaming_response, "record_chat_stream_timing", record_timing)

    async def execute(prepared, publish, committed) -> None:
        await streaming_response.execute_chat_run(
            agent=agent,
            observability_service=object(),
            request_id="req-stop-wins",
            prepared=prepared,
            publish=publish,
            committed=committed,
            checkpoint_history=CheckpointHistory(),
        )

    async def no_retry():
        return IneligibleRegeneration()

    await coordinator.admit(
        thread_id=prepared.thread_id,
        command=SubmitRunCommand(prepared.human_message_id),
        prepare=lambda session: _prepare_durable_admission(session, prepared),
        execute=execute,
        eligibility_loader=no_retry,
    )
    subscription = await coordinator.subscribe(prepared.thread_id, no_retry)
    await agent.started.wait()
    await coordinator.stop(prepared.thread_id)
    await agent.cancellation_seen.wait()
    assert persistence_calls == []
    assert checkpoint_calls == 0
    events = subscription.events()
    assert (await anext(events)).activity == "running"
    terminal = await asyncio.wait_for(anext(events), timeout=1)
    while terminal.type != "thread.run.cancelled":
        terminal = await asyncio.wait_for(anext(events), timeout=1)
    assert terminal.type == "thread.run.cancelled"
    await events.aclose()
    await coordinator.shutdown()


class _CloseControlledStream:
    def __init__(
        self,
        *,
        iteration_error: Exception | None = None,
        close_error: Exception | None = None,
        block_close: bool = False,
    ) -> None:
        self.iteration_error = iteration_error
        self.close_error = close_error
        self.block_close = block_close
        self.close_started = asyncio.Event()
        self.close_finished = asyncio.Event()

    def __aiter__(self):
        return self

    async def __anext__(self):
        if self.iteration_error is not None:
            raise self.iteration_error
        raise StopAsyncIteration

    async def aclose(self) -> None:
        self.close_started.set()
        try:
            if self.close_error is not None:
                raise self.close_error
            if self.block_close:
                await asyncio.Event().wait()
        finally:
            self.close_finished.set()


class _StreamAgent:
    def __init__(self, stream: _CloseControlledStream) -> None:
        self.stream = stream

    def astream(self, *args, **kwargs):
        del args, kwargs
        return self.stream


def _prepared(thread_id: UUID | None = None) -> PreparedChatRun:
    return PreparedChatRun(
        thread_id=thread_id or uuid4(),
        human_message_id=uuid4(),
        turn_id=uuid4(),
        agent_input={"messages": []},
        context=_pdf_chat_context(project_id=str(uuid4())),
        canonical_base=CanonicalRunBase.initial(),
    )


async def _prepare_durable_admission(
    session: AsyncSession,
    prepared: PreparedChatRun,
) -> PreparedChatRun:
    await ChatRepository(session).create_message(
        thread_id=prepared.thread_id,
        role=ChatMessageRole.human,
        content="Response lifecycle admission test",
        message_id=prepared.human_message_id,
        turn_id=prepared.turn_id,
    )
    return prepared


async def test_provider_close_failure_does_not_mask_run_failure(
    monkeypatch,
) -> None:
    stream = _CloseControlledStream(
        iteration_error=RuntimeError("provider failed"),
        close_error=RuntimeError("close failed"),
    )
    statuses: list[str] = []

    async def record_timing(**kwargs) -> None:
        statuses.append(kwargs["status"])

    monkeypatch.setattr(streaming_response, "record_chat_stream_timing", record_timing)
    with pytest.raises(RuntimeError, match="provider failed"):
        await streaming_response.execute_chat_run(
            agent=_StreamAgent(stream),
            observability_service=object(),
            request_id="req-provider-failure",
            prepared=_prepared(),
            publish=lambda _chunk: asyncio.sleep(0),
            committed=lambda: asyncio.sleep(0),
            checkpoint_history=_CheckpointHistory(),
        )
    assert statuses == ["failed"]
    assert stream.close_started.is_set()
    assert stream.close_finished.is_set()


async def test_provider_close_timeout_settles_inline_after_success(
    monkeypatch,
) -> None:
    stream = _CloseControlledStream(block_close=True)

    async def persist(**kwargs) -> None:
        del kwargs

    async def record_timing(**kwargs) -> None:
        del kwargs

    monkeypatch.setattr(streaming_response, "persist_assistant_message", persist)
    monkeypatch.setattr(streaming_response, "record_chat_stream_timing", record_timing)
    monkeypatch.setattr(streaming_response, "AGENT_STREAM_CLOSE_TIMEOUT_SECONDS", 0.01)
    publish = _publisher()
    await streaming_response.execute_chat_run(
        agent=_StreamAgent(stream),
        observability_service=object(),
        request_id="req-provider-close-timeout",
        prepared=_prepared(),
        publish=publish,
        committed=lambda: asyncio.sleep(0),
        checkpoint_history=_CheckpointHistory(),
    )
    assert stream.close_started.is_set()
    assert stream.close_finished.is_set()


async def test_observability_failure_does_not_change_success(monkeypatch) -> None:
    persisted = False

    async def persist(**kwargs) -> None:
        nonlocal persisted
        del kwargs
        persisted = True

    async def fail_timing(**kwargs) -> None:
        del kwargs
        raise RuntimeError("observability unavailable")

    monkeypatch.setattr(streaming_response, "persist_assistant_message", persist)
    monkeypatch.setattr(streaming_response, "record_chat_stream_timing", fail_timing)
    publish = _publisher()
    await streaming_response.execute_chat_run(
        agent=_EmptyAgent(),
        observability_service=object(),
        request_id="req-observability-failure",
        prepared=_prepared(),
        publish=publish,
        committed=lambda: asyncio.sleep(0),
        checkpoint_history=_CheckpointHistory(),
    )
    assert persisted is True


async def test_observability_timeout_settles_inline_after_success(monkeypatch) -> None:
    timing_started = asyncio.Event()
    finalizer_finished = asyncio.Event()

    async def persist(**kwargs) -> None:
        del kwargs

    async def committed() -> None:
        pass

    async def block_timing(**kwargs) -> None:
        del kwargs
        timing_started.set()
        try:
            await asyncio.Event().wait()
        finally:
            finalizer_finished.set()

    monkeypatch.setattr(streaming_response, "persist_assistant_message", persist)
    monkeypatch.setattr(streaming_response, "record_chat_stream_timing", block_timing)
    monkeypatch.setattr(
        streaming_response, "OBSERVABILITY_SETTLEMENT_TIMEOUT_SECONDS", 0.01
    )
    publish = _publisher()
    await streaming_response.execute_chat_run(
        agent=_EmptyAgent(),
        observability_service=object(),
        request_id="req-observability-timeout",
        prepared=_prepared(),
        publish=publish,
        committed=committed,
        checkpoint_history=_CheckpointHistory(),
    )
    assert timing_started.is_set()
    assert finalizer_finished.is_set()


async def test_cancellation_during_observability_settles_owned_timing(
    monkeypatch,
) -> None:
    timing_started = asyncio.Event()
    timing_finished = asyncio.Event()

    async def persist(**kwargs) -> None:
        del kwargs

    async def block_timing(**kwargs) -> None:
        del kwargs
        timing_started.set()
        try:
            await asyncio.Event().wait()
        finally:
            timing_finished.set()

    monkeypatch.setattr(streaming_response, "persist_assistant_message", persist)
    monkeypatch.setattr(streaming_response, "record_chat_stream_timing", block_timing)
    monkeypatch.setattr(
        streaming_response, "OBSERVABILITY_SETTLEMENT_TIMEOUT_SECONDS", 10
    )
    execute_task = asyncio.create_task(
        streaming_response.execute_chat_run(
            agent=_EmptyAgent(),
            observability_service=object(),
            request_id="req-observability-cancelled",
            prepared=_prepared(),
            publish=_publisher(),
            committed=lambda: asyncio.sleep(0),
            checkpoint_history=_CheckpointHistory(),
        )
    )
    await asyncio.wait_for(timing_started.wait(), timeout=1)
    execute_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await execute_task
    assert timing_finished.is_set()
