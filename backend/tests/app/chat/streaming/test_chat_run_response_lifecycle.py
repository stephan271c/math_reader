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
from app.chat.runs.hub import ThreadRunHub
from app.chat.enums import ChatMessageRole
from app.chat.repository import ChatRepository
from app.chat.runs.service import CanonicalRunBase, PreparedChatRun
from app.chat.routes import _ChatRunAdmissionResponse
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


async def test_admission_response_acknowledges_after_final_body_send(
    session_factory,
    app_factory,
) -> None:
    hub = ThreadRunHub(session_factory)
    _, thread_id = await app_factory.create_thread()
    prepared = _prepared(thread_id)
    started = asyncio.Event()
    release = asyncio.Event()
    sent: list[dict] = []

    async def execute(*_args) -> None:
        started.set()
        await release.wait()

    async def no_retry():
        return None

    admission = await hub.admit(
        thread_id=prepared.thread_id,
        prepare=lambda session: _prepare_durable_admission(session, prepared),
        execute=execute,
        eligibility_loader=no_retry,
        wait_for_response_ack=True,
    )
    response = _ChatRunAdmissionResponse(admission)

    async def send(message: dict) -> None:
        assert not started.is_set()
        sent.append(message)

    await response({"type": "http"}, lambda: asyncio.sleep(0), send)
    assert sent[-1]["type"] == "http.response.body"
    await asyncio.wait_for(started.wait(), timeout=1)
    release.set()
    await hub.shutdown()


async def test_cancelled_admission_response_cannot_strand_committed_run(
    session_factory,
    app_factory,
) -> None:
    hub = ThreadRunHub(session_factory)
    _, thread_id = await app_factory.create_thread()
    prepared = _prepared(thread_id)
    body_send_started = asyncio.Event()
    started = asyncio.Event()
    release = asyncio.Event()

    async def execute(*_args) -> None:
        started.set()
        await release.wait()

    async def no_retry():
        return None

    admission = await hub.admit(
        thread_id=prepared.thread_id,
        prepare=lambda session: _prepare_durable_admission(session, prepared),
        execute=execute,
        eligibility_loader=no_retry,
        wait_for_response_ack=True,
    )
    response = _ChatRunAdmissionResponse(admission)

    async def send(message: dict) -> None:
        if message["type"] == "http.response.body":
            body_send_started.set()
            await asyncio.Event().wait()

    response_task = asyncio.create_task(
        response({"type": "http"}, lambda: asyncio.sleep(0), send)
    )
    await body_send_started.wait()
    response_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await response_task
    await asyncio.wait_for(started.wait(), timeout=1)
    release.set()
    await hub.shutdown()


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
    task = asyncio.create_task(
        streaming_response.execute_chat_run(
            agent=_EmptyAgent(),
            observability_service=object(),
            request_id="req-cancel-during-assistant-commit",
            prepared=prepared,
            publish=lambda _chunk: asyncio.sleep(0),
            reserve_commit=lambda: asyncio.sleep(0),
            committed=committed,
            checkpoint_history=_CheckpointHistory(),
        )
    )
    await persist_started.wait()
    task.cancel()
    release_persist.set()

    with pytest.raises(asyncio.CancelledError):
        await task
    assert callback_finished.is_set()
    assert statuses == ["completed"]


async def test_cancellation_before_assistant_commit_records_cancelled(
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
            reserve_commit=lambda: asyncio.sleep(0),
            committed=lambda: asyncio.sleep(0),
            checkpoint_history=_CheckpointHistory(),
        )
    )
    await agent.started.wait()
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task
    await streaming_response.drain_agent_stream_close_tasks()
    assert statuses == ["cancelled"]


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

    with pytest.raises(CanonicalCheckpointError, match="missing completed checkpoint"):
        await streaming_response.execute_chat_run(
            agent=_EmptyAgent(),
            observability_service=object(),
            request_id="req-missing-checkpoint",
            prepared=_prepared(),
            publish=lambda _chunk: asyncio.sleep(0),
            reserve_commit=lambda: asyncio.sleep(0),
            committed=lambda: asyncio.sleep(0),
            checkpoint_history=MissingCheckpointHistory(),
        )

    assert persistence_calls == []


async def test_stop_wins_before_real_execute_persistence_when_provider_swallows_cancel(
    monkeypatch,
    session_factory,
    app_factory,
) -> None:
    hub = ThreadRunHub(session_factory)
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

    async def execute(prepared, publish, reserve, committed) -> None:
        await streaming_response.execute_chat_run(
            agent=agent,
            observability_service=object(),
            request_id="req-stop-wins",
            prepared=prepared,
            publish=publish,
            reserve_commit=reserve,
            committed=committed,
            checkpoint_history=CheckpointHistory(),
        )

    async def no_retry():
        return None

    await hub.admit(
        thread_id=prepared.thread_id,
        prepare=lambda session: _prepare_durable_admission(session, prepared),
        execute=execute,
        eligibility_loader=no_retry,
    )
    subscription = await hub.subscribe(prepared.thread_id, no_retry)
    await agent.started.wait()
    await hub.stop(prepared.thread_id)
    await agent.cancellation_seen.wait()
    lock = await asyncio.wait_for(
        hub.acquire_mutation_lease(prepared.thread_id), timeout=1
    )
    await lock.release()

    assert persistence_calls == []
    assert checkpoint_calls == 0
    events = subscription.events()
    assert (await anext(events)).snapshot.status == "running"
    terminal = await asyncio.wait_for(anext(events), timeout=1)
    assert terminal.type == "thread.run.cancelled"
    await events.aclose()
    await hub.shutdown()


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

    def __aiter__(self):
        return self

    async def __anext__(self):
        if self.iteration_error is not None:
            raise self.iteration_error
        raise StopAsyncIteration

    async def aclose(self) -> None:
        self.close_started.set()
        if self.close_error is not None:
            raise self.close_error
        if self.block_close:
            await asyncio.Event().wait()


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
            reserve_commit=lambda: asyncio.sleep(0),
            committed=lambda: asyncio.sleep(0),
            checkpoint_history=_CheckpointHistory(),
        )
    await streaming_response.drain_agent_stream_close_tasks()
    assert statuses == ["failed"]
    assert stream.close_started.is_set()


async def test_provider_close_timeout_is_bounded_after_success(monkeypatch) -> None:
    stream = _CloseControlledStream(block_close=True)

    async def persist(**kwargs) -> None:
        del kwargs

    async def record_timing(**kwargs) -> None:
        del kwargs

    monkeypatch.setattr(streaming_response, "persist_assistant_message", persist)
    monkeypatch.setattr(streaming_response, "record_chat_stream_timing", record_timing)
    monkeypatch.setattr(streaming_response, "AGENT_STREAM_CLOSE_TIMEOUT_SECONDS", 0.01)
    await streaming_response.execute_chat_run(
        agent=_StreamAgent(stream),
        observability_service=object(),
        request_id="req-provider-close-timeout",
        prepared=_prepared(),
        publish=lambda _chunk: asyncio.sleep(0),
        reserve_commit=lambda: asyncio.sleep(0),
        committed=lambda: asyncio.sleep(0),
        checkpoint_history=_CheckpointHistory(),
    )
    await asyncio.wait_for(stream.close_started.wait(), timeout=1)
    await asyncio.wait_for(
        streaming_response.drain_agent_stream_close_tasks(), timeout=1
    )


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
    await streaming_response.execute_chat_run(
        agent=_EmptyAgent(),
        observability_service=object(),
        request_id="req-observability-failure",
        prepared=_prepared(),
        publish=lambda _chunk: asyncio.sleep(0),
        reserve_commit=lambda: asyncio.sleep(0),
        committed=lambda: asyncio.sleep(0),
        checkpoint_history=_CheckpointHistory(),
    )
    assert persisted is True


async def test_observability_timeout_is_bounded_after_success(monkeypatch) -> None:
    timing_started = asyncio.Event()

    async def persist(**kwargs) -> None:
        del kwargs

    async def block_timing(**kwargs) -> None:
        del kwargs
        timing_started.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(streaming_response, "persist_assistant_message", persist)
    monkeypatch.setattr(streaming_response, "record_chat_stream_timing", block_timing)
    monkeypatch.setattr(
        streaming_response, "OBSERVABILITY_SETTLEMENT_TIMEOUT_SECONDS", 0.01
    )
    await asyncio.wait_for(
        streaming_response.execute_chat_run(
            agent=_EmptyAgent(),
            observability_service=object(),
            request_id="req-observability-timeout",
            prepared=_prepared(),
            publish=lambda _chunk: asyncio.sleep(0),
            reserve_commit=lambda: asyncio.sleep(0),
            committed=lambda: asyncio.sleep(0),
            checkpoint_history=_CheckpointHistory(),
        ),
        timeout=1,
    )
    assert timing_started.is_set()
    await streaming_response.drain_agent_stream_close_tasks()
