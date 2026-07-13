from __future__ import annotations

import asyncio
from uuid import UUID, uuid4

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.chat.exceptions import ChatTurnConflictError, ThreadNotFoundError
from app.chat.enums import ChatMessageRole
from app.chat.repository import ChatRepository
from app.chat.runs.hub import MAX_PENDING_SEMANTIC_EVENTS, ThreadRunHub
from app.chat.runs.regeneration import RegenerationTarget
from app.chat.runs.service import CanonicalRunBase, ChatRunService, PreparedChatRun
from app.chat.schemas import ChatRunRequest
from app.documents.models import DocumentChatAnchor
from app.chat.streaming.protocol import (
    DataStatementSearchSourceChunk,
    ReasoningDeltaChunk,
    ReasoningStartChunk,
    StartChunk,
    TextDeltaChunk,
    TextStartChunk,
    ToolInputAvailableChunk,
    ToolOutputAvailableChunk,
    ToolOutputErrorChunk,
)
from tests.app.chat_agent_helpers import _pdf_chat_context
from tests.app.chat_request_helpers import checkpoint_history_dependency
from tests.app.factories import AppTestFactory


class _TestThreadRunHub(ThreadRunHub):
    def __init__(self, session_factory, thread_id: UUID) -> None:
        super().__init__(session_factory)
        self.test_thread_id = thread_id


@pytest.fixture
async def run_hub(session_factory, app_factory: AppTestFactory) -> _TestThreadRunHub:
    _, thread_id = await app_factory.create_thread()
    return _TestThreadRunHub(session_factory, thread_id)


async def _prepare_durable_admission(
    session: AsyncSession,
    prepared: PreparedChatRun,
) -> PreparedChatRun:
    await ChatRepository(session).create_message(
        thread_id=prepared.thread_id,
        role=ChatMessageRole.human,
        content="Hub admission test",
        message_id=prepared.human_message_id,
        turn_id=prepared.turn_id,
    )
    return prepared


@pytest.mark.parametrize("cancellation_source", ["stop", "request", "shutdown"])
async def test_precommit_cancellation_rolls_back_complete_prepared_turn(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
    cancellation_source: str,
) -> None:
    project_id, document_id = await app_factory.create_project_with_document()
    _, thread_id = await app_factory.create_thread(project_id=project_id)
    human_message_id = uuid4()
    prepared_snapshot = asyncio.Event()
    session_closed = asyncio.Event()

    class TrackingSession(AsyncSession):
        async def close(self) -> None:
            try:
                await super().close()
            finally:
                session_closed.set()

    tracking_factory = async_sessionmaker(
        session_factory.kw["bind"],
        class_=TrackingSession,
        expire_on_commit=False,
    )
    hub = ThreadRunHub(tracking_factory)

    async def prepare(session: AsyncSession) -> PreparedChatRun:
        prepared = await ChatRunService(
            session, checkpoint_history_dependency()
        ).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=ChatRunRequest(
                message="Rollback all prepared state",
                message_id=human_message_id,
                currentPdfName="before.pdf",
                currentPdfDocumentId=str(document_id),
                selection={
                    "document_id": str(document_id),
                    "text": "selected text",
                    "pages": [
                        {
                            "page_index": 0,
                            "rects": [{"x0": 1, "y0": 2, "x1": 3, "y1": 4}],
                        }
                    ],
                },
            ),
        )
        prepared_snapshot.set()
        await asyncio.Event().wait()
        return prepared

    async def no_retry():
        return None

    admission = asyncio.create_task(
        hub.admit(
            thread_id=thread_id,
            prepare=prepare,
            execute=lambda *_args: asyncio.sleep(0),
            eligibility_loader=no_retry,
        )
    )
    await asyncio.wait_for(prepared_snapshot.wait(), timeout=1)
    if cancellation_source == "stop":
        await hub.stop(thread_id)
    elif cancellation_source == "request":
        admission.cancel()
    else:
        await hub.shutdown()

    with pytest.raises(asyncio.CancelledError):
        await admission
    await asyncio.wait_for(session_closed.wait(), timeout=1)
    if cancellation_source != "shutdown":
        await hub.shutdown()

    async with session_factory() as session:
        repository = ChatRepository(session)
        thread = await repository.get_thread(thread_id)
        messages = await repository.list_messages(thread_id)
        anchor = await session.scalar(
            select(DocumentChatAnchor).where(
                DocumentChatAnchor.message_id == human_message_id
            )
        )

    assert thread is not None
    assert thread.metadata_json is None
    assert messages == []
    assert anchor is None
    assert not any(message.role == ChatMessageRole.context for message in messages)


async def test_admission_returns_while_retained_execution_is_pending(
    run_hub: _TestThreadRunHub,
) -> None:
    hub = run_hub
    thread_id = run_hub.test_thread_id
    human_message_id = uuid4()
    started = asyncio.Event()
    release = asyncio.Event()
    prepared = PreparedChatRun(
        thread_id=thread_id,
        human_message_id=human_message_id,
        turn_id=uuid4(),
        agent_input={"messages": []},
        context=_pdf_chat_context(project_id=str(uuid4())),
        canonical_base=CanonicalRunBase.initial(),
    )

    async def prepare(session: AsyncSession) -> PreparedChatRun:
        return await _prepare_durable_admission(session, prepared)

    async def execute(_prepared, _publish, reserve, committed) -> None:
        started.set()
        await release.wait()
        await reserve()
        await committed()

    async def no_retry():
        return None

    admitted = await hub.admit(
        thread_id=thread_id,
        prepare=prepare,
        execute=execute,
        eligibility_loader=no_retry,
    )
    assert admitted.prepared is prepared
    await asyncio.wait_for(started.wait(), timeout=1)

    subscription = await hub.subscribe(thread_id, no_retry)
    assert subscription.initial.snapshot.status == "running"
    assert subscription.initial.snapshot.regenerate_response_target is None

    release.set()
    events = subscription.events()
    assert (await anext(events)).type == "thread.run.snapshot"
    assert (await anext(events)).type == "thread.messages.changed"
    assert (await anext(events)).type == "thread.run.completed"
    await events.aclose()
    reacquired = await hub.acquire_mutation_lease(thread_id)
    await reacquired.release()
    await hub.shutdown()


async def test_subscriber_disconnect_does_not_cancel_retained_run(
    run_hub: _TestThreadRunHub,
) -> None:
    hub = run_hub
    thread_id = run_hub.test_thread_id
    release = asyncio.Event()
    completed = asyncio.Event()
    prepared = PreparedChatRun(
        thread_id=thread_id,
        human_message_id=uuid4(),
        turn_id=uuid4(),
        agent_input={"messages": []},
        context=_pdf_chat_context(project_id=str(uuid4())),
        canonical_base=CanonicalRunBase.initial(),
    )

    async def execute(_prepared, _publish, _reserve, _committed) -> None:
        await release.wait()
        completed.set()

    async def no_retry():
        return None

    await hub.admit(
        thread_id=thread_id,
        prepare=lambda session: _prepare_durable_admission(session, prepared),
        execute=execute,
        eligibility_loader=no_retry,
    )
    subscription = await hub.subscribe(thread_id, no_retry)
    events = subscription.events()
    await anext(events)
    await events.aclose()

    release.set()
    await asyncio.wait_for(completed.wait(), timeout=1)
    await hub.shutdown()


async def test_semantic_overflow_retires_only_slow_subscriber(
    run_hub: _TestThreadRunHub,
) -> None:
    hub = run_hub
    thread_id = run_hub.test_thread_id

    async def no_retry():
        return None

    subscription = await hub.subscribe(thread_id, no_retry)
    # One committed-message event per run is sufficient to overflow even when
    # the next admission races the prior terminal projection.
    for _ in range(MAX_PENDING_SEMANTIC_EVENTS + 1):
        prepared = PreparedChatRun(
            thread_id=thread_id,
            human_message_id=uuid4(),
            turn_id=uuid4(),
            agent_input={"messages": []},
            context=_pdf_chat_context(project_id=str(uuid4())),
            canonical_base=CanonicalRunBase.initial(),
        )

        async def execute(_prepared, _publish, reserve, committed) -> None:
            await reserve()
            await committed()
            return None

        await hub.admit(
            thread_id=thread_id,
            prepare=lambda session, prepared=prepared: _prepare_durable_admission(
                session, prepared
            ),
            execute=execute,
            eligibility_loader=no_retry,
        )
        barrier = await hub.acquire_mutation_lease(thread_id)
        await barrier.release()

    # The overfull subscription terminates explicitly; execution and a fresh
    # reconnect remain healthy and observe current state.
    received = [event async for event in subscription.events()]
    assert received[0].type == "thread.run.snapshot"
    assert len(received) <= 2 * MAX_PENDING_SEMANTIC_EVENTS + 2
    reconnected = await hub.subscribe(thread_id, no_retry)
    assert reconnected.initial.snapshot.status == "completed"
    reconnected_events = reconnected.events()
    await anext(reconnected_events)
    await reconnected_events.aclose()
    await hub.shutdown()


async def test_stop_after_commit_publishes_completion_not_cancellation(
    run_hub: _TestThreadRunHub,
) -> None:
    hub = run_hub
    thread_id = run_hub.test_thread_id
    committed = asyncio.Event()
    block_after_commit = asyncio.Event()
    assistant_id = uuid4()
    prepared = PreparedChatRun(
        thread_id=thread_id,
        human_message_id=uuid4(),
        turn_id=uuid4(),
        agent_input={"messages": []},
        context=_pdf_chat_context(project_id=str(uuid4())),
        canonical_base=CanonicalRunBase.initial(),
    )

    async def execute(_prepared, _publish, reserve, commit) -> None:
        await reserve()
        await commit()
        committed.set()
        await block_after_commit.wait()

    async def answered_target():
        return RegenerationTarget(
            human_message_id=prepared.human_message_id,
            expected_assistant_message_id=assistant_id,
        )

    await hub.admit(
        thread_id=thread_id,
        prepare=lambda session: _prepare_durable_admission(session, prepared),
        execute=execute,
        eligibility_loader=answered_target,
    )
    subscription = await hub.subscribe(thread_id, answered_target)
    await asyncio.wait_for(committed.wait(), timeout=1)
    await asyncio.wait_for(hub.stop(thread_id), timeout=2)
    block_after_commit.set()

    events = subscription.events()
    assert (await anext(events)).snapshot.status == "running"
    assert (await anext(events)).type == "thread.messages.changed"
    terminal = await anext(events)
    assert terminal.type == "thread.run.completed"
    assert terminal.snapshot.status == "completed"
    settled = await anext(events)
    assert settled.type == "thread.run.snapshot"
    assert settled.snapshot.regenerate_response_target is not None
    assert (
        settled.snapshot.regenerate_response_target.human_message_id
        == prepared.human_message_id
    )
    assert (
        settled.snapshot.regenerate_response_target.expected_assistant_message_id
        == assistant_id
    )
    await events.aclose()


async def test_commit_reservation_wins_stop_before_persistence_finishes(
    run_hub: _TestThreadRunHub,
) -> None:
    hub = run_hub
    thread_id = run_hub.test_thread_id
    reserved = asyncio.Event()
    allow_persistence = asyncio.Event()
    committed = asyncio.Event()
    prepared = PreparedChatRun(
        thread_id=thread_id,
        human_message_id=uuid4(),
        turn_id=uuid4(),
        agent_input={"messages": []},
        context=_pdf_chat_context(project_id=str(uuid4())),
        canonical_base=CanonicalRunBase.initial(),
    )

    async def execute(_prepared, _publish, reserve, commit) -> None:
        await reserve()
        reserved.set()
        await allow_persistence.wait()
        await commit()
        committed.set()

    async def no_retry():
        return None

    await hub.admit(
        thread_id=thread_id,
        prepare=lambda session: _prepare_durable_admission(session, prepared),
        execute=execute,
        eligibility_loader=no_retry,
    )
    subscription = await hub.subscribe(thread_id, no_retry)
    await reserved.wait()
    await hub.stop(thread_id)
    assert committed.is_set() is False

    allow_persistence.set()
    await asyncio.wait_for(committed.wait(), timeout=1)
    lock = await asyncio.wait_for(hub.acquire_mutation_lease(thread_id), timeout=1)
    await lock.release()
    events = subscription.events()
    await anext(events)
    assert (await anext(events)).type == "thread.messages.changed"
    terminal = await anext(events)
    assert terminal.type == "thread.run.completed"
    assert terminal.snapshot.status == "completed"
    await events.aclose()
    await hub.shutdown()


async def test_stop_during_preparation_releases_exact_owner(
    run_hub: _TestThreadRunHub,
) -> None:
    hub = run_hub
    thread_id = run_hub.test_thread_id
    preparing = asyncio.Event()

    async def prepare(_human_committed):
        preparing.set()
        await asyncio.Event().wait()

    async def execute(_prepared, _publish, _reserve, _committed) -> None:
        raise AssertionError("execution must not start")

    async def no_retry():
        return None

    admission = asyncio.create_task(
        hub.admit(
            thread_id=thread_id,
            prepare=prepare,
            execute=execute,
            eligibility_loader=no_retry,
        )
    )
    await asyncio.wait_for(preparing.wait(), timeout=1)
    await asyncio.wait_for(hub.stop(thread_id), timeout=2)
    with pytest.raises(asyncio.CancelledError):
        await admission
    reacquired = await asyncio.wait_for(
        hub.acquire_mutation_lease(thread_id), timeout=1
    )
    await reacquired.release()


async def test_preparation_failure_preserves_public_state_and_releases_owner(
    run_hub: _TestThreadRunHub,
) -> None:
    hub = run_hub
    thread_id = run_hub.test_thread_id

    async def fail_prepare(_human_committed):
        raise RuntimeError("preparation failed")

    async def no_retry():
        return None

    with pytest.raises(RuntimeError, match="preparation failed"):
        await hub.admit(
            thread_id=thread_id,
            prepare=fail_prepare,
            execute=lambda *_args: asyncio.sleep(0),
            eligibility_loader=no_retry,
        )

    subscription = await hub.subscribe(thread_id, no_retry)
    assert subscription.initial.snapshot.status == "idle"
    lock = await asyncio.wait_for(hub.acquire_mutation_lease(thread_id), timeout=1)
    await lock.release()
    events = subscription.events()
    await anext(events)
    await events.aclose()
    await hub.shutdown()


async def test_prepared_snapshot_must_match_admitted_thread(
    run_hub: _TestThreadRunHub,
) -> None:
    admitted_thread_id = run_hub.test_thread_id
    prepared = PreparedChatRun(
        thread_id=uuid4(),
        human_message_id=uuid4(),
        turn_id=uuid4(),
        agent_input={"messages": []},
        context=_pdf_chat_context(project_id=str(uuid4())),
        canonical_base=CanonicalRunBase.initial(),
    )

    async def no_retry():
        return None

    async def prepare(session: AsyncSession) -> PreparedChatRun:
        await session.begin()
        return prepared

    with pytest.raises(RuntimeError, match="thread does not match admission"):
        await run_hub.admit(
            thread_id=admitted_thread_id,
            prepare=prepare,
            execute=lambda *_args: asyncio.sleep(0),
            eligibility_loader=no_retry,
        )

    lease = await run_hub.acquire_mutation_lease(admitted_thread_id)
    await lease.release()
    await run_hub.shutdown()


async def test_admission_requires_active_preparation_transaction(
    run_hub: _TestThreadRunHub,
) -> None:
    prepared = PreparedChatRun(
        thread_id=run_hub.test_thread_id,
        human_message_id=uuid4(),
        turn_id=uuid4(),
        agent_input={"messages": []},
        context=_pdf_chat_context(project_id=str(uuid4())),
        canonical_base=CanonicalRunBase.initial(),
    )

    async def no_retry():
        return None

    with pytest.raises(RuntimeError, match="active preparation transaction"):
        await run_hub.admit(
            thread_id=prepared.thread_id,
            prepare=lambda _session: asyncio.sleep(0, result=prepared),
            execute=lambda *_args: asyncio.sleep(0),
            eligibility_loader=no_retry,
        )

    await run_hub.shutdown()


@pytest.mark.parametrize(
    ("mismatch", "error_match"),
    [
        ("human", "human message does not match admission"),
        ("turn", "turn does not match admission"),
    ],
)
async def test_prepared_snapshot_must_match_durable_human_identity(
    run_hub: ThreadRunHub,
    app_factory: AppTestFactory,
    mismatch: str,
    error_match: str,
) -> None:
    project_id = await app_factory.create_project()
    _, thread_id = await app_factory.create_thread(project_id=project_id)
    submitted_human_message_id = uuid4()

    async def prepare(session: AsyncSession) -> PreparedChatRun:
        prepared = await ChatRunService(
            session, checkpoint_history_dependency()
        ).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=ChatRunRequest(
                message="Validate the durable admission identity",
                message_id=submitted_human_message_id,
            ),
        )
        return PreparedChatRun(
            thread_id=prepared.thread_id,
            human_message_id=(
                uuid4() if mismatch == "human" else prepared.human_message_id
            ),
            turn_id=uuid4() if mismatch == "turn" else prepared.turn_id,
            agent_input=prepared.agent_input,
            context=prepared.context,
            canonical_base=prepared.canonical_base,
            replacement_plan=prepared.replacement_plan,
        )

    async def no_retry():
        return None

    with pytest.raises(RuntimeError, match=error_match):
        await run_hub.admit(
            thread_id=thread_id,
            prepare=prepare,
            execute=lambda *_args: asyncio.sleep(0),
            eligibility_loader=no_retry,
        )

    await run_hub.shutdown()


async def test_cancellation_resistant_preparation_cannot_handoff_to_child(
    monkeypatch,
    run_hub: _TestThreadRunHub,
) -> None:
    monkeypatch.setattr("app.chat.runs.hub.HUB_CLEANUP_TIMEOUT_SECONDS", 0.01)
    hub = run_hub
    thread_id = run_hub.test_thread_id
    prepare_started = asyncio.Event()
    release_prepare = asyncio.Event()
    execute_called = False
    prepared = PreparedChatRun(
        thread_id=thread_id,
        human_message_id=uuid4(),
        turn_id=uuid4(),
        agent_input={"messages": []},
        context=_pdf_chat_context(project_id=str(uuid4())),
        canonical_base=CanonicalRunBase.initial(),
    )

    async def resistant_prepare(session: AsyncSession):
        await _prepare_durable_admission(session, prepared)
        prepare_started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            await release_prepare.wait()
        return prepared

    async def execute(*_args) -> None:
        nonlocal execute_called
        execute_called = True

    async def no_retry():
        return None

    admission = asyncio.create_task(
        hub.admit(
            thread_id=thread_id,
            prepare=resistant_prepare,
            execute=execute,
            eligibility_loader=no_retry,
        )
    )
    await prepare_started.wait()
    await hub.stop(thread_id)
    release_prepare.set()

    with pytest.raises(asyncio.CancelledError):
        await admission
    assert execute_called is False
    lock = await asyncio.wait_for(hub.acquire_mutation_lease(thread_id), timeout=1)
    await lock.release()
    await hub.shutdown()


async def test_shutdown_closes_new_admission(run_hub: _TestThreadRunHub) -> None:
    hub = run_hub
    thread_id = run_hub.test_thread_id

    async def no_retry():
        return None

    await hub.shutdown()
    with pytest.raises(RuntimeError, match="admission is closed"):
        await hub.admit(
            thread_id=thread_id,
            prepare=lambda _session: asyncio.sleep(0),
            execute=lambda *_args: asyncio.sleep(0),
            eligibility_loader=no_retry,
        )


async def test_generation_waits_for_response_acknowledgement(
    run_hub: _TestThreadRunHub,
) -> None:
    hub = run_hub
    thread_id = run_hub.test_thread_id
    started = asyncio.Event()
    release = asyncio.Event()
    prepared = PreparedChatRun(
        thread_id=thread_id,
        human_message_id=uuid4(),
        turn_id=uuid4(),
        agent_input={"messages": []},
        context=_pdf_chat_context(project_id=str(uuid4())),
        canonical_base=CanonicalRunBase.initial(),
    )

    async def no_retry():
        return None

    async def execute(*_args) -> None:
        started.set()
        await release.wait()

    admission = await hub.admit(
        thread_id=thread_id,
        prepare=lambda session: _prepare_durable_admission(session, prepared),
        execute=execute,
        eligibility_loader=no_retry,
        wait_for_response_ack=True,
    )
    await asyncio.sleep(0)
    assert not started.is_set()
    admission.acknowledge_response()
    await asyncio.wait_for(started.wait(), timeout=1)
    release.set()
    await hub.shutdown()


async def test_cancelled_admission_waiter_cancels_precommit_preparation(
    run_hub: _TestThreadRunHub,
) -> None:
    hub = run_hub
    thread_id = run_hub.test_thread_id
    preparing = asyncio.Event()
    release = asyncio.Event()
    executed = False

    async def prepare(session: AsyncSession):
        preparing.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            await release.wait()
        prepared = PreparedChatRun(
            thread_id=thread_id,
            human_message_id=uuid4(),
            turn_id=uuid4(),
            agent_input={"messages": []},
            context=_pdf_chat_context(project_id=str(uuid4())),
            canonical_base=CanonicalRunBase.initial(),
        )
        return await _prepare_durable_admission(session, prepared)

    async def execute(*_args):
        nonlocal executed
        executed = True

    async def no_retry():
        return None

    waiter = asyncio.create_task(
        hub.admit(
            thread_id=thread_id,
            prepare=prepare,
            execute=execute,
            eligibility_loader=no_retry,
        )
    )
    await preparing.wait()
    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter
    release.set()
    await hub.shutdown()
    assert executed is False


async def test_subscribe_rebases_buffer_after_initial_snapshot_barrier(
    run_hub: _TestThreadRunHub,
) -> None:
    hub = run_hub
    thread_id = run_hub.test_thread_id
    loader_started = asyncio.Event()
    release_loader = asyncio.Event()
    calls = 0

    async def slow_loader():
        nonlocal calls
        calls += 1
        if calls == 1:
            loader_started.set()
            await release_loader.wait()
        return None

    async def no_retry():
        return None

    subscription_task = asyncio.create_task(hub.subscribe(thread_id, slow_loader))
    await loader_started.wait()
    prepared = PreparedChatRun(
        thread_id=thread_id,
        human_message_id=uuid4(),
        turn_id=uuid4(),
        agent_input={"messages": []},
        context=_pdf_chat_context(project_id=str(uuid4())),
        canonical_base=CanonicalRunBase.initial(),
    )

    async def execute(_prepared, _publish, reserve, committed) -> None:
        await reserve()
        await committed()

    await hub.admit(
        thread_id=thread_id,
        prepare=lambda session: _prepare_durable_admission(session, prepared),
        execute=execute,
        eligibility_loader=no_retry,
    )
    barrier = await hub.acquire_mutation_lease(thread_id)
    await barrier.release()
    release_loader.set()
    subscription = await subscription_task
    events = subscription.events()
    initial = await anext(events)
    assert initial.type == "thread.run.snapshot"
    assert initial.snapshot.status == "completed"
    try:
        later = await asyncio.wait_for(anext(events), timeout=0.05)
    except TimeoutError:
        pass
    else:
        assert later.sequence > initial.sequence


async def test_evicted_thread_cannot_be_recreated_by_subscription(
    run_hub: _TestThreadRunHub,
) -> None:
    hub = run_hub
    thread_id = run_hub.test_thread_id
    await hub.evict(thread_id)

    async def no_retry():
        return None

    with pytest.raises(ThreadNotFoundError):
        await hub.subscribe(thread_id, no_retry)


async def test_cancellation_resistant_executor_remains_fenced_until_termination(
    monkeypatch,
    run_hub: _TestThreadRunHub,
) -> None:
    monkeypatch.setattr("app.chat.runs.hub.HUB_CLEANUP_TIMEOUT_SECONDS", 0.01)
    hub = run_hub
    thread_id = run_hub.test_thread_id
    cancellation_seen = asyncio.Event()
    executor_started = asyncio.Event()
    release_executor = asyncio.Event()
    late_effects: list[str] = []
    prepared = PreparedChatRun(
        thread_id=thread_id,
        human_message_id=uuid4(),
        turn_id=uuid4(),
        agent_input={"messages": []},
        context=_pdf_chat_context(project_id=str(uuid4())),
        canonical_base=CanonicalRunBase.initial(),
    )

    async def resistant_execute(_prepared, publish, _reserve, _committed) -> None:
        executor_started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancellation_seen.set()
            await release_executor.wait()
        # The hub callback is the retained executor's cancellation fence: it
        # must reject work from an owner whose Stop has already been accepted.
        await publish(StartChunk(messageId=str(uuid4())))
        late_effects.append("persisted")

    async def no_retry():
        return None

    await hub.admit(
        thread_id=thread_id,
        prepare=lambda session: _prepare_durable_admission(session, prepared),
        execute=resistant_execute,
        eligibility_loader=no_retry,
    )
    await executor_started.wait()
    await hub.stop(thread_id)
    await asyncio.wait_for(cancellation_seen.wait(), timeout=1)

    with pytest.raises(ChatTurnConflictError):
        await hub.admit(
            thread_id=thread_id,
            prepare=lambda session: _prepare_durable_admission(session, prepared),
            execute=resistant_execute,
            eligibility_loader=no_retry,
        )

    release_executor.set()
    reacquired = await asyncio.wait_for(
        hub.acquire_mutation_lease(thread_id), timeout=1
    )
    await reacquired.release()
    assert late_effects == []
    await hub.shutdown()


async def test_reconnect_snapshot_materializes_rich_live_assistant_state(
    run_hub: _TestThreadRunHub,
) -> None:
    hub = run_hub
    thread_id = run_hub.test_thread_id
    assistant_id = uuid4()
    published = asyncio.Event()
    release = asyncio.Event()
    prepared = PreparedChatRun(
        thread_id=thread_id,
        human_message_id=uuid4(),
        turn_id=uuid4(),
        agent_input={"messages": []},
        context=_pdf_chat_context(project_id=str(uuid4())),
        canonical_base=CanonicalRunBase.initial(),
    )

    async def execute(_prepared, publish, _reserve, _committed) -> None:
        await publish(StartChunk(messageId=str(assistant_id)))
        await publish(TextStartChunk(id="text-1"))
        await publish(TextDeltaChunk(id="text-1", delta="Answer"))
        await publish(ReasoningStartChunk(id="reasoning-1"))
        await publish(ReasoningDeltaChunk(id="reasoning-1", delta="Private"))
        await publish(
            ToolInputAvailableChunk(
                toolCallId="call-1",
                toolName="search",
                input={"query": "q"},
            )
        )
        await publish(
            ToolOutputAvailableChunk(toolCallId="call-1", output={"count": 1})
        )
        await publish(
            ToolInputAvailableChunk(
                toolCallId="call-2",
                toolName="search",
                input={"query": "broken"},
            )
        )
        await publish(
            ToolOutputErrorChunk(toolCallId="call-2", errorText="search failed")
        )
        await publish(
            DataStatementSearchSourceChunk(
                id="source-1",
                data={
                    "toolCallId": "call-1",
                    "document_id": "doc-1",
                    "document_title": "Paper",
                    "statement_index": 1,
                    "name": "Result",
                    "targets": [],
                },
            )
        )
        published.set()
        await release.wait()

    async def no_retry():
        return None

    await hub.admit(
        thread_id=thread_id,
        prepare=lambda session: _prepare_durable_admission(session, prepared),
        execute=execute,
        eligibility_loader=no_retry,
    )
    await published.wait()
    subscription = await hub.subscribe(thread_id, no_retry)
    assistant = subscription.initial.snapshot.assistant
    assert assistant is not None
    assert assistant.id == assistant_id
    parts = [part.model_dump(by_alias=True) for part in assistant.parts]
    assert [part["type"] for part in parts] == [
        "text",
        "reasoning",
        "tool-search",
        "tool-search",
        "data-statement-search-source",
    ]
    assert parts[0]["text"] == "Answer"
    assert parts[1]["text"] == "Private"
    assert parts[2]["state"] == "output-available"
    assert parts[3]["state"] == "output-error"
    assert parts[3]["errorText"] == "search failed"
    assert parts[4]["data"]["document_id"] == "doc-1"

    events = subscription.events()
    await anext(events)
    release.set()
    while True:
        terminal = await asyncio.wait_for(anext(events), timeout=1)
        if terminal.type == "thread.run.completed":
            break
    assert terminal.snapshot.assistant is None
    await events.aclose()
    lock = await hub.acquire_mutation_lease(thread_id)
    await lock.release()
    await hub.shutdown()


async def test_shutdown_waits_for_cancellation_resistant_orphan_cleanup(
    monkeypatch,
    run_hub: _TestThreadRunHub,
) -> None:
    monkeypatch.setattr("app.chat.runs.hub.HUB_CLEANUP_TIMEOUT_SECONDS", 0.01)
    hub = run_hub
    thread_id = run_hub.test_thread_id
    started = asyncio.Event()
    release = asyncio.Event()
    prepared = PreparedChatRun(
        thread_id=thread_id,
        human_message_id=uuid4(),
        turn_id=uuid4(),
        agent_input={"messages": []},
        context=_pdf_chat_context(project_id=str(uuid4())),
        canonical_base=CanonicalRunBase.initial(),
    )

    async def resistant_execute(_prepared, _publish, _reserve, _committed) -> None:
        started.set()
        while not release.is_set():
            try:
                await release.wait()
            except asyncio.CancelledError:
                continue

    async def no_retry():
        return None

    await hub.admit(
        thread_id=thread_id,
        prepare=lambda session: _prepare_durable_admission(session, prepared),
        execute=resistant_execute,
        eligibility_loader=no_retry,
    )
    await started.wait()
    await hub.stop(thread_id)
    shutdown = asyncio.create_task(hub.shutdown())
    await asyncio.sleep(0.02)
    assert not shutdown.done()

    release.set()
    await asyncio.wait_for(shutdown, timeout=1)
    lock = await asyncio.wait_for(hub.acquire_mutation_lease(thread_id), timeout=1)
    await lock.release()


async def test_shutdown_tracks_settled_run_until_retry_eligibility_finishes(
    run_hub: _TestThreadRunHub,
) -> None:
    hub = run_hub
    thread_id = run_hub.test_thread_id
    eligibility_started = asyncio.Event()
    eligibility_cancelled = asyncio.Event()
    release_eligibility = asyncio.Event()
    eligibility_finished = asyncio.Event()
    prepared = PreparedChatRun(
        thread_id=thread_id,
        human_message_id=uuid4(),
        turn_id=uuid4(),
        agent_input={"messages": []},
        context=_pdf_chat_context(project_id=str(uuid4())),
        canonical_base=CanonicalRunBase.initial(),
    )

    async def resistant_eligibility():
        eligibility_started.set()
        try:
            await release_eligibility.wait()
        except asyncio.CancelledError:
            eligibility_cancelled.set()
            await release_eligibility.wait()
        eligibility_finished.set()
        return None

    async def execute(_prepared, _publish, reserve, committed) -> None:
        await reserve()
        await committed()

    await hub.admit(
        thread_id=thread_id,
        prepare=lambda session: _prepare_durable_admission(session, prepared),
        execute=execute,
        eligibility_loader=resistant_eligibility,
    )
    await asyncio.wait_for(eligibility_started.wait(), timeout=1)

    # Settlement has already cleared the visible owner and released the turn
    # lock, but shutdown must still retain and drain its eligibility child.
    lock = await asyncio.wait_for(hub.acquire_mutation_lease(thread_id), timeout=1)
    await lock.release()
    shutdown = asyncio.create_task(hub.shutdown())
    await asyncio.wait_for(eligibility_cancelled.wait(), timeout=1)
    assert not shutdown.done()

    release_eligibility.set()
    await asyncio.wait_for(shutdown, timeout=1)
    assert eligibility_finished.is_set()


async def test_shutdown_gate_suppresses_late_settlement_eligibility(
    run_hub: _TestThreadRunHub,
) -> None:
    hub = run_hub
    thread_id = run_hub.test_thread_id
    started = asyncio.Event()
    release = asyncio.Event()
    eligibility_called = False
    prepared = PreparedChatRun(
        thread_id=thread_id,
        human_message_id=uuid4(),
        turn_id=uuid4(),
        agent_input={"messages": []},
        context=_pdf_chat_context(project_id=str(uuid4())),
        canonical_base=CanonicalRunBase.initial(),
    )

    async def resistant_execute(_prepared, _publish, _reserve, _committed) -> None:
        started.set()
        try:
            await release.wait()
        except asyncio.CancelledError:
            await release.wait()

    async def eligibility():
        nonlocal eligibility_called
        eligibility_called = True
        return None

    await hub.admit(
        thread_id=thread_id,
        prepare=lambda session: _prepare_durable_admission(session, prepared),
        execute=resistant_execute,
        eligibility_loader=eligibility,
    )
    await started.wait()
    shutdown = asyncio.create_task(hub.shutdown())
    await asyncio.sleep(0)
    release.set()
    await asyncio.wait_for(shutdown, timeout=1)
    assert eligibility_called is False


async def test_stale_coalesced_projection_is_rejected_outside_global_mutex(
    monkeypatch,
    run_hub: _TestThreadRunHub,
) -> None:
    monkeypatch.setattr("app.chat.runs.hub.SNAPSHOT_COALESCE_SECONDS", 0)
    hub = run_hub
    thread_id = run_hub.test_thread_id
    assistant_id = uuid4()
    initial_ready = asyncio.Event()
    publish_second = asyncio.Event()
    publish_third = asyncio.Event()
    release = asyncio.Event()
    lock_states: list[bool] = []
    prepared = PreparedChatRun(
        thread_id=thread_id,
        human_message_id=uuid4(),
        turn_id=uuid4(),
        agent_input={"messages": []},
        context=_pdf_chat_context(project_id=str(uuid4())),
        canonical_base=CanonicalRunBase.initial(),
    )

    async def execute(_prepared, publish, _reserve, _committed) -> None:
        await publish(StartChunk(messageId=str(assistant_id)))
        await publish(TextStartChunk(id="text-1"))
        await publish(TextDeltaChunk(id="text-1", delta="A"))
        initial_ready.set()
        await publish_second.wait()
        await publish(TextDeltaChunk(id="text-1", delta="B"))
        await publish_third.wait()
        await publish(TextDeltaChunk(id="text-1", delta="C"))
        await release.wait()

    async def no_retry():
        return None

    await hub.admit(
        thread_id=thread_id,
        prepare=lambda session: _prepare_durable_admission(session, prepared),
        execute=execute,
        eligibility_loader=no_retry,
    )
    await initial_ready.wait()
    subscription = await hub.subscribe(thread_id, no_retry)
    assert subscription.initial.snapshot.assistant.parts[0].text == "A"

    from app.chat.runs import hub as hub_module

    original_read = hub_module._AssistantProjection.read

    def read_and_queue_mutation(projection):
        lock_states.append(hub._mutex.locked())
        publish_third.set()
        return original_read(projection)

    monkeypatch.setattr(
        hub_module._AssistantProjection, "read", read_and_queue_mutation
    )
    events = subscription.events()
    await anext(events)
    publish_second.set()
    snapshot = await asyncio.wait_for(anext(events), timeout=1)
    assert snapshot.snapshot.assistant.parts[0].text == "ABC"
    assert lock_states and lock_states == [False] * len(lock_states)

    await events.aclose()
    release.set()
    lock = await hub.acquire_mutation_lease(thread_id)
    await lock.release()
    await hub.shutdown()
