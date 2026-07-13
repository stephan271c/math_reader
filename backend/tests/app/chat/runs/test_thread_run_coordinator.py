from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock
from uuid import UUID, uuid4

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from app.chat.enums import ChatMessageRole
from app.chat.exceptions import ChatTurnConflictError
from app.chat.repository import ChatRepository
from app.chat.runs import coordinator as coordinator_module
from app.chat.runs.coordinator import (
    EditRunCommand,
    RegenerateRunCommand,
    SubmitRunCommand,
    ThreadMutationLease,
    ThreadRunCoordinator,
)
from app.chat.runs.events import MAX_PENDING_EVENTS
from app.chat.runs.message_metadata import EditSelectionKind
from app.chat.runs.regeneration import (
    EligibleRegeneration,
    IneligibleRegeneration,
    RegenerationTarget,
)
from app.chat.runs.replacement import (
    AnsweredRegenerationReplacementPlan,
    ChatMessageUpdatePlan,
    EditReplacementPlan,
)
from app.chat.runs.service import CanonicalRunBase, PreparedChatRun
from app.chat.streaming.mapper import CompletedAssistant
from app.chat.streaming.protocol import StartChunk, TextDeltaChunk, TextStartChunk
from tests.app.chat_agent_helpers import _pdf_chat_context
from tests.app.factories import AppTestFactory


@pytest.fixture
async def coordinator(session_factory) -> ThreadRunCoordinator:
    return ThreadRunCoordinator(session_factory)


async def _ineligible():
    return IneligibleRegeneration()


def _prepared(thread_id: UUID) -> PreparedChatRun:
    return PreparedChatRun(
        thread_id=thread_id,
        human_message_id=uuid4(),
        turn_id=uuid4(),
        agent_input={"messages": []},
        context=_pdf_chat_context(project_id=str(uuid4())),
        canonical_base=CanonicalRunBase.initial(),
    )


async def _prepare_durable(
    session: AsyncSession,
    prepared: PreparedChatRun,
) -> PreparedChatRun:
    await ChatRepository(session).create_message(
        thread_id=prepared.thread_id,
        role=ChatMessageRole.human,
        content="Coordinator test",
        message_id=prepared.human_message_id,
        turn_id=prepared.turn_id,
    )
    return prepared


async def _admit(
    coordinator: ThreadRunCoordinator,
    prepared: PreparedChatRun,
    execute,
    *,
    eligibility_loader=_ineligible,
):
    return await coordinator.admit(
        thread_id=prepared.thread_id,
        command=SubmitRunCommand(prepared.human_message_id),
        prepare=lambda session: _prepare_durable(session, prepared),
        execute=execute,
        eligibility_loader=eligibility_loader,
    )


async def _wait_until_quiescent(
    coordinator: ThreadRunCoordinator,
    thread_id: UUID,
) -> None:
    lease = await coordinator.acquire_mutation_lease(thread_id)
    await lease.release()


async def _reserve_empty_assistant(publish, reserve) -> None:
    assistant_id = uuid4()
    await publish(StartChunk(messageId=str(assistant_id)))
    await reserve(
        CompletedAssistant(
            assistant_message_id=assistant_id,
            emitted_text="",
            persisted_ui_parts=(),
        )
    )


async def test_rejected_admission_owns_nothing_and_rolls_back(
    coordinator: ThreadRunCoordinator,
    app_factory: AppTestFactory,
    session_factory,
) -> None:
    _, thread_id = await app_factory.create_thread()
    prepared = _prepared(thread_id)

    async def reject(_session: AsyncSession):
        raise RuntimeError("preparation failed")

    with pytest.raises(RuntimeError, match="preparation failed"):
        await coordinator.admit(
            thread_id=thread_id,
            command=SubmitRunCommand(prepared.human_message_id),
            prepare=reject,
            execute=lambda *_args: asyncio.sleep(0),
            eligibility_loader=_ineligible,
        )

    lease = await coordinator.acquire_mutation_lease(thread_id)
    await lease.release()
    async with session_factory() as session:
        assert await ChatRepository(session).list_messages(thread_id) == []
    await coordinator.shutdown()


async def test_admission_rejects_replacement_kind_under_wrong_command(
    coordinator: ThreadRunCoordinator,
    app_factory: AppTestFactory,
) -> None:
    _, thread_id = await app_factory.create_thread()
    human_message_id = uuid4()
    turn_id = uuid4()
    edit_prepared = PreparedChatRun(
        thread_id=thread_id,
        human_message_id=human_message_id,
        turn_id=turn_id,
        agent_input={"messages": []},
        context=_pdf_chat_context(project_id=str(uuid4())),
        canonical_base=CanonicalRunBase.initial(),
        replacement_plan=EditReplacementPlan(
            human_message_id=human_message_id,
            turn_id=turn_id,
            delete_message_ids=(),
            human_message_update=ChatMessageUpdatePlan(
                content="Edited",
                metadata_json=None,
            ),
            selection_kind=EditSelectionKind.OMITTED,
        ),
    )

    with pytest.raises(RuntimeError, match="complete command intent"):
        await coordinator.admit(
            thread_id=thread_id,
            command=SubmitRunCommand(human_message_id),
            prepare=lambda session: _prepare_durable(session, edit_prepared),
            execute=lambda *_args: asyncio.sleep(0),
            eligibility_loader=_ineligible,
        )

    submit_prepared = _prepared(thread_id)
    with pytest.raises(RuntimeError, match="complete command intent"):
        await coordinator.admit(
            thread_id=thread_id,
            command=EditRunCommand(submit_prepared.human_message_id),
            prepare=lambda session: _prepare_durable(session, submit_prepared),
            execute=lambda *_args: asyncio.sleep(0),
            eligibility_loader=_ineligible,
        )
    await coordinator.shutdown()


async def test_admission_rejects_regeneration_for_different_assistant_guard(
    coordinator: ThreadRunCoordinator,
    app_factory: AppTestFactory,
) -> None:
    _, thread_id = await app_factory.create_thread()
    human_message_id = uuid4()
    turn_id = uuid4()
    prepared_assistant_id = uuid4()
    prepared = PreparedChatRun(
        thread_id=thread_id,
        human_message_id=human_message_id,
        turn_id=turn_id,
        agent_input={"messages": []},
        context=_pdf_chat_context(project_id=str(uuid4())),
        canonical_base=CanonicalRunBase.initial(),
        replacement_plan=AnsweredRegenerationReplacementPlan(
            human_message_id=human_message_id,
            turn_id=turn_id,
            expected_assistant_message_id=prepared_assistant_id,
        ),
    )

    with pytest.raises(RuntimeError, match="complete command intent"):
        await coordinator.admit(
            thread_id=thread_id,
            command=RegenerateRunCommand(
                human_message_id=human_message_id,
                expected_assistant_message_id=uuid4(),
            ),
            prepare=lambda session: _prepare_durable(session, prepared),
            execute=lambda *_args: asyncio.sleep(0),
            eligibility_loader=_ineligible,
        )
    await coordinator.shutdown()


async def test_admission_rejects_edit_replacement_for_different_human_identity(
    coordinator: ThreadRunCoordinator,
    app_factory: AppTestFactory,
) -> None:
    _, thread_id = await app_factory.create_thread()
    original_human_id = uuid4()
    turn_id = uuid4()
    prepared = PreparedChatRun(
        thread_id=thread_id,
        human_message_id=original_human_id,
        turn_id=turn_id,
        agent_input={"messages": []},
        context=_pdf_chat_context(project_id=str(uuid4())),
        canonical_base=CanonicalRunBase.initial(),
        replacement_plan=EditReplacementPlan(
            human_message_id=original_human_id,
            turn_id=turn_id,
            delete_message_ids=(),
            human_message_update=ChatMessageUpdatePlan(
                content="Edited",
                metadata_json=None,
            ),
            selection_kind=EditSelectionKind.OMITTED,
        ),
    )
    mismatched_human_id = uuid4()
    object.__setattr__(prepared, "human_message_id", mismatched_human_id)

    with pytest.raises(RuntimeError, match="replacement identity"):
        await coordinator.admit(
            thread_id=thread_id,
            command=EditRunCommand(mismatched_human_id),
            prepare=lambda session: _prepare_durable(session, prepared),
            execute=lambda *_args: asyncio.sleep(0),
            eligibility_loader=_ineligible,
        )
    await coordinator.shutdown()


async def test_admission_rejects_regeneration_replacement_for_different_turn_identity(
    coordinator: ThreadRunCoordinator,
    app_factory: AppTestFactory,
) -> None:
    _, thread_id = await app_factory.create_thread()
    human_message_id = uuid4()
    original_turn_id = uuid4()
    expected_assistant_id = uuid4()
    prepared = PreparedChatRun(
        thread_id=thread_id,
        human_message_id=human_message_id,
        turn_id=original_turn_id,
        agent_input={"messages": []},
        context=_pdf_chat_context(project_id=str(uuid4())),
        canonical_base=CanonicalRunBase.initial(),
        replacement_plan=AnsweredRegenerationReplacementPlan(
            human_message_id=human_message_id,
            turn_id=original_turn_id,
            expected_assistant_message_id=expected_assistant_id,
        ),
    )
    object.__setattr__(prepared, "turn_id", uuid4())

    with pytest.raises(RuntimeError, match="replacement identity"):
        await coordinator.admit(
            thread_id=thread_id,
            command=RegenerateRunCommand(
                human_message_id=human_message_id,
                expected_assistant_message_id=expected_assistant_id,
            ),
            prepare=lambda session: _prepare_durable(session, prepared),
            execute=lambda *_args: asyncio.sleep(0),
            eligibility_loader=_ineligible,
        )
    await coordinator.shutdown()


async def test_accepted_command_is_retained_after_command_and_subscriber_disconnect(
    coordinator: ThreadRunCoordinator,
    app_factory: AppTestFactory,
) -> None:
    _, thread_id = await app_factory.create_thread()
    prepared = _prepared(thread_id)
    started = asyncio.Event()
    release = asyncio.Event()
    committed = asyncio.Event()

    async def execute(_prepared, publish, reserve, notify) -> None:
        started.set()
        await release.wait()
        await _reserve_empty_assistant(publish, reserve)
        await notify()
        committed.set()

    admission = await _admit(coordinator, prepared, execute)
    assert admission.thread_id == thread_id
    assert admission.human_message_id == prepared.human_message_id
    await asyncio.wait_for(started.wait(), timeout=1)

    subscription = await coordinator.subscribe(thread_id, _ineligible)
    events = subscription.events()
    initial = await anext(events)
    assert initial.type == "thread.run.status"
    assert initial.activity == "running"
    assert initial.active_run_id is not None
    await events.aclose()

    release.set()
    await asyncio.wait_for(committed.wait(), timeout=1)
    await _wait_until_quiescent(coordinator, thread_id)
    await coordinator.shutdown()


async def test_subscription_close_before_first_event_is_idempotent(
    coordinator: ThreadRunCoordinator,
    app_factory: AppTestFactory,
) -> None:
    _, thread_id = await app_factory.create_thread()
    subscription = await coordinator.subscribe(thread_id, _ineligible)

    await subscription.close()
    await subscription.close()

    assert subscription.closed is True
    assert [event async for event in subscription.events()] == []
    await coordinator.shutdown()


async def test_same_thread_conflicts_but_different_threads_run_concurrently(
    coordinator: ThreadRunCoordinator,
    app_factory: AppTestFactory,
) -> None:
    _, first_thread = await app_factory.create_thread()
    _, second_thread = await app_factory.create_thread()
    first = _prepared(first_thread)
    second = _prepared(second_thread)
    first_started = asyncio.Event()
    second_started = asyncio.Event()
    release = asyncio.Event()

    async def first_execute(_prepared, publish, reserve, notify) -> None:
        first_started.set()
        await release.wait()
        await _reserve_empty_assistant(publish, reserve)
        await notify()

    async def second_execute(_prepared, publish, reserve, notify) -> None:
        second_started.set()
        await _reserve_empty_assistant(publish, reserve)
        await notify()

    await _admit(coordinator, first, first_execute)
    await first_started.wait()
    with pytest.raises(ChatTurnConflictError):
        await _admit(coordinator, _prepared(first_thread), second_execute)

    await _admit(coordinator, second, second_execute)
    await asyncio.wait_for(second_started.wait(), timeout=1)
    await _wait_until_quiescent(coordinator, second_thread)
    release.set()
    await _wait_until_quiescent(coordinator, first_thread)
    await coordinator.shutdown()


async def test_evict_requires_current_lease_and_cannot_dislodge_active_run(
    coordinator: ThreadRunCoordinator,
    app_factory: AppTestFactory,
) -> None:
    _, thread_id = await app_factory.create_thread()
    prepared = _prepared(thread_id)
    started = asyncio.Event()
    release = asyncio.Event()

    async def execute(_prepared, publish, reserve, notify) -> None:
        started.set()
        await release.wait()
        await _reserve_empty_assistant(publish, reserve)
        await notify()

    await _admit(coordinator, prepared, execute)
    await started.wait()
    non_authoritative = ThreadMutationLease(coordinator, thread_id)

    with pytest.raises(RuntimeError, match="active mutation lease"):
        await coordinator.evict(non_authoritative)
    with pytest.raises(ChatTurnConflictError):
        await _admit(coordinator, _prepared(thread_id), execute)

    release.set()
    await _wait_until_quiescent(coordinator, thread_id)
    await coordinator.shutdown()


async def test_cancelled_mutation_lease_release_can_be_retried(
    coordinator: ThreadRunCoordinator,
    app_factory: AppTestFactory,
) -> None:
    _, thread_id = await app_factory.create_thread()
    lease = await coordinator.acquire_mutation_lease(thread_id)

    await coordinator._mutex.acquire()
    try:
        releasing = asyncio.create_task(lease.release())
        await asyncio.sleep(0)
        releasing.cancel()
        with pytest.raises(asyncio.CancelledError):
            await releasing
    finally:
        coordinator._mutex.release()

    assert lease.released is False
    await lease.release()
    assert lease.released is True

    replacement = await asyncio.wait_for(
        coordinator.acquire_mutation_lease(thread_id),
        timeout=1,
    )
    await replacement.release()
    await coordinator.shutdown()


async def test_evict_rejects_stale_foreign_absent_and_non_authoritative_leases(
    coordinator: ThreadRunCoordinator,
    session_factory,
    app_factory: AppTestFactory,
) -> None:
    _, thread_id = await app_factory.create_thread()
    current = await coordinator.acquire_mutation_lease(thread_id)
    non_authoritative = ThreadMutationLease(coordinator, thread_id)

    with pytest.raises(RuntimeError, match="active mutation lease"):
        await coordinator.evict(non_authoritative)

    foreign_coordinator = ThreadRunCoordinator(session_factory)
    foreign = await foreign_coordinator.acquire_mutation_lease(thread_id)
    with pytest.raises(RuntimeError, match="another coordinator"):
        await coordinator.evict(foreign)
    await foreign.release()
    await foreign_coordinator.shutdown()

    absent = ThreadMutationLease(coordinator, uuid4())
    with pytest.raises(RuntimeError, match="active mutation lease"):
        await coordinator.evict(absent)

    await current.release()
    with pytest.raises(RuntimeError, match="active mutation lease"):
        await coordinator.evict(current)

    replacement = await coordinator.acquire_mutation_lease(thread_id)
    await replacement.release()
    await coordinator.shutdown()


async def test_evict_all_validates_every_lease_before_evicting_any_thread(
    coordinator: ThreadRunCoordinator,
    app_factory: AppTestFactory,
) -> None:
    _, first_thread_id = await app_factory.create_thread()
    _, second_thread_id = await app_factory.create_thread()
    first = await coordinator.acquire_mutation_lease(first_thread_id)
    stale_second = await coordinator.acquire_mutation_lease(second_thread_id)
    await stale_second.release()

    with pytest.raises(RuntimeError, match="active mutation lease"):
        await coordinator.evict_all((first, stale_second))

    await first.release()
    replacement = await coordinator.acquire_mutation_lease(first_thread_id)
    await replacement.release()
    await coordinator.shutdown()


async def test_commit_then_evict_rejects_stale_lease_before_commit(
    coordinator: ThreadRunCoordinator,
    app_factory: AppTestFactory,
) -> None:
    _, first_thread_id = await app_factory.create_thread()
    _, second_thread_id = await app_factory.create_thread()
    first = await coordinator.acquire_mutation_lease(first_thread_id)
    second = await coordinator.acquire_mutation_lease(second_thread_id)
    stale_second = ThreadMutationLease(coordinator, second_thread_id)
    commit = AsyncMock()

    with pytest.raises(RuntimeError, match="active mutation lease"):
        await coordinator.commit_then_evict(
            commit=commit,
            leases=(first, stale_second),
        )

    commit.assert_not_awaited()
    await second.release()
    await first.release()
    await coordinator.shutdown()


async def test_commit_then_evict_rejects_foreign_lease_before_commit(
    coordinator: ThreadRunCoordinator,
    session_factory,
    app_factory: AppTestFactory,
) -> None:
    _, first_thread_id = await app_factory.create_thread()
    _, second_thread_id = await app_factory.create_thread()
    first = await coordinator.acquire_mutation_lease(first_thread_id)
    foreign_coordinator = ThreadRunCoordinator(session_factory)
    foreign_second = await foreign_coordinator.acquire_mutation_lease(second_thread_id)
    commit = AsyncMock()

    with pytest.raises(RuntimeError, match="another coordinator"):
        await coordinator.commit_then_evict(
            commit=commit,
            leases=(first, foreign_second),
        )

    commit.assert_not_awaited()
    await foreign_second.release()
    await foreign_coordinator.shutdown()
    await first.release()
    await coordinator.shutdown()


async def test_commit_then_evict_rejects_released_lease_before_commit(
    coordinator: ThreadRunCoordinator,
    app_factory: AppTestFactory,
) -> None:
    _, first_thread_id = await app_factory.create_thread()
    _, second_thread_id = await app_factory.create_thread()
    first = await coordinator.acquire_mutation_lease(first_thread_id)
    released_second = await coordinator.acquire_mutation_lease(second_thread_id)
    await released_second.release()
    commit = AsyncMock()

    with pytest.raises(RuntimeError, match="active mutation lease"):
        await coordinator.commit_then_evict(
            commit=commit,
            leases=(first, released_second),
        )

    commit.assert_not_awaited()
    await first.release()
    await coordinator.shutdown()


async def test_commit_then_evict_rejects_duplicate_lease_before_commit(
    coordinator: ThreadRunCoordinator,
    app_factory: AppTestFactory,
) -> None:
    _, thread_id = await app_factory.create_thread()
    lease = await coordinator.acquire_mutation_lease(thread_id)
    commit = AsyncMock()

    with pytest.raises(RuntimeError, match="active mutation lease"):
        await coordinator.commit_then_evict(
            commit=commit,
            leases=(lease, lease),
        )

    commit.assert_not_awaited()
    await lease.release()
    await coordinator.shutdown()


async def test_stop_keeps_authority_until_cancellation_resistant_executor_settles(
    monkeypatch: pytest.MonkeyPatch,
    coordinator: ThreadRunCoordinator,
    app_factory: AppTestFactory,
) -> None:
    monkeypatch.setattr(coordinator_module, "STOP_SETTLEMENT_TIMEOUT_SECONDS", 0.01)
    _, thread_id = await app_factory.create_thread()
    prepared = _prepared(thread_id)
    started = asyncio.Event()
    cancellation_seen = asyncio.Event()
    release = asyncio.Event()

    async def execute(_prepared, _publish, _reserve, _notify) -> None:
        started.set()
        try:
            await release.wait()
        except asyncio.CancelledError:
            cancellation_seen.set()
            await release.wait()

    await _admit(coordinator, prepared, execute)
    await started.wait()
    await coordinator.stop(thread_id)
    await cancellation_seen.wait()

    with pytest.raises(ChatTurnConflictError):
        await _admit(coordinator, _prepared(thread_id), execute)

    release.set()
    await _wait_until_quiescent(coordinator, thread_id)
    reconnect = await coordinator.subscribe(thread_id, _ineligible)
    assert reconnect.initial.activity == "idle"
    assert reconnect.initial.active_run_id is None
    await reconnect.events().aclose()
    await coordinator.shutdown()


async def test_stop_after_admission_during_session_exit_settles_cancelled_run(
    session_factory,
    app_factory: AppTestFactory,
) -> None:
    exit_started = asyncio.Event()
    release_exit = asyncio.Event()

    class SuspendedSessionExit:
        def __init__(self) -> None:
            self.session = session_factory()

        async def __aenter__(self):
            return await self.session.__aenter__()

        async def __aexit__(self, exc_type, exc, traceback) -> None:
            exit_started.set()
            try:
                await release_exit.wait()
            finally:
                await self.session.__aexit__(exc_type, exc, traceback)

    coordinator = ThreadRunCoordinator(SuspendedSessionExit)
    _, thread_id = await app_factory.create_thread()
    prepared = _prepared(thread_id)
    execute = AsyncMock()
    eligibility_refreshed = asyncio.Event()
    eligible_target = RegenerationTarget(prepared.human_message_id, None)

    async def load_eligibility():
        eligibility_refreshed.set()
        return EligibleRegeneration(eligible_target)

    admitting = asyncio.create_task(
        _admit(
            coordinator,
            prepared,
            execute,
            eligibility_loader=load_eligibility,
        )
    )
    await asyncio.wait_for(exit_started.wait(), timeout=1)
    admission = await asyncio.wait_for(admitting, timeout=1)
    assert admission.human_message_id == prepared.human_message_id

    subscription = await coordinator.subscribe(thread_id, _ineligible)
    events = subscription.events()
    initial = await anext(events)
    assert initial.activity == "running"
    assert initial.active_run_id is not None

    await coordinator.stop(thread_id)

    cancelled = await asyncio.wait_for(anext(events), timeout=1)
    assert cancelled.type == "thread.run.cancelled"
    execute.assert_not_awaited()

    idle = await asyncio.wait_for(anext(events), timeout=1)
    assert idle.type == "thread.run.idle"
    assert idle.regeneration.availability == "unavailable"
    await asyncio.wait_for(eligibility_refreshed.wait(), timeout=1)
    refreshed = await asyncio.wait_for(anext(events), timeout=1)
    assert refreshed.type == "thread.run.idle"
    assert refreshed.regeneration.availability == "eligible"

    await events.aclose()
    await coordinator.shutdown()


async def test_generator_exit_before_commit_settles_cancelled_and_refreshes_eligibility(
    coordinator: ThreadRunCoordinator,
    app_factory: AppTestFactory,
) -> None:
    _, thread_id = await app_factory.create_thread()
    prepared = _prepared(thread_id)
    started = asyncio.Event()
    release = asyncio.Event()
    eligibility_refreshed = asyncio.Event()
    eligible_target = RegenerationTarget(prepared.human_message_id, None)
    retained_task: asyncio.Task | None = None

    async def execute(_prepared, _publish, _reserve, _notify) -> None:
        nonlocal retained_task
        retained_task = asyncio.current_task()
        started.set()
        await release.wait()
        raise GeneratorExit

    async def load_eligibility():
        eligibility_refreshed.set()
        return EligibleRegeneration(eligible_target)

    subscription = await coordinator.subscribe(thread_id, _ineligible)
    events = subscription.events()
    assert (await anext(events)).activity == "idle"

    await _admit(
        coordinator,
        prepared,
        execute,
        eligibility_loader=load_eligibility,
    )
    await asyncio.wait_for(started.wait(), timeout=1)
    assert retained_task is not None

    release.set()
    await asyncio.wait_for(asyncio.shield(retained_task), timeout=1)
    assert retained_task.exception() is None

    observed = []
    while not (
        observed
        and observed[-1].type == "thread.run.idle"
        and observed[-1].regeneration.availability == "eligible"
    ):
        observed.append(await asyncio.wait_for(anext(events), timeout=1))

    cancelled = [event for event in observed if event.type == "thread.run.cancelled"]
    assert len(cancelled) == 1
    assert eligibility_refreshed.is_set()
    assert observed[-1].type == "thread.run.idle"

    await events.aclose()
    await coordinator.shutdown()


async def test_commit_reservation_wins_stop_and_success_becomes_idle(
    coordinator: ThreadRunCoordinator,
    app_factory: AppTestFactory,
) -> None:
    _, thread_id = await app_factory.create_thread()
    prepared = _prepared(thread_id)
    reserved = asyncio.Event()
    release = asyncio.Event()

    async def execute(_prepared, publish, reserve, notify) -> None:
        await _reserve_empty_assistant(publish, reserve)
        reserved.set()
        await release.wait()
        await notify()

    subscription = await coordinator.subscribe(thread_id, _ineligible)
    events = subscription.events()
    await anext(events)
    await _admit(coordinator, prepared, execute)
    await reserved.wait()
    await coordinator.stop(thread_id)
    release.set()

    observed = []
    while True:
        event = await asyncio.wait_for(anext(events), timeout=1)
        observed.append(event)
        if event.type == "thread.run.idle":
            break
    assert any(event.type == "thread.messages.changed" for event in observed)
    assert observed[-1].type == "thread.run.idle"
    assert all(event.type != "thread.run.cancelled" for event in observed)
    await events.aclose()
    await coordinator.shutdown()


async def test_observed_start_receives_ordered_chunks_before_canonical_settlement(
    coordinator: ThreadRunCoordinator,
    app_factory: AppTestFactory,
) -> None:
    _, thread_id = await app_factory.create_thread()
    prepared = _prepared(thread_id)
    assistant_id = uuid4()
    release = asyncio.Event()

    async def execute(_prepared, publish, reserve, notify) -> None:
        await publish(StartChunk(messageId=str(assistant_id)))
        await publish(TextStartChunk(id="text-1"))
        await publish(TextDeltaChunk(id="text-1", delta="Answer"))
        await publish(TextDeltaChunk(id="text-1", delta=" later"))
        await release.wait()
        await reserve(
            CompletedAssistant(
                assistant_message_id=assistant_id,
                emitted_text="Answer later",
                persisted_ui_parts=(),
            )
        )
        await notify()

    subscription = await coordinator.subscribe(thread_id, _ineligible)
    events = subscription.events()
    assert (await anext(events)).activity == "idle"
    await _admit(coordinator, prepared, execute)
    observed = [await asyncio.wait_for(anext(events), timeout=1) for _ in range(6)]
    assert [event.type for event in observed] == [
        "thread.messages.changed",
        "thread.run.started",
        "thread.run.chunk",
        "thread.run.chunk",
        "thread.run.chunk",
        "thread.run.chunk",
    ]
    started = observed[1]
    assert started.assistant_id == assistant_id
    run_ids = {event.run_id for event in observed if hasattr(event, "run_id")}
    assert run_ids == {started.run_id}
    assert [event.chunk.type for event in observed[2:]] == [
        "start",
        "text-start",
        "text-delta",
        "text-delta",
    ]

    release.set()
    assert (await asyncio.wait_for(anext(events), timeout=1)).type == (
        "thread.messages.changed"
    )
    assert (await asyncio.wait_for(anext(events), timeout=1)).type == "thread.run.idle"

    async def next_execute(_prepared, publish, reserve, notify) -> None:
        await _reserve_empty_assistant(publish, reserve)
        await notify()

    await _admit(coordinator, _prepared(thread_id), next_execute)
    next_events = [await asyncio.wait_for(anext(events), timeout=1) for _ in range(5)]
    assert [event.type for event in next_events] == [
        "thread.messages.changed",
        "thread.run.started",
        "thread.run.chunk",
        "thread.messages.changed",
        "thread.run.idle",
    ]
    assert next_events[1].run_id != started.run_id
    await events.aclose()
    await coordinator.shutdown()


async def test_mid_run_attachment_has_no_replay_and_observes_later_settlement(
    coordinator: ThreadRunCoordinator,
    app_factory: AppTestFactory,
) -> None:
    _, thread_id = await app_factory.create_thread()
    prepared = _prepared(thread_id)
    assistant_id = uuid4()
    initial_chunks_published = asyncio.Event()
    publish_later = asyncio.Event()
    later_published = asyncio.Event()
    release = asyncio.Event()

    async def execute(_prepared, publish, reserve, notify) -> None:
        await publish(StartChunk(messageId=str(assistant_id)))
        await publish(TextStartChunk(id="text-1"))
        await publish(TextDeltaChunk(id="text-1", delta="missed"))
        initial_chunks_published.set()
        await publish_later.wait()
        await publish(TextDeltaChunk(id="text-1", delta=" later"))
        later_published.set()
        await release.wait()
        await reserve(
            CompletedAssistant(
                assistant_message_id=assistant_id,
                emitted_text="missed later",
                persisted_ui_parts=(),
            )
        )
        await notify()

    await _admit(coordinator, prepared, execute)
    await initial_chunks_published.wait()
    subscription = await coordinator.subscribe(thread_id, _ineligible)
    events = subscription.events()
    initial = await anext(events)
    assert initial.activity == "running"
    assert initial.active_run_id is not None

    publish_later.set()
    await later_published.wait()
    later = await asyncio.wait_for(anext(events), timeout=1)
    assert later.type == "thread.run.chunk"
    assert later.run_id == initial.active_run_id
    assert later.chunk.type == "text-delta"
    assert later.chunk.delta == " later"

    release.set()
    terminal = [await asyncio.wait_for(anext(events), timeout=1) for _ in range(2)]
    assert [event.type for event in terminal] == [
        "thread.messages.changed",
        "thread.run.idle",
    ]
    await events.aclose()
    await coordinator.shutdown()


async def test_initial_status_capture_cannot_miss_settlement_during_eligibility_load(
    coordinator: ThreadRunCoordinator,
    app_factory: AppTestFactory,
) -> None:
    _, thread_id = await app_factory.create_thread()
    loader_started = asyncio.Event()
    release_loader = asyncio.Event()

    async def slow_ineligible():
        loader_started.set()
        await release_loader.wait()
        return IneligibleRegeneration()

    subscribing = asyncio.create_task(coordinator.subscribe(thread_id, slow_ineligible))
    await loader_started.wait()
    prepared = _prepared(thread_id)

    async def execute(_prepared, publish, reserve, notify) -> None:
        await _reserve_empty_assistant(publish, reserve)
        await notify()

    await _admit(coordinator, prepared, execute)
    await _wait_until_quiescent(coordinator, thread_id)
    release_loader.set()
    subscription = await subscribing
    events = subscription.events()
    initial = await anext(events)
    assert initial.type == "thread.run.status"
    assert initial.activity == "idle"
    assert initial.active_run_id is None
    await events.aclose()
    await coordinator.shutdown()


async def test_cancelled_initial_eligibility_load_opens_no_subscription(
    coordinator: ThreadRunCoordinator,
    app_factory: AppTestFactory,
) -> None:
    _, thread_id = await app_factory.create_thread()
    loader_started = asyncio.Event()
    loader_cancelled = asyncio.Event()

    async def blocked_eligibility():
        loader_started.set()
        try:
            await asyncio.Event().wait()
        finally:
            loader_cancelled.set()

    subscribing = asyncio.create_task(
        coordinator.subscribe(thread_id, blocked_eligibility)
    )
    await asyncio.wait_for(loader_started.wait(), timeout=1)
    subscribing.cancel()
    with pytest.raises(asyncio.CancelledError):
        await subscribing

    await asyncio.wait_for(loader_cancelled.wait(), timeout=1)
    assert coordinator._events._channels == {}
    await coordinator.shutdown()


async def test_slow_subscriber_retirement_does_not_cancel_runs(
    coordinator: ThreadRunCoordinator,
    app_factory: AppTestFactory,
) -> None:
    _, thread_id = await app_factory.create_thread()
    slow = await coordinator.subscribe(thread_id, _ineligible)

    async def execute(_prepared, publish, reserve, notify) -> None:
        await _reserve_empty_assistant(publish, reserve)
        await notify()

    for _ in range(MAX_PENDING_EVENTS + 1):
        await _admit(coordinator, _prepared(thread_id), execute)
        await _wait_until_quiescent(coordinator, thread_id)
        if slow.closed:
            break

    assert slow.closed is True
    received = [event async for event in slow.events()]
    assert [event.type for event in received] == ["thread.run.status"]
    reconnect = await coordinator.subscribe(thread_id, _ineligible)
    assert reconnect.initial.activity == "idle"
    await reconnect.events().aclose()
    await coordinator.shutdown()


async def test_eligibility_distinguishes_eligible_ineligible_and_unavailable(
    coordinator: ThreadRunCoordinator,
    app_factory: AppTestFactory,
) -> None:
    _, thread_id = await app_factory.create_thread()
    human_id = uuid4()

    async def eligible():
        return EligibleRegeneration(RegenerationTarget(human_id, None))

    eligible_subscription = await coordinator.subscribe(thread_id, eligible)
    assert eligible_subscription.initial.regeneration.availability == "eligible"
    assert (
        eligible_subscription.initial.regeneration.target.human_message_id == human_id
    )
    await eligible_subscription.events().aclose()

    ineligible_subscription = await coordinator.subscribe(thread_id, _ineligible)
    assert ineligible_subscription.initial.regeneration.availability == "ineligible"
    await ineligible_subscription.events().aclose()

    async def unavailable():
        raise RuntimeError("database unavailable")

    unavailable_subscription = await coordinator.subscribe(thread_id, unavailable)
    assert unavailable_subscription.initial.regeneration.availability == "unavailable"
    await unavailable_subscription.events().aclose()
    await coordinator.shutdown()


async def test_shutdown_drains_cooperative_runs_and_bounds_contract_violations(
    monkeypatch: pytest.MonkeyPatch,
    session_factory,
    app_factory: AppTestFactory,
) -> None:
    monkeypatch.setattr(
        coordinator_module,
        "SHUTDOWN_SETTLEMENT_TIMEOUT_SECONDS",
        0.01,
    )
    coordinator = ThreadRunCoordinator(session_factory)
    _, thread_id = await app_factory.create_thread()
    prepared = _prepared(thread_id)
    started = asyncio.Event()
    cancellation_seen = asyncio.Event()
    release = asyncio.Event()

    async def resistant(_prepared, _publish, _reserve, _notify) -> None:
        started.set()
        try:
            await release.wait()
        except asyncio.CancelledError:
            cancellation_seen.set()
            await release.wait()

    await _admit(coordinator, prepared, resistant)
    await started.wait()
    with pytest.raises(RuntimeError, match="cooperative settlement timeout"):
        await coordinator.shutdown()
    assert cancellation_seen.is_set()
    with pytest.raises(RuntimeError, match="admission is closed"):
        await _admit(coordinator, _prepared(thread_id), resistant)

    release.set()
    await asyncio.sleep(0)
    await coordinator.shutdown()


async def test_shutdown_cancels_and_drains_supported_cooperative_executor(
    session_factory,
    app_factory: AppTestFactory,
) -> None:
    coordinator = ThreadRunCoordinator(session_factory)
    _, thread_id = await app_factory.create_thread()
    prepared = _prepared(thread_id)
    started = asyncio.Event()
    cancelled = asyncio.Event()

    async def cooperative(_prepared, _publish, _reserve, _notify) -> None:
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    await _admit(coordinator, prepared, cooperative)
    await started.wait()
    await coordinator.shutdown()

    assert cancelled.is_set()
    with pytest.raises(RuntimeError, match="coordination is closed"):
        await coordinator.acquire_mutation_lease(thread_id)


async def test_subscribe_after_shutdown_is_rejected_without_opening_stream(
    monkeypatch: pytest.MonkeyPatch,
    coordinator: ThreadRunCoordinator,
    app_factory: AppTestFactory,
) -> None:
    _, thread_id = await app_factory.create_thread()
    subscription_started = False
    original_begin = coordinator._events.begin_subscription_locked

    def begin_subscription(thread_id):
        nonlocal subscription_started
        subscription_started = True
        return original_begin(thread_id)

    monkeypatch.setattr(
        coordinator._events,
        "begin_subscription_locked",
        begin_subscription,
    )

    await coordinator.shutdown()

    with pytest.raises(RuntimeError, match="coordination is closed"):
        await coordinator.subscribe(thread_id, _ineligible)
    assert subscription_started is False
