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
from app.chat.runs.events import MAX_PENDING_SEMANTIC_EVENTS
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
from app.chat.streaming.protocol import (
    ReasoningDeltaChunk,
    ReasoningStartChunk,
    StartChunk,
    TextDeltaChunk,
    TextStartChunk,
    ToolInputAvailableChunk,
    ToolOutputErrorChunk,
)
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

    async def execute(_prepared, _publish, reserve, notify) -> None:
        started.set()
        await release.wait()
        await reserve()
        await notify()
        committed.set()

    admission = await _admit(coordinator, prepared, execute)
    assert admission.thread_id == thread_id
    assert admission.human_message_id == prepared.human_message_id
    await asyncio.wait_for(started.wait(), timeout=1)

    subscription = await coordinator.subscribe(thread_id, _ineligible)
    events = subscription.events()
    assert (await anext(events)).snapshot.status == "running"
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

    async def first_execute(_prepared, _publish, reserve, notify) -> None:
        first_started.set()
        await release.wait()
        await reserve()
        await notify()

    async def second_execute(_prepared, _publish, reserve, notify) -> None:
        second_started.set()
        await reserve()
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

    async def execute(_prepared, _publish, reserve, notify) -> None:
        started.set()
        await release.wait()
        await reserve()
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
    assert reconnect.initial.snapshot.status == "cancelled"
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
    assert (await anext(events)).snapshot.status == "running"

    await coordinator.stop(thread_id)

    cancelled = await asyncio.wait_for(anext(events), timeout=1)
    assert cancelled.type == "thread.run.cancelled"
    assert cancelled.snapshot.status == "cancelled"
    execute.assert_not_awaited()

    await asyncio.wait_for(eligibility_refreshed.wait(), timeout=1)
    refreshed = await asyncio.wait_for(anext(events), timeout=1)
    assert refreshed.type == "thread.run.snapshot"
    assert refreshed.snapshot.status == "cancelled"
    assert refreshed.snapshot.regeneration.availability == "eligible"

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
    assert (await anext(events)).snapshot.status == "idle"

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
        observed and observed[-1].snapshot.regeneration.availability == "eligible"
    ):
        observed.append(await asyncio.wait_for(anext(events), timeout=1))

    cancelled = [event for event in observed if event.type == "thread.run.cancelled"]
    assert len(cancelled) == 1
    assert cancelled[0].snapshot.status == "cancelled"
    assert all(event.snapshot.status != "idle" for event in observed)
    assert eligibility_refreshed.is_set()
    assert observed[-1].type == "thread.run.snapshot"
    assert observed[-1].snapshot.status == "cancelled"

    await events.aclose()
    await coordinator.shutdown()


async def test_commit_reservation_wins_stop_and_success_becomes_idle_snapshot(
    coordinator: ThreadRunCoordinator,
    app_factory: AppTestFactory,
) -> None:
    _, thread_id = await app_factory.create_thread()
    prepared = _prepared(thread_id)
    reserved = asyncio.Event()
    release = asyncio.Event()

    async def execute(_prepared, _publish, reserve, notify) -> None:
        await reserve()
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
    while len(observed) < 3:
        event = await asyncio.wait_for(anext(events), timeout=1)
        observed.append(event)
        if event.type == "thread.run.snapshot" and event.snapshot.status == "idle":
            break
    assert any(event.type == "thread.messages.changed" for event in observed)
    assert observed[-1].type == "thread.run.snapshot"
    assert observed[-1].snapshot.status == "idle"
    assert all(event.type != "thread.run.cancelled" for event in observed)
    await events.aclose()
    await coordinator.shutdown()


async def test_completion_fences_inflight_live_snapshot_before_canonical_events(
    monkeypatch: pytest.MonkeyPatch,
    coordinator: ThreadRunCoordinator,
    app_factory: AppTestFactory,
) -> None:
    _, thread_id = await app_factory.create_thread()
    prepared = _prepared(thread_id)
    assistant_id = uuid4()
    publisher_started = asyncio.Event()
    publisher_cancelled = asyncio.Event()
    release_commit = asyncio.Event()
    original_publish = coordinator._publish_live_snapshot

    async def blocked_publish(active, revision, watermark) -> None:
        publisher_started.set()
        try:
            await asyncio.Event().wait()
        finally:
            publisher_cancelled.set()
        await original_publish(active, revision, watermark)

    monkeypatch.setattr(coordinator, "_publish_live_snapshot", blocked_publish)

    async def execute(_prepared, publish, reserve, notify) -> None:
        await publish(StartChunk(messageId=str(assistant_id)))
        await publish(TextStartChunk(id="text-1"))
        await publish(TextDeltaChunk(id="text-1", delta="Answer"))
        await release_commit.wait()
        await reserve()
        await notify()

    subscription = await coordinator.subscribe(thread_id, _ineligible)
    events = subscription.events()
    assert (await anext(events)).snapshot.status == "idle"
    await _admit(coordinator, prepared, execute)
    await asyncio.wait_for(publisher_started.wait(), timeout=1)
    release_commit.set()
    await asyncio.wait_for(publisher_cancelled.wait(), timeout=1)
    await _wait_until_quiescent(coordinator, thread_id)

    observed = []
    while not (
        observed
        and observed[-1].type == "thread.run.snapshot"
        and observed[-1].snapshot.status == "idle"
    ):
        observed.append(await asyncio.wait_for(anext(events), timeout=1))

    assert any(event.type == "thread.messages.changed" for event in observed)
    assert all(event.snapshot.assistant is None for event in observed)
    await events.aclose()
    await coordinator.shutdown()


async def test_stop_discards_projection_and_fences_inflight_live_snapshot(
    monkeypatch: pytest.MonkeyPatch,
    coordinator: ThreadRunCoordinator,
    app_factory: AppTestFactory,
) -> None:
    _, thread_id = await app_factory.create_thread()
    prepared = _prepared(thread_id)
    publisher_started = asyncio.Event()
    publisher_cancelled = asyncio.Event()

    async def blocked_publish(_active, _revision, _watermark) -> None:
        publisher_started.set()
        try:
            await asyncio.Event().wait()
        finally:
            publisher_cancelled.set()

    monkeypatch.setattr(coordinator, "_publish_live_snapshot", blocked_publish)

    async def execute(_prepared, publish, _reserve, _notify) -> None:
        await publish(StartChunk(messageId=str(uuid4())))
        await publish(TextStartChunk(id="text-1"))
        await publish(TextDeltaChunk(id="text-1", delta="Discard me"))
        await asyncio.Event().wait()

    subscription = await coordinator.subscribe(thread_id, _ineligible)
    events = subscription.events()
    assert (await anext(events)).snapshot.status == "idle"
    await _admit(coordinator, prepared, execute)
    await asyncio.wait_for(publisher_started.wait(), timeout=1)
    await coordinator.stop(thread_id)
    await asyncio.wait_for(publisher_cancelled.wait(), timeout=1)

    observed = []
    while not (observed and observed[-1].type == "thread.run.cancelled"):
        observed.append(await asyncio.wait_for(anext(events), timeout=1))

    assert observed[-1].snapshot.status == "cancelled"
    assert all(event.snapshot.assistant is None for event in observed)
    await events.aclose()
    await coordinator.shutdown()


async def test_failure_discards_projection_and_fences_inflight_live_snapshot(
    monkeypatch: pytest.MonkeyPatch,
    coordinator: ThreadRunCoordinator,
    app_factory: AppTestFactory,
) -> None:
    _, thread_id = await app_factory.create_thread()
    prepared = _prepared(thread_id)
    publisher_started = asyncio.Event()
    publisher_cancelled = asyncio.Event()

    async def blocked_publish(_active, _revision, _watermark) -> None:
        publisher_started.set()
        try:
            await asyncio.Event().wait()
        finally:
            publisher_cancelled.set()

    monkeypatch.setattr(coordinator, "_publish_live_snapshot", blocked_publish)

    async def execute(_prepared, publish, _reserve, _notify) -> None:
        await publish(StartChunk(messageId=str(uuid4())))
        await publish(TextStartChunk(id="text-1"))
        await publish(TextDeltaChunk(id="text-1", delta="Discard me"))
        await publisher_started.wait()
        raise RuntimeError("generation failed")

    subscription = await coordinator.subscribe(thread_id, _ineligible)
    events = subscription.events()
    assert (await anext(events)).snapshot.status == "idle"
    await _admit(coordinator, prepared, execute)
    await asyncio.wait_for(publisher_cancelled.wait(), timeout=1)

    observed = []
    while not (observed and observed[-1].type == "thread.run.failed"):
        observed.append(await asyncio.wait_for(anext(events), timeout=1))

    assert observed[-1].snapshot.status == "failed"
    assert all(event.snapshot.assistant is None for event in observed)
    await events.aclose()
    await coordinator.shutdown()


async def test_reconnect_materializes_complete_live_assistant_projection(
    coordinator: ThreadRunCoordinator,
    app_factory: AppTestFactory,
) -> None:
    _, thread_id = await app_factory.create_thread()
    prepared = _prepared(thread_id)
    assistant_id = uuid4()
    published = asyncio.Event()
    continue_generation = asyncio.Event()
    later_published = asyncio.Event()
    release = asyncio.Event()

    async def execute(_prepared, publish, reserve, notify) -> None:
        await publish(StartChunk(messageId=str(assistant_id)))
        await publish(TextStartChunk(id="text-1"))
        await publish(TextDeltaChunk(id="text-1", delta="Answer"))
        await publish(ReasoningStartChunk(id="reasoning-1"))
        await publish(ReasoningDeltaChunk(id="reasoning-1", delta="Private"))
        await publish(
            ToolInputAvailableChunk(
                toolCallId="tool-1",
                toolName="search",
                input={"query": "q"},
            )
        )
        await publish(ToolOutputErrorChunk(toolCallId="tool-1", errorText="failed"))
        published.set()
        await continue_generation.wait()
        await publish(TextDeltaChunk(id="text-1", delta=" later"))
        later_published.set()
        await release.wait()
        await reserve()
        await notify()

    await _admit(coordinator, prepared, execute)
    await published.wait()
    subscription = await coordinator.subscribe(thread_id, _ineligible)
    snapshot = subscription.initial.snapshot
    assert snapshot.status == "running"
    assert snapshot.assistant is not None
    assert snapshot.assistant.id == assistant_id
    assert [part.type for part in snapshot.assistant.parts] == [
        "text",
        "reasoning",
        "tool-search",
    ]
    assert snapshot.assistant.parts[0].text == "Answer"
    assert snapshot.assistant.parts[1].text == "Private"
    assert snapshot.assistant.parts[2].state == "output-error"
    events = subscription.events()
    assert (await anext(events)).snapshot == snapshot
    continue_generation.set()
    await asyncio.wait_for(later_published.wait(), timeout=1)
    updated = await asyncio.wait_for(anext(events), timeout=1)
    assert updated.type == "thread.run.snapshot"
    assert updated.snapshot.assistant is not None
    assert updated.snapshot.assistant.parts[0].text == "Answer later"
    await events.aclose()
    release.set()
    await _wait_until_quiescent(coordinator, thread_id)
    await coordinator.shutdown()


async def test_initial_snapshot_precedes_events_published_during_materialization(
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

    async def execute(_prepared, _publish, reserve, notify) -> None:
        await reserve()
        await notify()

    await _admit(coordinator, prepared, execute)
    await _wait_until_quiescent(coordinator, thread_id)
    release_loader.set()
    subscription = await subscribing
    events = subscription.events()
    initial = await anext(events)
    assert initial.type == "thread.run.snapshot"
    assert initial.snapshot.status == "idle"
    later = await asyncio.wait_for(anext(events), timeout=1)
    assert later.type == "thread.messages.changed"
    await events.aclose()
    await coordinator.shutdown()


async def test_cancelled_initial_eligibility_load_aborts_subscription(
    monkeypatch: pytest.MonkeyPatch,
    coordinator: ThreadRunCoordinator,
    app_factory: AppTestFactory,
) -> None:
    _, thread_id = await app_factory.create_thread()
    loader_started = asyncio.Event()
    loader_cancelled = asyncio.Event()
    abort_effects: list[bool] = []
    original_abort = coordinator._events.abort_subscription_locked

    def abort_subscription(thread_id, mailbox) -> None:
        original_abort(thread_id, mailbox)
        abort_effects.append(mailbox.closed)

    monkeypatch.setattr(
        coordinator._events,
        "abort_subscription_locked",
        abort_subscription,
    )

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
    assert abort_effects == [True]
    await coordinator.shutdown()


async def test_slow_subscriber_retirement_does_not_cancel_runs(
    coordinator: ThreadRunCoordinator,
    app_factory: AppTestFactory,
) -> None:
    _, thread_id = await app_factory.create_thread()
    slow = await coordinator.subscribe(thread_id, _ineligible)

    async def execute(_prepared, _publish, reserve, notify) -> None:
        await reserve()
        await notify()

    for _ in range(MAX_PENDING_SEMANTIC_EVENTS + 1):
        await _admit(coordinator, _prepared(thread_id), execute)
        await _wait_until_quiescent(coordinator, thread_id)

    received = [event async for event in slow.events()]
    assert received[0].type == "thread.run.snapshot"
    reconnect = await coordinator.subscribe(thread_id, _ineligible)
    assert reconnect.initial.snapshot.status == "idle"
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
    assert (
        eligible_subscription.initial.snapshot.regeneration.availability == "eligible"
    )
    assert (
        eligible_subscription.initial.snapshot.regeneration.target.human_message_id
        == human_id
    )
    await eligible_subscription.events().aclose()

    ineligible_subscription = await coordinator.subscribe(thread_id, _ineligible)
    assert (
        ineligible_subscription.initial.snapshot.regeneration.availability
        == "ineligible"
    )
    await ineligible_subscription.events().aclose()

    async def unavailable():
        raise RuntimeError("database unavailable")

    unavailable_subscription = await coordinator.subscribe(thread_id, unavailable)
    assert (
        unavailable_subscription.initial.snapshot.regeneration.availability
        == "unavailable"
    )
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
