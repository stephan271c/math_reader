from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock
from uuid import UUID, uuid4

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from app.chat.enums import ChatMessageRole
from app.chat.exceptions import ChatTurnConflictError, ThreadNotFoundError
from app.chat.repository import ChatRepository
from app.chat.runs import coordinator as coordinator_module
from app.chat.runs.coordinator import (
    EditRunCommand,
    RegenerateRunCommand,
    SubmitRunCommand,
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
from app.chat.streaming.protocol import StartChunk, TextDeltaChunk, TextStartChunk
from tests.app.chat_agent_helpers import _pdf_chat_context
from tests.app.factories import AppTestFactory


_PUBLIC_RUN_ERROR = "The assistant response failed."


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
    subscription = await coordinator.subscribe(thread_id, _ineligible)
    events = subscription.events()
    event = await anext(events)
    if event.activity != "idle":
        while event.type != "thread.run.idle":
            event = await asyncio.wait_for(anext(events), timeout=1)
    await events.aclose()


async def _publish_empty_assistant(publish) -> None:
    assistant_id = uuid4()
    await publish(StartChunk(messageId=str(assistant_id)))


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

    await coordinator.ensure_threads_inactive((thread_id,))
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

    async def execute(_prepared, publish, notify) -> None:
        started.set()
        await release.wait()
        await _publish_empty_assistant(publish)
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


async def test_command_cancellation_before_admission_does_not_cancel_retained_task(
    coordinator: ThreadRunCoordinator,
    app_factory: AppTestFactory,
    session_factory,
) -> None:
    _, thread_id = await app_factory.create_thread()
    prepared = _prepared(thread_id)
    preparation_started = asyncio.Event()
    release_preparation = asyncio.Event()
    execution_finished = asyncio.Event()

    async def prepare(session: AsyncSession) -> PreparedChatRun:
        preparation_started.set()
        await release_preparation.wait()
        return await _prepare_durable(session, prepared)

    async def execute(_prepared, publish, notify) -> None:
        await _publish_empty_assistant(publish)
        await notify()
        execution_finished.set()

    request = asyncio.create_task(
        coordinator.admit(
            thread_id=thread_id,
            command=SubmitRunCommand(prepared.human_message_id),
            prepare=prepare,
            execute=execute,
            eligibility_loader=_ineligible,
        )
    )
    await preparation_started.wait()
    request.cancel()
    with pytest.raises(asyncio.CancelledError):
        await request

    release_preparation.set()
    await asyncio.wait_for(execution_finished.wait(), timeout=1)
    await _wait_until_quiescent(coordinator, thread_id)
    async with session_factory() as session:
        persisted = await ChatRepository(session).get_message_by_role(
            thread_id=thread_id,
            message_id=prepared.human_message_id,
            role=ChatMessageRole.human,
        )
    assert persisted is not None
    await coordinator.shutdown()


async def test_executor_return_without_durable_commit_fails_and_releases_thread(
    coordinator: ThreadRunCoordinator,
    app_factory: AppTestFactory,
    session_factory,
) -> None:
    _, thread_id = await app_factory.create_thread()
    prepared = _prepared(thread_id)
    subscription = await coordinator.subscribe(thread_id, _ineligible)
    events = subscription.events()

    async def return_without_commit(_prepared, _publish, _notify) -> None:
        return

    async def commit_followup(_prepared, _publish, notify) -> None:
        await notify()

    try:
        initial = await anext(events)
        assert initial.activity == "idle"

        admission = await _admit(coordinator, prepared, return_without_commit)
        assert admission.thread_id == thread_id
        assert admission.human_message_id == prepared.human_message_id

        observed = []
        while not observed or observed[-1].type != "thread.run.idle":
            observed.append(await asyncio.wait_for(anext(events), timeout=1))

        failure, idle = observed[-2:]
        assert failure.type == "thread.run.failed"
        assert failure.error == _PUBLIC_RUN_ERROR
        assert idle.type == "thread.run.idle"
        assert idle.error == _PUBLIC_RUN_ERROR
        assert failure.run_id == idle.run_id

        async with session_factory() as session:
            messages = await ChatRepository(session).list_messages(thread_id)
        assert [message.role for message in messages] == [ChatMessageRole.human]

        followup = _prepared(thread_id)
        followup_admission = await _admit(coordinator, followup, commit_followup)
        assert followup_admission.human_message_id == followup.human_message_id
        await _wait_until_quiescent(coordinator, thread_id)
    finally:
        await events.aclose()
        await coordinator.shutdown()


async def test_exact_inflight_submit_replay_joins_one_admission_and_execution(
    coordinator: ThreadRunCoordinator,
    app_factory: AppTestFactory,
) -> None:
    _, thread_id = await app_factory.create_thread()
    prepared = _prepared(thread_id)
    preparation_started = asyncio.Event()
    release_preparation = asyncio.Event()
    execution_count = 0

    async def prepare(session: AsyncSession) -> PreparedChatRun:
        preparation_started.set()
        await release_preparation.wait()
        return await _prepare_durable(session, prepared)

    async def execute(_prepared, publish, notify) -> None:
        nonlocal execution_count
        execution_count += 1
        await _publish_empty_assistant(publish)
        await notify()

    async def admit() -> object:
        return await coordinator.admit(
            thread_id=thread_id,
            command=SubmitRunCommand(prepared.human_message_id),
            prepare=prepare,
            execute=execute,
            eligibility_loader=_ineligible,
        )

    first = asyncio.create_task(admit())
    await preparation_started.wait()
    replay = asyncio.create_task(admit())
    release_preparation.set()
    first_admission, replay_admission = await asyncio.gather(first, replay)

    assert first_admission == replay_admission
    await _wait_until_quiescent(coordinator, thread_id)
    assert execution_count == 1
    await coordinator.shutdown()


async def test_committed_submit_replay_ignores_later_thread_state(
    coordinator: ThreadRunCoordinator,
    app_factory: AppTestFactory,
    session_factory,
) -> None:
    _, thread_id = await app_factory.create_thread()
    prepared = _prepared(thread_id)

    async def execute(_prepared, publish, notify) -> None:
        await _publish_empty_assistant(publish)
        await notify()

    original = await _admit(coordinator, prepared, execute)
    await _wait_until_quiescent(coordinator, thread_id)
    async with session_factory() as session:
        await ChatRepository(session).create_message(
            thread_id=thread_id,
            role=ChatMessageRole.human,
            content="Later mutable state",
            message_id=uuid4(),
            turn_id=uuid4(),
        )
        await session.commit()

    prepare = AsyncMock(side_effect=AssertionError("replay prepared a new run"))
    replay_execute = AsyncMock()
    replay = await coordinator.admit(
        thread_id=thread_id,
        command=SubmitRunCommand(prepared.human_message_id),
        prepare=prepare,
        execute=replay_execute,
        eligibility_loader=_ineligible,
    )

    assert replay == original
    prepare.assert_not_awaited()
    replay_execute.assert_not_awaited()
    await coordinator.shutdown()


async def test_committed_submit_replay_returns_while_later_run_is_active(
    coordinator: ThreadRunCoordinator,
    app_factory: AppTestFactory,
) -> None:
    _, thread_id = await app_factory.create_thread()
    original_prepared = _prepared(thread_id)

    async def complete(_prepared, publish, notify) -> None:
        await _publish_empty_assistant(publish)
        await notify()

    original = await _admit(coordinator, original_prepared, complete)
    await _wait_until_quiescent(coordinator, thread_id)

    later_prepared = _prepared(thread_id)
    later_started = asyncio.Event()
    release_later = asyncio.Event()

    async def block_later(_prepared, publish, notify) -> None:
        later_started.set()
        await release_later.wait()
        await _publish_empty_assistant(publish)
        await notify()

    await _admit(coordinator, later_prepared, block_later)
    await asyncio.wait_for(later_started.wait(), timeout=1)

    try:
        prepare = AsyncMock(side_effect=AssertionError("canonical replay prepared"))
        execute = AsyncMock()
        replay = await coordinator.admit(
            thread_id=thread_id,
            command=SubmitRunCommand(original_prepared.human_message_id),
            prepare=prepare,
            execute=execute,
            eligibility_loader=_ineligible,
        )

        assert replay == original
        prepare.assert_not_awaited()
        execute.assert_not_awaited()
    finally:
        release_later.set()
        await _wait_until_quiescent(coordinator, thread_id)
        await coordinator.shutdown()


async def test_submit_identity_reuse_in_another_thread_or_role_is_controlled(
    coordinator: ThreadRunCoordinator,
    app_factory: AppTestFactory,
    session_factory,
) -> None:
    _, first_thread = await app_factory.create_thread()
    _, second_thread = await app_factory.create_thread()
    human_id = uuid4()
    assistant_id = uuid4()
    async with session_factory() as session:
        repository = ChatRepository(session)
        await repository.create_message(
            thread_id=first_thread,
            role=ChatMessageRole.human,
            content="Scoped human",
            message_id=human_id,
            turn_id=uuid4(),
        )
        await repository.create_message(
            thread_id=first_thread,
            role=ChatMessageRole.ai,
            content="Scoped assistant",
            message_id=assistant_id,
            turn_id=uuid4(),
        )
        await session.commit()

    with pytest.raises(ThreadNotFoundError):
        await coordinator.admit(
            thread_id=second_thread,
            command=SubmitRunCommand(human_id),
            prepare=AsyncMock(),
            execute=AsyncMock(),
            eligibility_loader=_ineligible,
        )
    with pytest.raises(ChatTurnConflictError):
        await coordinator.admit(
            thread_id=first_thread,
            command=SubmitRunCommand(assistant_id),
            prepare=AsyncMock(),
            execute=AsyncMock(),
            eligibility_loader=_ineligible,
        )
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

    async def first_execute(_prepared, publish, notify) -> None:
        first_started.set()
        await release.wait()
        await _publish_empty_assistant(publish)
        await notify()

    async def second_execute(_prepared, publish, notify) -> None:
        second_started.set()
        await _publish_empty_assistant(publish)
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


async def test_local_chat_mutation_rejects_active_thread_without_waiting(
    coordinator: ThreadRunCoordinator,
    app_factory: AppTestFactory,
) -> None:
    _, thread_id = await app_factory.create_thread()
    prepared = _prepared(thread_id)
    started = asyncio.Event()
    release = asyncio.Event()

    async def execute(_prepared, _publish, notify) -> None:
        started.set()
        await release.wait()
        await notify()

    active_events = None
    reconnect_events = None
    try:
        await _admit(coordinator, prepared, execute)
        await started.wait()
        active_subscription = await coordinator.subscribe(thread_id, _ineligible)
        active_events = active_subscription.events()
        active_status = await anext(active_events)
        assert active_status.activity == "running"
        assert active_status.active_run_id is not None
        state_before = coordinator._states[thread_id]

        async with coordinator.local_chat_mutation():
            with pytest.raises(ChatTurnConflictError):
                await coordinator.ensure_threads_inactive((thread_id,))
            with pytest.raises(ChatTurnConflictError):
                await coordinator.remove_threads_runtime((thread_id,))

        assert coordinator._states[thread_id] is state_before
        assert active_subscription.closed is False
        reconnect = await coordinator.subscribe(thread_id, _ineligible)
        reconnect_events = reconnect.events()
        reconnect_status = await anext(reconnect_events)
        assert reconnect_status.activity == "running"
        assert reconnect_status.active_run_id == active_status.active_run_id

        release.set()
        await _wait_until_quiescent(coordinator, thread_id)
    finally:
        release.set()
        if active_events is not None:
            await active_events.aclose()
        if reconnect_events is not None:
            await reconnect_events.aclose()
        await coordinator.shutdown()


async def test_cancelled_local_mutation_waiter_releases_the_single_guard(
    coordinator: ThreadRunCoordinator,
) -> None:
    held = coordinator.local_chat_mutation()
    await held.__aenter__()
    attempted = asyncio.Event()

    async def wait_for_guard() -> None:
        attempted.set()
        async with coordinator.local_chat_mutation():
            pass

    waiter = asyncio.create_task(wait_for_guard())
    await attempted.wait()
    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter
    await held.__aexit__(None, None, None)

    async with asyncio.timeout(1):
        async with coordinator.local_chat_mutation():
            pass
    await coordinator.shutdown()


async def test_deleted_runtime_is_forgotten_without_poisoning_the_thread_id(
    coordinator: ThreadRunCoordinator,
    app_factory: AppTestFactory,
) -> None:
    _, thread_id = await app_factory.create_thread()
    old_subscription = await coordinator.subscribe(thread_id, _ineligible)
    old_events = old_subscription.events()
    replacement_events = None
    internal_secret = "sk-coordinator-internal-secret-8f422"

    async def fail_after_admission(_prepared, _publish, _notify) -> None:
        raise RuntimeError(f"distinctive coordinator failure: {internal_secret}")

    try:
        initial = await anext(old_events)
        assert initial.activity == "idle"
        assert initial.error is None
        await _admit(coordinator, _prepared(thread_id), fail_after_admission)

        failure = None
        idle = None
        while True:
            event = await asyncio.wait_for(anext(old_events), timeout=1)
            if event.type == "thread.run.failed":
                failure = event
            if event.type == "thread.run.idle":
                idle = event
                break
        assert failure is not None
        assert idle is not None
        assert failure.error == _PUBLIC_RUN_ERROR
        assert idle.error == _PUBLIC_RUN_ERROR
        assert internal_secret not in failure.model_dump_json()
        assert internal_secret not in idle.model_dump_json()

        async with coordinator.local_chat_mutation():
            await coordinator.ensure_threads_inactive((thread_id,))
            await coordinator.remove_threads_runtime((thread_id,))

        with pytest.raises(StopAsyncIteration):
            await asyncio.wait_for(anext(old_events), timeout=1)
        replacement = await coordinator.subscribe(thread_id, _ineligible)
        replacement_events = replacement.events()
        replacement_initial = await anext(replacement_events)
        assert replacement_initial.activity == "idle"
        assert replacement_initial.active_run_id is None
        assert replacement_initial.error is None
    finally:
        await old_events.aclose()
        if replacement_events is not None:
            await replacement_events.aclose()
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

    async def execute(_prepared, _publish, _notify) -> None:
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
    exit_count = 0

    class SuspendedSessionExit:
        def __init__(self) -> None:
            self.session = session_factory()

        async def __aenter__(self):
            return await self.session.__aenter__()

        async def __aexit__(self, exc_type, exc, traceback) -> None:
            nonlocal exit_count
            exit_count += 1
            if exit_count == 2:
                exit_started.set()
                try:
                    await release_exit.wait()
                finally:
                    await self.session.__aexit__(exc_type, exc, traceback)
                return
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

    async def execute(_prepared, _publish, _notify) -> None:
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


async def test_committed_assistant_wins_stop_and_success_becomes_idle(
    coordinator: ThreadRunCoordinator,
    app_factory: AppTestFactory,
) -> None:
    _, thread_id = await app_factory.create_thread()
    prepared = _prepared(thread_id)
    committed = asyncio.Event()
    release = asyncio.Event()

    async def execute(_prepared, publish, notify) -> None:
        await _publish_empty_assistant(publish)
        await notify()
        committed.set()
        await release.wait()

    subscription = await coordinator.subscribe(thread_id, _ineligible)
    events = subscription.events()
    await anext(events)
    await _admit(coordinator, prepared, execute)
    await committed.wait()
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

    async def execute(_prepared, publish, notify) -> None:
        await publish(StartChunk(messageId=str(assistant_id)))
        await publish(TextStartChunk(id="text-1"))
        await publish(TextDeltaChunk(id="text-1", delta="Answer"))
        await publish(TextDeltaChunk(id="text-1", delta=" later"))
        await release.wait()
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

    async def next_execute(_prepared, publish, notify) -> None:
        await _publish_empty_assistant(publish)
        await notify()

    await _admit(coordinator, _prepared(thread_id), next_execute)
    next_events = []
    while len(next_events) < 5:
        event = await asyncio.wait_for(anext(events), timeout=1)
        if not next_events and event.type == "thread.run.idle":
            continue
        next_events.append(event)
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

    async def execute(_prepared, publish, notify) -> None:
        await publish(StartChunk(messageId=str(assistant_id)))
        await publish(TextStartChunk(id="text-1"))
        await publish(TextDeltaChunk(id="text-1", delta="missed"))
        initial_chunks_published.set()
        await publish_later.wait()
        await publish(TextDeltaChunk(id="text-1", delta=" later"))
        later_published.set()
        await release.wait()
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

    async def execute(_prepared, publish, notify) -> None:
        await _publish_empty_assistant(publish)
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

    async def execute(_prepared, publish, notify) -> None:
        await _publish_empty_assistant(publish)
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

    async def resistant(_prepared, _publish, _notify) -> None:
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
    with pytest.raises(RuntimeError, match="coordination is closed"):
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

    async def cooperative(_prepared, _publish, _notify) -> None:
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
        async with coordinator.local_chat_mutation():
            pass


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
