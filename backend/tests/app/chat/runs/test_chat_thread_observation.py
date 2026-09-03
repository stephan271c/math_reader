from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator
import json
from pathlib import Path
from typing import Any, Literal, cast
from uuid import UUID, uuid4

import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from starlette.requests import Request

import app.chat.streaming.response as response_module
from app.chat.agent.checkpoint_preflight import RetainedCheckpointPreflightError
from app.chat.enums import ChatMessageRole
from app.chat.repository import ChatRepository
from app.chat.routes import (
    RESUMABLE_STREAM_ID_HEADER,
    _sample_chat_thread_observation,
    observe_chat_thread,
    resume_chat_response_stream,
)
from app.chat.runs.execution import RetainedChatRunExecution
from app.chat.runs.retained import RetainedChatRunManager
from app.chat.runs.service import CanonicalRunBase, PreparedChatRun
from app.chat.schemas import ChatThreadObservation
from app.chat.streaming.protocol import StartChunk, StreamChunk
from tests.app.chat_agent_helpers import _prepared_pdf_chat_context
from tests.app.chat_message_test_support import list_persisted_chat_messages
from tests.app.chat_streaming_helpers import (
    _CountingStreamingChatModel,
    _GatedStreamingChatModel,
    _direct_request,
    _direct_stream_response,
    _install_test_pdf_chat_agent,
    _message_stream_part,
    _new_thread,
    _submit_body,
)
from tests.app.factories import AppTestFactory


_CONTRACT_FIXTURES = Path(__file__).resolve().parents[3] / "fixtures" / "chat_ui_stream"


def _public_history_content(message: dict[str, Any]) -> str:
    if message["role"] == ChatMessageRole.human:
        return cast(str, message["text"])
    return "".join(
        cast(str, part["text"]) for part in message["parts"] if part["type"] == "text"
    )


async def test_checkpoint_preflight_degradation_keeps_history_readable(
    client,
    app,
    app_factory: AppTestFactory,
) -> None:
    _, thread_id = await app_factory.create_thread()
    await app_factory.seed_messages(
        thread_id,
        [(ChatMessageRole.human, "Persisted readable question")],
    )
    app.state.pdf_chat_agent = None
    app.state.pdf_chat_checkpoint_history = None
    app.state.pdf_chat_checkpoint_forker = None
    app.state.pdf_chat_checkpoint_preflight_failure = RetainedCheckpointPreflightError(
        "retained checkpoint is unavailable"
    )

    history = await client.get(f"/api/v1/chat/threads/{thread_id}/messages")
    mutation = await client.post(
        f"/api/v1/chat/threads/{thread_id}/stream",
        json=_submit_body("Mutation must be rejected"),
    )

    assert history.status_code == 200
    assert [message["text"] for message in history.json()["messages"]] == [
        "Persisted readable question"
    ]
    assert mutation.status_code == 409
    assert mutation.json()["error"]["code"] == "chat_checkpoint_unavailable"
    assert "Stored chat history remains readable" in mutation.json()["error"]["message"]


class _PreparationAuthority:
    async def prepare_stream(self, *, thread_id, prepare):
        prepared = await prepare(cast(AsyncSession, object()))
        assert prepared.thread_id == thread_id
        return prepared


class _PartialThenTerminalAgent:
    """Expose real UI bytes before a controlled provider terminal outcome."""

    def __init__(self, outcome: Literal["failure", "cancelled"]) -> None:
        self.outcome = outcome
        self.release = asyncio.Event()
        self.closed = asyncio.Event()

    async def aseed_turn_input(
        self,
        agent_input: object,
        config: dict,
    ) -> dict:
        del agent_input
        stored = {**config, "configurable": dict(config["configurable"])}
        stored["configurable"]["checkpoint_id"] = str(uuid4())
        return stored

    async def astream(
        self,
        agent_input: object,
        *,
        config: dict,
        context: dict,
        stream_mode: object,
        version: str,
    ):
        del agent_input, config, context, stream_mode, version
        try:
            yield _message_stream_part("ephemeral partial")
            await self.release.wait()
            if self.outcome == "failure":
                raise RuntimeError("controlled provider failure")
            raise AssertionError("cancelled provider unexpectedly resumed")
        finally:
            self.closed.set()


async def _open_observation(app, thread_id: UUID):
    request = Request(
        {
            "type": "http",
            "method": "GET",
            "path": f"/api/v1/chat/threads/{thread_id}/observation",
            "headers": [],
            "app": app,
        }
    )
    return await observe_chat_thread(thread_id, request)


async def _next_observation(response) -> ChatThreadObservation:
    event = await asyncio.wait_for(anext(response.body_iterator), timeout=1)
    assert isinstance(event, str)
    return ChatThreadObservation.model_validate_json(
        event.removeprefix("data: ").strip()
    )


async def _wait_for_observation(
    response,
    *,
    activity: Literal["idle", "running"],
    canonical_revision: int,
) -> ChatThreadObservation:
    for _ in range(8):
        observation = await _next_observation(response)
        if (
            observation.activity == activity
            and observation.canonical_revision == canonical_revision
        ):
            return observation
    raise AssertionError(
        f"observation did not reach {activity} at revision {canonical_revision}"
    )


async def _read_through_partial_delta(response) -> bytes:
    chunks: list[bytes] = []
    for _ in range(8):
        chunk = await asyncio.wait_for(anext(response.body_iterator), timeout=1)
        assert isinstance(chunk, bytes)
        chunks.append(chunk)
        if b'"type":"text-delta"' in chunk:
            return b"".join(chunks)
    raise AssertionError("retained stream did not expose a partial text delta")


async def test_shared_frontend_lifecycle_contract_matches_real_first_turn(
    client,
    app,
) -> None:
    contract = json.loads((_CONTRACT_FIXTURES / "runtime-lifecycle.json").read_text())
    thread = await _new_thread(client, "Frontend lifecycle contract")
    thread_id = UUID(thread["id"])
    initial_history = await client.get(f"/api/v1/chat/threads/{thread_id}/messages")
    assert initial_history.status_code == 200
    assert initial_history.json()["canonical_revision"] == 0
    assert initial_history.json()["messages"] == []

    observation_response = await _open_observation(app, thread_id)
    response = None
    try:
        observations = [await _next_observation(observation_response)]
        model = _GatedStreamingChatModel()
        _install_test_pdf_chat_agent(app, model=model)
        prompt = "Contract first turn"
        response = await _direct_stream_response(
            app,
            thread_id,
            _submit_body(prompt),
        )
        stream_id = UUID(response.headers[RESUMABLE_STREAM_ID_HEADER])
        await asyncio.wait_for(model.started[(prompt, 1)].wait(), timeout=1)
        observations.append(
            await _wait_for_observation(
                observation_response,
                activity="running",
                canonical_revision=1,
            )
        )
        partial_bytes = await _read_through_partial_delta(response)
        confirmed_cursor = len(partial_bytes)
        assert partial_bytes.endswith(b"\n\n")
        resumed = await resume_chat_response_stream(
            thread_id=thread_id,
            stream_id=stream_id,
            request=_direct_request(app, request_id="req-frontend-contract"),
            cursor=confirmed_cursor,
        )
        assert resumed.status_code == 200
        await resumed.body_iterator.aclose()

        model.release[prompt].set()
        remaining = b"".join([chunk async for chunk in response.body_iterator])
        completed_stream = partial_bytes + remaining
        observations.append(
            await _wait_for_observation(
                observation_response,
                activity="idle",
                canonical_revision=2,
            )
        )
        final_history = await client.get(f"/api/v1/chat/threads/{thread_id}/messages")
        assert final_history.status_code == 200
        normalized = {
            "first_turn_promotion": {
                "created_thread_owns_history": initial_history.request.url.path.endswith(
                    f"/{thread_id}/messages"
                ),
                "created_thread_owns_observation": True,
                "created_thread_owns_stream": response.status_code == 200,
            },
            "observations": [
                observation.model_dump(mode="json") for observation in observations
            ],
            "retained_cursor": {
                "accepted_at_complete_record_boundary": resumed.status_code == 200,
                "confirmed_cursor_is_positive_utf8_bytes": confirmed_cursor > 0,
                "method": "GET",
            },
            "completion": {
                "canonical_revision": final_history.json()["canonical_revision"],
                "history_roles": [
                    message["role"] for message in final_history.json()["messages"]
                ],
                "terminal_record": "data: [DONE]\n\n"
                if completed_stream.endswith(b"data: [DONE]\n\n")
                else "missing",
            },
        }
        assert normalized == contract
    finally:
        await observation_response.body_iterator.aclose()
        if response is not None:
            await response.body_iterator.aclose()


def _prepared(thread_id: UUID, project_id: UUID) -> PreparedChatRun:
    return PreparedChatRun(
        thread_id=thread_id,
        human_message_id=uuid4(),
        turn_id=uuid4(),
        agent_input={"messages": []},
        context=_prepared_pdf_chat_context(project_id=project_id),
        canonical_base=CanonicalRunBase.initial(),
    )


async def _start_blocked(
    manager: RetainedChatRunManager,
    prepared: PreparedChatRun,
    release: asyncio.Event,
):
    async def prepare(_session: AsyncSession) -> PreparedChatRun:
        return prepared

    async def stream(
        _prepared: PreparedChatRun,
        _execution: RetainedChatRunExecution,
    ) -> AsyncGenerator[StreamChunk, None]:
        yield StartChunk(messageId=str(uuid4()))
        await release.wait()

    return await manager.start(
        thread_id=prepared.thread_id,
        project_id=prepared.context.project_id,
        request_id="observation-test",
        prepare=prepare,
        stream_factory=stream,
    )


async def test_snapshot_retries_when_run_starts_during_sql_read(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project_id, thread_id = await app_factory.create_thread()
    manager = RetainedChatRunManager(_PreparationAuthority())
    sql_read_started = asyncio.Event()
    release_sql_read = asyncio.Event()
    original = ChatRepository.get_canonical_revision
    calls = 0

    async def paused_revision_read(self, sampled_thread_id):
        nonlocal calls
        calls += 1
        revision = await original(self, sampled_thread_id)
        if calls == 1:
            sql_read_started.set()
            await release_sql_read.wait()
        return revision

    monkeypatch.setattr(
        ChatRepository,
        "get_canonical_revision",
        paused_revision_read,
    )
    snapshot_task = asyncio.create_task(
        _sample_chat_thread_observation(
            manager=manager,
            session_factory=session_factory,
            thread_id=thread_id,
        )
    )
    await sql_read_started.wait()
    producer_release = asyncio.Event()
    admitted = await _start_blocked(
        manager,
        _prepared(thread_id, project_id),
        producer_release,
    )
    release_sql_read.set()

    _, observation = await snapshot_task
    assert calls == 2
    assert observation.activity == "running"
    assert observation.canonical_revision == 0

    producer_release.set()
    _ = b"".join([chunk async for chunk in admitted.reader])
    await manager.shutdown()


async def test_idle_snapshot_retries_to_include_revision_committed_before_settlement(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project_id, thread_id = await app_factory.create_thread()
    manager = RetainedChatRunManager(_PreparationAuthority())
    producer_release = asyncio.Event()
    admitted = await _start_blocked(
        manager,
        _prepared(thread_id, project_id),
        producer_release,
    )
    sql_read_started = asyncio.Event()
    release_sql_read = asyncio.Event()
    original = ChatRepository.get_canonical_revision
    calls = 0

    async def stale_first_revision_read(self, sampled_thread_id):
        nonlocal calls
        calls += 1
        revision = await original(self, sampled_thread_id)
        if calls == 1:
            sql_read_started.set()
            await release_sql_read.wait()
        return revision

    monkeypatch.setattr(
        ChatRepository,
        "get_canonical_revision",
        stale_first_revision_read,
    )
    snapshot_task = asyncio.create_task(
        _sample_chat_thread_observation(
            manager=manager,
            session_factory=session_factory,
            thread_id=thread_id,
        )
    )
    await sql_read_started.wait()
    async with session_factory() as session:
        await ChatRepository(session).advance_canonical_revision(thread_id)
        await session.commit()
    producer_release.set()
    _ = b"".join([chunk async for chunk in admitted.reader])
    release_sql_read.set()

    _, observation = await snapshot_task
    assert calls == 2
    assert observation.activity == "idle"
    assert observation.canonical_revision == 1
    await manager.shutdown()


async def test_process_restart_preserves_revision_and_reports_idle(
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    _, thread_id = await app_factory.create_thread()
    async with session_factory() as session:
        await ChatRepository(session).advance_canonical_revision(thread_id)
        await session.commit()

    restarted_manager = RetainedChatRunManager(_PreparationAuthority())
    _, observation = await _sample_chat_thread_observation(
        manager=restarted_manager,
        session_factory=session_factory,
        thread_id=thread_id,
    )

    assert observation.activity == "idle"
    assert observation.canonical_revision == 1
    await restarted_manager.shutdown()


async def test_observation_disconnect_does_not_lose_another_readers_next_snapshot(
    app,
    app_factory: AppTestFactory,
) -> None:
    project_id, thread_id = await app_factory.create_thread()
    manager = app.state.retained_chat_run_manager
    producer_release = asyncio.Event()
    admitted = await _start_blocked(
        manager,
        _prepared(thread_id, project_id),
        producer_release,
    )
    request = Request(
        {
            "type": "http",
            "method": "GET",
            "path": f"/api/v1/chat/threads/{thread_id}/observation",
            "headers": [],
            "app": app,
        }
    )

    response = await observe_chat_thread(thread_id, request)
    other_response = await observe_chat_thread(thread_id, request)
    expected_running = ChatThreadObservation(
        canonical_revision=0,
        activity="running",
    )
    assert await _next_observation(response) == expected_running
    assert await _next_observation(other_response) == expected_running

    await response.body_iterator.aclose()
    await admitted.reader.aclose()
    assert await manager.is_thread_active(thread_id)

    # Settlement happens after the second response sampled but before it enters
    # the generation wait. The condition predicate must observe that change
    # immediately, without any manager-owned subscription cleanup or lost wakeup.
    producer_release.set()
    while await manager.is_thread_active(thread_id):
        await asyncio.sleep(0)
    assert await _next_observation(other_response) == ChatThreadObservation(
        canonical_revision=0,
        activity="idle",
    )
    await other_response.body_iterator.aclose()


async def test_real_persistence_is_public_before_idle_and_wins_racing_stop(
    client,
    app,
    session_factory: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    thread = await _new_thread(client, "Observed persistence ordering")
    thread_id = UUID(thread["id"])
    prompt = "Commit before idle"
    model = _GatedStreamingChatModel()
    _install_test_pdf_chat_agent(app, model=model)
    manager = app.state.retained_chat_run_manager
    observation_response = await _open_observation(app, thread_id)
    final_observation_response = None
    response = None
    stop_task: asyncio.Task[Any] | None = None
    persistence_started = asyncio.Event()
    release_persistence = asyncio.Event()
    settlement_started = asyncio.Event()
    release_settlement = asyncio.Event()
    stop_entered = asyncio.Event()
    original_settle = manager._settle
    original_cancel_active = manager.cancel_active
    original_persist_assistant = response_module.persist_assistant_message

    async def gated_persist_assistant(**kwargs: Any) -> None:
        persistence_started.set()
        await release_persistence.wait()
        await original_persist_assistant(**kwargs)

    async def gated_settle(run, outcome, terminal_bytes, settlement_reason) -> None:
        settlement_started.set()
        await release_settlement.wait()
        await original_settle(run, outcome, terminal_bytes, settlement_reason)

    async def observed_cancel_active(**kwargs):
        stop_entered.set()
        return await original_cancel_active(**kwargs)

    monkeypatch.setattr(manager, "_settle", gated_settle)
    monkeypatch.setattr(manager, "cancel_active", observed_cancel_active)
    monkeypatch.setattr(
        response_module,
        "persist_assistant_message",
        gated_persist_assistant,
    )
    try:
        assert await _next_observation(observation_response) == ChatThreadObservation(
            canonical_revision=0,
            activity="idle",
        )

        response = await _direct_stream_response(
            app,
            thread_id,
            _submit_body(prompt),
        )
        await asyncio.wait_for(model.started[(prompt, 1)].wait(), timeout=1)
        assert await _wait_for_observation(
            observation_response,
            activity="running",
            canonical_revision=1,
        ) == ChatThreadObservation(
            canonical_revision=1,
            activity="running",
        )
        await _read_through_partial_delta(response)
        await response.body_iterator.aclose()
        assert await manager.is_thread_active(thread_id)
        await observation_response.body_iterator.aclose()
        assert await manager.is_thread_active(thread_id)

        model.release[prompt].set()
        await asyncio.wait_for(persistence_started.wait(), timeout=1)

        before_stop = await client.get(f"/api/v1/chat/threads/{thread['id']}/messages")
        assert before_stop.status_code == 200
        assert before_stop.json()["canonical_revision"] == 1
        assert [
            (message["role"], _public_history_content(message))
            for message in before_stop.json()["messages"]
        ] == [(ChatMessageRole.human, prompt)]

        stop_task = asyncio.create_task(
            client.delete(
                f"/api/v1/chat/threads/{thread['id']}/active-stream",
                headers={"X-Request-ID": "req-observed-commit-stop"},
            )
        )
        await asyncio.wait_for(stop_entered.wait(), timeout=1)
        assert not stop_task.done()
        assert await manager.is_thread_active(thread_id)

        release_persistence.set()
        await asyncio.wait_for(settlement_started.wait(), timeout=1)

        # The real assistant transaction, including its revision increment and
        # checkpoint metadata, is independently readable while manager ownership
        # still fences idle observation. No running/revision-2 sample is required.
        assert await manager.is_thread_active(thread_id)
        before_idle = await client.get(f"/api/v1/chat/threads/{thread['id']}/messages")
        assert before_idle.status_code == 200
        assert before_idle.json()["canonical_revision"] == 2
        assert [
            (message["role"], _public_history_content(message))
            for message in before_idle.json()["messages"]
        ] == [
            (ChatMessageRole.human, prompt),
            (ChatMessageRole.ai, "partial"),
        ]

        release_settlement.set()
        stopped = await asyncio.wait_for(stop_task, timeout=1)
        assert stopped.status_code == 204

        final_observation_response = await _open_observation(app, thread_id)
        idle = await _next_observation(final_observation_response)
        assert idle == ChatThreadObservation(
            canonical_revision=2,
            activity="idle",
        )
        history = await client.get(f"/api/v1/chat/threads/{thread['id']}/messages")
        assert history.status_code == 200
        assert history.json()["canonical_revision"] == idle.canonical_revision
        assert history.json() == before_idle.json()

        async with session_factory() as session:
            persisted = await list_persisted_chat_messages(session, thread_id)
        assistant = persisted[-1]
        assert assistant.id == UUID(history.json()["messages"][-1]["id"])
        assert assistant.metadata_json is not None
        exact_checkpoint = (
            await app.state.pdf_chat_checkpoint_history.resolve_canonical_head(
                thread_id=thread_id,
                assistant_message=assistant,
            )
        )
        assert (
            assistant.metadata_json["checkpoint_id"] == exact_checkpoint.checkpoint_id
        )
        assert exact_checkpoint.producer_assistant_run_id == assistant.id
        assert exact_checkpoint.turn_id == assistant.turn_id
    finally:
        release_persistence.set()
        release_settlement.set()
        model.release[prompt].set()
        await observation_response.body_iterator.aclose()
        if final_observation_response is not None:
            await final_observation_response.body_iterator.aclose()
        if response is not None:
            await response.body_iterator.aclose()
        if stop_task is not None and not stop_task.done():
            stop_task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await stop_task


async def test_stop_before_real_persistence_leaves_unanswered_human_revision(
    client,
    app,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    thread = await _new_thread(client, "Observed pre-persistence cancellation")
    thread_id = UUID(thread["id"])
    prompt = "Cancel before persistence"
    model = _GatedStreamingChatModel()
    _install_test_pdf_chat_agent(app, model=model)
    manager = app.state.retained_chat_run_manager
    checkpoint_history = app.state.pdf_chat_checkpoint_history
    observation_response = await _open_observation(app, thread_id)
    final_observation_response = None
    response = None
    checkpoint_started = asyncio.Event()
    checkpoint_cancelled = asyncio.Event()
    release_checkpoint = asyncio.Event()
    persistence_entered = asyncio.Event()
    original_checkpoint_ref = checkpoint_history.canonical_ref_for_completed_assistant
    original_persist_assistant = response_module.persist_assistant_message

    async def gated_checkpoint_ref(**kwargs: Any):
        checkpoint_started.set()
        try:
            await release_checkpoint.wait()
        except asyncio.CancelledError:
            checkpoint_cancelled.set()
            raise
        return await original_checkpoint_ref(**kwargs)

    async def observed_persist_assistant(**kwargs: Any) -> None:
        persistence_entered.set()
        await original_persist_assistant(**kwargs)

    monkeypatch.setattr(
        checkpoint_history,
        "canonical_ref_for_completed_assistant",
        gated_checkpoint_ref,
    )
    monkeypatch.setattr(
        response_module,
        "persist_assistant_message",
        observed_persist_assistant,
    )
    try:
        assert await _next_observation(observation_response) == ChatThreadObservation(
            canonical_revision=0,
            activity="idle",
        )

        response = await _direct_stream_response(
            app,
            thread_id,
            _submit_body(prompt),
        )
        stream_id = response.headers[RESUMABLE_STREAM_ID_HEADER]
        await asyncio.wait_for(model.started[(prompt, 1)].wait(), timeout=1)
        assert await _wait_for_observation(
            observation_response,
            activity="running",
            canonical_revision=1,
        ) == ChatThreadObservation(
            canonical_revision=1,
            activity="running",
        )
        partial_bytes = await _read_through_partial_delta(response)
        assert b"partial" in partial_bytes
        await response.body_iterator.aclose()
        await observation_response.body_iterator.aclose()

        model.release[prompt].set()
        await asyncio.wait_for(checkpoint_started.wait(), timeout=1)
        assert await manager.is_thread_active(thread_id)
        assert not persistence_entered.is_set()

        stopped = await client.delete(
            f"/api/v1/chat/threads/{thread['id']}/active-stream"
        )
        assert stopped.status_code == 204
        await asyncio.wait_for(checkpoint_cancelled.wait(), timeout=1)
        assert not persistence_entered.is_set()
        assert not await manager.is_thread_active(thread_id)

        final_observation_response = await _open_observation(app, thread_id)
        assert await _next_observation(
            final_observation_response
        ) == ChatThreadObservation(
            canonical_revision=1,
            activity="idle",
        )
        history = await client.get(f"/api/v1/chat/threads/{thread['id']}/messages")
        assert history.status_code == 200
        assert history.json()["canonical_revision"] == 1
        assert [
            (message["role"], _public_history_content(message))
            for message in history.json()["messages"]
        ] == [(ChatMessageRole.human, prompt)]
        assert "partial" not in repr(history.json())

        replay = await client.get(
            f"/api/v1/chat/threads/{thread['id']}/streams/{stream_id}",
            params={"cursor": 0},
        )
        assert replay.status_code == 204
        assert replay.content == b""
    finally:
        release_checkpoint.set()
        model.release[prompt].set()
        await observation_response.body_iterator.aclose()
        if final_observation_response is not None:
            await final_observation_response.body_iterator.aclose()
        if response is not None:
            await response.body_iterator.aclose()


@pytest.mark.parametrize("outcome", ["failure", "cancelled"])
async def test_real_partial_non_success_returns_truthful_idle_without_assistant(
    client,
    app,
    outcome: Literal["failure", "cancelled"],
) -> None:
    thread = await _new_thread(client, f"Observed {outcome}")
    thread_id = UUID(thread["id"])
    agent = _PartialThenTerminalAgent(outcome)
    app.state.pdf_chat_agent = agent
    manager = app.state.retained_chat_run_manager
    observation_response = await _open_observation(app, thread_id)
    final_observation_response = None
    response = None
    try:
        assert await _next_observation(observation_response) == ChatThreadObservation(
            canonical_revision=0,
            activity="idle",
        )
        response = await _direct_stream_response(
            app,
            thread_id,
            _submit_body(f"Select {outcome}"),
        )
        stream_id = response.headers[RESUMABLE_STREAM_ID_HEADER]
        await _wait_for_observation(
            observation_response,
            activity="running",
            canonical_revision=1,
        )
        partial_bytes = await _read_through_partial_delta(response)
        assert b"ephemeral partial" in partial_bytes

        # Both network-facing consumers are disposable; losing either one does
        # not express cancellation intent or release producer ownership.
        await response.body_iterator.aclose()
        await observation_response.body_iterator.aclose()
        assert await manager.is_thread_active(thread_id)
        final_observation_response = await _open_observation(app, thread_id)
        assert await _next_observation(
            final_observation_response
        ) == ChatThreadObservation(
            canonical_revision=1,
            activity="running",
        )

        if outcome == "failure":
            agent.release.set()
            await asyncio.wait_for(agent.closed.wait(), timeout=1)
        else:
            stopped = await client.delete(
                f"/api/v1/chat/threads/{thread['id']}/active-stream"
            )
            assert stopped.status_code == 204
            await asyncio.wait_for(agent.closed.wait(), timeout=1)

        idle = await _wait_for_observation(
            final_observation_response,
            activity="idle",
            canonical_revision=1,
        )
        history = await client.get(f"/api/v1/chat/threads/{thread['id']}/messages")
        assert history.status_code == 200
        assert history.json()["canonical_revision"] == idle.canonical_revision
        assert [
            (message["role"], _public_history_content(message))
            for message in history.json()["messages"]
        ] == [(ChatMessageRole.human, f"Select {outcome}")]
        assert "ephemeral partial" not in repr(history.json())
        assert await manager.is_thread_active(thread_id) is False

        replay = await client.get(
            f"/api/v1/chat/threads/{thread['id']}/streams/{stream_id}",
            params={"cursor": 0},
        )
        assert replay.status_code == 204
        assert replay.content == b""
    finally:
        agent.release.set()
        await observation_response.body_iterator.aclose()
        if final_observation_response is not None:
            await final_observation_response.body_iterator.aclose()
        if response is not None:
            await response.body_iterator.aclose()


async def test_fresh_manager_reports_committed_public_history_without_replay(
    client,
    app,
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    _install_test_pdf_chat_agent(app, model=_CountingStreamingChatModel())
    thread = await _new_thread(client, "Restarted observation")
    completed = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/stream",
        json=_submit_body("Survive restart"),
    )
    assert completed.status_code == 200
    old_stream_id = completed.headers[RESUMABLE_STREAM_ID_HEADER]
    history_before = await client.get(f"/api/v1/chat/threads/{thread['id']}/messages")
    revision = history_before.json()["canonical_revision"]
    assert revision == 2

    previous_manager = app.state.retained_chat_run_manager
    await previous_manager.shutdown()
    restarted_manager = RetainedChatRunManager(app.state.chat_mutation_authority)
    app.state.retained_chat_run_manager = restarted_manager
    thread_id = UUID(thread["id"])
    observation_response = await _open_observation(app, thread_id)
    try:
        assert await _next_observation(observation_response) == ChatThreadObservation(
            canonical_revision=revision,
            activity="idle",
        )
        assert not await restarted_manager.is_thread_active(thread_id)

        history_after = await client.get(
            f"/api/v1/chat/threads/{thread['id']}/messages"
        )
        assert history_after.json()["canonical_revision"] == revision
        assert history_after.json() == history_before.json()
        assert [message["role"] for message in history_after.json()["messages"]] == [
            ChatMessageRole.human,
            ChatMessageRole.ai,
        ]

        replay = await client.get(
            f"/api/v1/chat/threads/{thread['id']}/streams/{old_stream_id}",
            params={"cursor": 0},
        )
        assert replay.status_code == 204
        assert replay.content == b""
        async with session_factory() as session:
            persisted = await list_persisted_chat_messages(session, thread_id)
        assert len(persisted) == 2
        assistant = persisted[-1]
        assert assistant.metadata_json is not None
        exact_checkpoint = (
            await app.state.pdf_chat_checkpoint_history.resolve_canonical_head(
                thread_id=thread_id,
                assistant_message=assistant,
            )
        )
        assert (
            assistant.metadata_json["checkpoint_id"] == exact_checkpoint.checkpoint_id
        )
    finally:
        await observation_response.body_iterator.aclose()
