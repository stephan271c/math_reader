from __future__ import annotations

import asyncio
from collections import defaultdict
from collections.abc import AsyncIterator
from typing import Any
from uuid import UUID, uuid4

import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from starlette.requests import ClientDisconnect

import app.chat.streaming.response as response_module
import app.chat.runs.service as chat_run_service_module
from app.chat.agent.input_types import PdfTurnAgentInput
from app.chat.enums import ChatMessageRole
from app.chat.exceptions import ChatRunActiveError
from app.chat.routes import (
    RESUMABLE_STREAM_ID_HEADER,
    resume_chat_response_stream,
)
from app.chat.runs.execution import RetainedChatRunOutcome
from app.chat.streaming.protocol import (
    encode_ui_done,
)
from app.chat.streaming.response import (
    ReaderStreamingResponse,
)
from tests.app.chat_streaming_helpers import (
    _CountingStreamingChatModel,
    _GatedStreamingChatModel,
    _cancel_unsettled_task,
    _chat_stream_timing_events,
    _chunk_types,
    _direct_request,
    _direct_stream_response,
    _discard_send,
    _install_test_pdf_chat_agent,
    _messages,
    _new_thread,
    _never_receive,
    _regenerate_body,
    _submit_body,
)


class _ControlledGateAgent:
    def __init__(self) -> None:
        self.started: defaultdict[str, asyncio.Event] = defaultdict(asyncio.Event)
        self.closed: defaultdict[str, asyncio.Event] = defaultdict(asyncio.Event)
        self.release: defaultdict[str, asyncio.Event] = defaultdict(asyncio.Event)
        self.calls: defaultdict[str, int] = defaultdict(int)
        self.call_started: defaultdict[tuple[str, int], asyncio.Event] = defaultdict(
            asyncio.Event
        )
        self.call_closed: defaultdict[tuple[str, int], asyncio.Event] = defaultdict(
            asyncio.Event
        )

    async def aseed_turn_input(
        self,
        agent_input: PdfTurnAgentInput,
        config: dict,
    ) -> dict:
        del agent_input
        stored = {**config, "configurable": dict(config["configurable"])}
        stored["configurable"]["checkpoint_id"] = str(uuid4())
        return stored

    async def astream(
        self,
        agent_input: PdfTurnAgentInput | None,
        *,
        config: dict,
        context: dict,
        stream_mode: object,
        version: str,
    ) -> AsyncIterator[dict]:
        del agent_input, context, stream_mode, version
        thread_id = config["metadata"]["chat_thread_id"]
        self.calls[thread_id] += 1
        call_number = self.calls[thread_id]
        self.call_started[(thread_id, call_number)].set()
        self.started[thread_id].set()
        try:
            await self.release[thread_id].wait()
        finally:
            self.call_closed[(thread_id, call_number)].set()
            self.closed[thread_id].set()
        if False:
            yield {}


def _serve_direct_response(response) -> asyncio.Task[None]:
    scope = {"type": "http", "asgi": {"spec_version": "2.4"}}
    return asyncio.create_task(response(scope, _never_receive, _discard_send))


async def test_producer_completes_and_persists_without_an_attached_consumer(
    client,
    app,
) -> None:
    thread = await _new_thread(client, "Detached completion")
    model = _GatedStreamingChatModel()
    _install_test_pdf_chat_agent(app, model=model)
    response = await _direct_stream_response(
        app,
        UUID(thread["id"]),
        _submit_body("Finish detached"),
    )
    stream_id = UUID(response.headers[RESUMABLE_STREAM_ID_HEADER])
    await asyncio.wait_for(model.started[("Finish detached", 1)].wait(), timeout=1)
    await response.body_iterator.aclose()

    model.release["Finish detached"].set()

    async def wait_for_settlement() -> None:
        while await app.state.retained_chat_run_manager.is_thread_active(
            UUID(thread["id"])
        ):
            await asyncio.sleep(0)

    await asyncio.wait_for(wait_for_settlement(), timeout=1)
    messages = await _messages(client, thread["id"])
    assert messages[0]["parts"] == [
        {
            "id": f"part-{messages[0]['id']}-0",
            "type": "text",
            "text": "Finish detached",
            "state": "done",
        }
    ]
    assert messages[1]["parts"] == [
        {
            "id": f"part-{messages[1]['id']}-0",
            "type": "text",
            "text": "partial",
            "state": "done",
        }
    ]
    missed = await client.get(
        f"/api/v1/chat/threads/{thread['id']}/streams/{stream_id}",
        params={"cursor": 0},
    )
    assert missed.status_code == 204
    assert missed.content == b""


async def test_stop_route_is_idempotent_and_retires_the_stopped_stream(
    client,
    app,
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    thread = await _new_thread(client, "Thread-owned Stop")
    agent = _ControlledGateAgent()
    app.state.pdf_chat_agent = agent
    original = await _direct_stream_response(
        app,
        UUID(thread["id"]),
        _submit_body("Stop me"),
    )
    old_stream_id = UUID(original.headers[RESUMABLE_STREAM_ID_HEADER])
    await asyncio.wait_for(agent.call_started[(thread["id"], 1)].wait(), timeout=1)
    await original.body_iterator.aclose()
    resumed = await resume_chat_response_stream(
        thread_id=UUID(thread["id"]),
        stream_id=old_stream_id,
        request=_direct_request(app, request_id="req-resume-before-stop"),
        cursor=0,
    )
    assert isinstance(resumed, ReaderStreamingResponse)
    assert await anext(resumed.body_iterator)
    await resumed.body_iterator.aclose()

    stop_url = f"/api/v1/chat/threads/{thread['id']}/active-stream"
    stopped = await client.delete(stop_url, headers={"X-Request-ID": "req-stop"})
    repeated = await client.delete(
        stop_url,
        headers={"X-Request-ID": "req-stop-repeat"},
    )
    assert stopped.status_code == repeated.status_code == 204
    timing_events = await _chat_stream_timing_events(
        session_factory,
        UUID(thread["id"]),
    )
    assert len(timing_events) == 1
    timing = timing_events[0]
    assert timing.correlation.request_id == f"req-{thread['id']}"
    assert timing.correlation.request_id not in {
        "req-resume-before-stop",
        "req-stop",
        "req-stop-repeat",
    }
    assert timing.status == "cancelled"
    assert timing.error_type == "CancelledError"
    assert not hasattr(timing, "error_message")
    assert [message["role"] for message in await _messages(client, thread["id"])] == [
        ChatMessageRole.human
    ]
    missed = await resume_chat_response_stream(
        thread_id=UUID(thread["id"]),
        stream_id=old_stream_id,
        request=_direct_request(app),
        cursor=0,
    )
    assert missed.status_code == 204
    assert not await app.state.retained_chat_run_manager.is_thread_active(
        UUID(thread["id"])
    )


async def test_stop_cancels_blocked_preparation_before_headers_and_rolls_back(
    client,
    app,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    thread = await _new_thread(client, "Stop during preparation")
    preparation_entered = asyncio.Event()
    preparation_cancelled = asyncio.Event()
    original_resolve = chat_run_service_module._resolve_new_turn_context
    agent = _ControlledGateAgent()
    app.state.pdf_chat_agent = agent

    async def blocked_context_resolution(**_kwargs: Any):
        preparation_entered.set()
        try:
            await asyncio.Event().wait()
        finally:
            preparation_cancelled.set()
        raise AssertionError("blocked context resolution unexpectedly resumed")

    monkeypatch.setattr(
        chat_run_service_module,
        "_resolve_new_turn_context",
        blocked_context_resolution,
    )
    submission = asyncio.create_task(
        client.post(
            f"/api/v1/chat/threads/{thread['id']}/stream",
            json=_submit_body("Cancel before admission"),
        )
    )
    await asyncio.wait_for(preparation_entered.wait(), timeout=1)

    stopped = await client.delete(f"/api/v1/chat/threads/{thread['id']}/active-stream")
    assert stopped.status_code == 204
    with pytest.raises(RuntimeError, match="No response returned"):
        await submission
    assert preparation_cancelled.is_set()
    assert agent.calls[thread["id"]] == 0
    assert not await app.state.retained_chat_run_manager.is_thread_active(
        UUID(thread["id"])
    )
    assert await _messages(client, thread["id"]) == []

    monkeypatch.setattr(
        chat_run_service_module,
        "_resolve_new_turn_context",
        original_resolve,
    )
    _install_test_pdf_chat_agent(app, model=_CountingStreamingChatModel())
    retried = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/stream",
        json=_submit_body("Retry after preparation Stop"),
    )
    assert retried.status_code == 200
    assert _chunk_types(retried.text)[-2:] == ["finish", "[DONE]"]
    assert [message["role"] for message in await _messages(client, thread["id"])] == [
        ChatMessageRole.human,
        ChatMessageRole.ai,
    ]


async def test_stop_during_canonical_persistence_commits_one_complete_assistant(
    client,
    app,
    session_factory: async_sessionmaker[AsyncSession],
    monkeypatch,
) -> None:
    thread = await _new_thread(client, "Stop persistence race")
    _install_test_pdf_chat_agent(app, model=_CountingStreamingChatModel())
    persistence_started = asyncio.Event()
    release_persistence = asyncio.Event()
    original_persist = response_module.persist_assistant_message

    async def gated_persist(**kwargs: Any) -> None:
        persistence_started.set()
        await release_persistence.wait()
        await original_persist(**kwargs)

    monkeypatch.setattr(response_module, "persist_assistant_message", gated_persist)
    response = await _direct_stream_response(
        app,
        UUID(thread["id"]),
        _submit_body("Commit despite Stop"),
    )
    stream_id = UUID(response.headers[RESUMABLE_STREAM_ID_HEADER])
    response_task = _serve_direct_response(response)
    await asyncio.wait_for(persistence_started.wait(), timeout=1)

    stop_task = asyncio.create_task(
        client.delete(
            f"/api/v1/chat/threads/{thread['id']}/active-stream",
            headers={"X-Request-ID": "req-stop-during-persist"},
        )
    )
    _done, pending = await asyncio.wait((stop_task,), timeout=0.01)
    assert stop_task in pending
    release_persistence.set()
    stopped = await asyncio.wait_for(stop_task, timeout=1)
    await asyncio.wait_for(response_task, timeout=1)

    assert stopped.status_code == 204
    timing_events = await _chat_stream_timing_events(
        session_factory,
        UUID(thread["id"]),
    )
    assert len(timing_events) == 1
    timing = timing_events[0]
    assert timing.correlation.request_id == f"req-{thread['id']}"
    assert timing.correlation.request_id != "req-stop-during-persist"
    assert timing.status == "completed"
    assert timing.error_type is None
    assert not hasattr(timing, "error_message")
    messages = await _messages(client, thread["id"])
    assert messages[0]["parts"] == [
        {
            "id": f"part-{messages[0]['id']}-0",
            "type": "text",
            "text": "Commit despite Stop",
            "state": "done",
        }
    ]
    assert messages[1]["parts"] == [
        {
            "id": f"part-{messages[1]['id']}-0",
            "type": "text",
            "text": "Answer 1: Commit despite Stop",
            "state": "done",
        }
    ]
    terminal = await client.get(
        f"/api/v1/chat/threads/{thread['id']}/streams/{stream_id}",
        params={"cursor": 0},
    )
    assert terminal.status_code == 204


async def test_asgi_24_send_disconnect_detaches_reader_and_producer_completes(
    client,
    app,
) -> None:
    thread = await _new_thread(client, "Send disconnect")
    model = _GatedStreamingChatModel()
    _install_test_pdf_chat_agent(app, model=model)
    response = await _direct_stream_response(
        app,
        UUID(thread["id"]),
        _submit_body("Disconnect me"),
    )
    body_chunks = 0

    async def disconnect_after_first_body(message) -> None:
        nonlocal body_chunks
        if message["type"] != "http.response.body":
            return
        body_chunks += 1
        if body_chunks > 1:
            raise OSError("client disconnected")

    with pytest.raises(ClientDisconnect):
        await response(
            {"type": "http", "asgi": {"spec_version": "2.4"}},
            _never_receive,
            disconnect_after_first_body,
        )

    assert body_chunks == 2
    assert not model.closed[("Disconnect me", 1)].is_set()

    stream_id = UUID(response.headers[RESUMABLE_STREAM_ID_HEADER])
    replay = await app.state.retained_chat_run_manager.resume(
        thread_id=UUID(thread["id"]),
        stream_id=stream_id,
        cursor=0,
    )
    assert replay is not None
    model.release["Disconnect me"].set()
    replay_bytes = b"".join([chunk async for chunk in replay])
    assert replay_bytes.endswith(encode_ui_done().encode())
    assert [message["role"] for message in await _messages(client, thread["id"])] == [
        ChatMessageRole.human,
        ChatMessageRole.ai,
    ]


async def test_asgi_23_receive_disconnect_detaches_reader_and_resume_completes(
    client,
    app,
) -> None:
    thread = await _new_thread(client, "Receive disconnect")
    model = _GatedStreamingChatModel()
    _install_test_pdf_chat_agent(app, model=model)
    response = await _direct_stream_response(
        app,
        UUID(thread["id"]),
        _submit_body("Disconnect me"),
    )

    async def disconnect_after_provider_starts():
        await model.started[("Disconnect me", 1)].wait()
        return {"type": "http.disconnect"}

    await response(
        {"type": "http", "asgi": {"spec_version": "2.3"}},
        disconnect_after_provider_starts,
        _discard_send,
    )

    assert not model.closed[("Disconnect me", 1)].is_set()
    stream_id = UUID(response.headers[RESUMABLE_STREAM_ID_HEADER])
    replay = await app.state.retained_chat_run_manager.resume(
        thread_id=UUID(thread["id"]),
        stream_id=stream_id,
        cursor=0,
    )
    assert replay is not None
    model.release["Disconnect me"].set()
    assert b"".join([chunk async for chunk in replay]).endswith(
        encode_ui_done().encode()
    )
    assert [message["role"] for message in await _messages(client, thread["id"])] == [
        ChatMessageRole.human,
        ChatMessageRole.ai,
    ]


async def test_response_abort_does_not_stop_either_concurrent_thread(
    client,
    app,
) -> None:
    first = await _new_thread(client, "Concurrent A")
    second = await _new_thread(client, "Concurrent B")
    agent = _ControlledGateAgent()
    app.state.pdf_chat_agent = agent
    first_response = await _direct_stream_response(
        app,
        UUID(first["id"]),
        _submit_body("A"),
    )
    second_response = await _direct_stream_response(
        app,
        UUID(second["id"]),
        _submit_body("B"),
    )

    first_task = _serve_direct_response(first_response)
    second_task = _serve_direct_response(second_response)
    try:
        await asyncio.wait_for(agent.started[first["id"]].wait(), timeout=1)
        await asyncio.wait_for(agent.started[second["id"]].wait(), timeout=1)

        first_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first_task
        assert not agent.closed[first["id"]].is_set()
        assert not agent.closed[second["id"]].is_set()
        assert not second_task.done()
    finally:
        await _cancel_unsettled_task(first_task)
        await _cancel_unsettled_task(second_task)

    assert (
        await app.state.retained_chat_run_manager.cancel_active(
            thread_id=UUID(first["id"]),
        )
        is RetainedChatRunOutcome.CANCELLED
    )
    assert not agent.closed[second["id"]].is_set()
    assert (
        await app.state.retained_chat_run_manager.cancel_active(
            thread_id=UUID(second["id"]),
        )
        is RetainedChatRunOutcome.CANCELLED
    )

    assert [message["role"] for message in await _messages(client, first["id"])] == [
        ChatMessageRole.human
    ]
    assert [message["role"] for message in await _messages(client, second["id"])] == [
        ChatMessageRole.human
    ]


async def test_response_cancellation_keeps_same_thread_reserved_until_stop(
    client,
    app,
) -> None:
    thread = await _new_thread(client, "Cancellation releases ownership")
    agent = _ControlledGateAgent()
    app.state.pdf_chat_agent = agent
    first_response = await _direct_stream_response(
        app,
        UUID(thread["id"]),
        _submit_body("Cancel me"),
    )
    first_task = _serve_direct_response(first_response)
    await asyncio.wait_for(agent.started[thread["id"]].wait(), timeout=1)
    first_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first_task
    assert not agent.closed[thread["id"]].is_set()

    unanswered = await _messages(client, thread["id"])

    retry_payload = _regenerate_body(unanswered[-1]["id"])
    with pytest.raises(ChatRunActiveError):
        await _direct_stream_response(app, UUID(thread["id"]), retry_payload)

    outcome = await app.state.retained_chat_run_manager.cancel_active(
        thread_id=UUID(thread["id"]),
    )
    assert outcome is RetainedChatRunOutcome.CANCELLED
    assert agent.closed[thread["id"]].is_set()
