from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    SystemMessage,
    ToolMessage,
)
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.chat.agent.runtime_config import pdf_chat_agent_config
from app.chat.agent.input_types import PdfTurnAgentInput
from app.chat.enums import ChatMessageRole
from app.chat.exceptions import ChatTurnConflictError
from app.chat.runs.service import PreparedChatRun
from app.chat.streaming import response as streaming_response
from app.chat.streaming.langchain_adapter import AGENT_RUNTIME_STEP_METADATA_KEY
from app.chat.models import ChatMessage
from app.chat.repository import ChatRepository
from app.chat.runs.turn_locks import ThreadTurnLockManager
from app.chat.streaming.protocol import FinishChunk, StartChunk
from app.documents.models import DocumentChatAnchor

from tests.app.chat_streaming_helpers import (
    _chunk_types,
    _CountingStreamingChatModel,
    _create_chat_thread,
    _EmptyAgent,
    _FailingAgent,
    _install_test_pdf_chat_agent,
    _message_stream_part,
    _StreamingChatModel,
    _ui_chunks,
)


class _BlockingAgent:
    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.release = asyncio.Event()

    async def astream(
        self,
        agent_input: PdfTurnAgentInput,
        *,
        config: dict,
        context: dict,
        stream_mode: object,
        version: str,
    ) -> AsyncIterator[dict]:
        del agent_input, config, context, stream_mode, version
        self.started.set()
        await self.release.wait()
        yield _message_stream_part("Released")


def _stream_test_request(request_id: str):
    return SimpleNamespace(
        app=SimpleNamespace(state=SimpleNamespace(observability_service=object())),
        state=SimpleNamespace(request_id=request_id),
    )


def _prepared_stream_test_run(
    *,
    thread_id: UUID,
    title_text: str = "Stream test",
) -> PreparedChatRun:
    return PreparedChatRun(
        thread_id=thread_id,
        human_message_id=uuid4(),
        turn_id=uuid4(),
        agent_input={"messages": []},
        title_text=title_text,
        context={
            "project_id": str(uuid4()),
            "selection": None,
            "agentModel": None,
            "agentApiKey": None,
            "agentBaseUrl": None,
        },
    )


async def _assert_thread_lock_released(
    manager: ThreadTurnLockManager,
    thread_id: UUID,
) -> None:
    reacquired_lock = await manager.acquire(thread_id)
    await reacquired_lock.release()


async def test_thread_turn_lock_manager_raises_typed_conflict_for_busy_thread() -> None:
    manager = ThreadTurnLockManager()
    thread_id = uuid4()
    turn_lock = await manager.acquire(thread_id)

    try:
        with pytest.raises(ChatTurnConflictError) as exc_info:
            await manager.acquire(thread_id)
    finally:
        await turn_lock.release()

    assert exc_info.value.status_code == 409
    assert (
        exc_info.value.detail
        == "Thread is busy. Wait for the active chat turn to finish."
    )


async def _start_blocking_stream(
    client, app, thread_id: str
) -> tuple[_BlockingAgent, asyncio.Task]:
    agent = _BlockingAgent()
    app.state.pdf_chat_agent = agent
    task = asyncio.create_task(
        client.post(
            f"/api/v1/chat/threads/{thread_id}/runs/stream",
            json={"message": "Blocking turn"},
        )
    )
    await asyncio.wait_for(agent.started.wait(), timeout=2)
    return agent, task


async def _finish_blocking_stream(
    client,
    app,
    *,
    thread_id: str,
    agent: _BlockingAgent,
    task: asyncio.Task,
) -> None:
    agent.release.set()
    response = await asyncio.wait_for(task, timeout=2)
    assert response.status_code == 200
    assert "Released" in response.text

    followup = await client.post(
        f"/api/v1/chat/threads/{thread_id}/runs/stream",
        json={"message": "After lock release"},
    )
    assert followup.status_code == 200


async def test_fastapi_chat_streams_and_persists_messages(client, app) -> None:
    project = (await client.post("/api/v1/projects", json={"name": "Chat"})).json()
    thread = await _create_chat_thread(client, project["id"])

    first = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs/stream",
        json={"message": "Hello agent"},
    )
    assert first.status_code == 200
    assert first.headers["x-vercel-ai-ui-message-stream"] == "v1"
    assert _chunk_types(first.text) == [
        "start",
        "text-start",
        "text-delta",
        "text-end",
        "message-metadata",
        "finish",
        "[DONE]",
    ]
    assert "Echo: Hello agent" in first.text

    messages = (
        await client.get(f"/api/v1/chat/threads/{thread['id']}/messages")
    ).json()
    assert [message["role"] for message in messages] == ["human", "ai"]
    assert messages[0]["content"] == "Hello agent"
    assert messages[1]["content"] == "Echo: Hello agent"

    second = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs/stream",
        json={"message": "Second turn"},
    )
    assert second.status_code == 200
    assert "Echo: Second turn" in second.text

    messages = (
        await client.get(f"/api/v1/chat/threads/{thread['id']}/messages")
    ).json()
    assert [message["content"] for message in messages] == [
        "Hello agent",
        "Echo: Hello agent",
        "Second turn",
        "Echo: Second turn",
    ]

    state = await app.state.pdf_chat_agent.aget_state(
        pdf_chat_agent_config(thread["id"])
    )
    checkpoint_contents = [
        message.content
        for message in state.values["messages"]
        if getattr(message, "type", None) in {"human", "ai"}
    ]
    assert checkpoint_contents[-4:] == [
        "Hello agent",
        "Echo: Hello agent",
        "Second turn",
        "Echo: Second turn",
    ]


async def test_concurrent_new_run_on_same_thread_returns_thread_busy(
    client, app
) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": "Busy new run"})
    ).json()
    thread = await _create_chat_thread(client, project["id"])
    agent, task = await _start_blocking_stream(client, app, thread["id"])

    try:
        busy = await client.post(
            f"/api/v1/chat/threads/{thread['id']}/runs/stream",
            json={"message": "Concurrent turn"},
        )
        assert busy.status_code == 409
        assert busy.json()["error"]["code"] == "chat_turn_conflict"
    finally:
        await _finish_blocking_stream(
            client,
            app,
            thread_id=thread["id"],
            agent=agent,
            task=task,
        )


async def test_project_chat_thread_delete_returns_busy_for_active_stream(
    client, app
) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": "Busy delete"})
    ).json()
    thread = await _create_chat_thread(client, project["id"])
    agent, task = await _start_blocking_stream(client, app, thread["id"])

    try:
        busy = await client.delete(
            f"/api/v1/projects/{project['id']}/chat/threads/{thread['id']}"
        )
        assert busy.status_code == 409
        assert busy.json()["error"]["code"] == "chat_turn_conflict"
    finally:
        await _finish_blocking_stream(
            client,
            app,
            thread_id=thread["id"],
            agent=agent,
            task=task,
        )

    threads = (
        await client.get(f"/api/v1/projects/{project['id']}/chat/threads")
    ).json()
    assert [item["id"] for item in threads] == [thread["id"]]


async def test_concurrent_rerun_on_same_thread_returns_thread_busy(client, app) -> None:
    model = _CountingStreamingChatModel()
    _install_test_pdf_chat_agent(app, model=model)
    project = (
        await client.post("/api/v1/projects", json={"name": "Busy rerun"})
    ).json()
    thread = await _create_chat_thread(client, project["id"])
    await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs/stream",
        json={"message": "Original rerun"},
    )
    messages = (
        await client.get(f"/api/v1/chat/threads/{thread['id']}/messages")
    ).json()
    agent, task = await _start_blocking_stream(client, app, thread["id"])

    try:
        busy = await client.post(
            f"/api/v1/chat/threads/{thread['id']}/messages/{messages[-1]['id']}/rerun/stream",
            json={},
        )
        assert busy.status_code == 409
        assert busy.json()["error"]["code"] == "chat_turn_conflict"
    finally:
        await _finish_blocking_stream(
            client,
            app,
            thread_id=thread["id"],
            agent=agent,
            task=task,
        )


async def test_concurrent_edit_on_same_thread_returns_thread_busy(client, app) -> None:
    model = _CountingStreamingChatModel()
    _install_test_pdf_chat_agent(app, model=model)
    project = (await client.post("/api/v1/projects", json={"name": "Busy edit"})).json()
    thread = await _create_chat_thread(client, project["id"])
    await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs/stream",
        json={"message": "Original edit"},
    )
    messages = (
        await client.get(f"/api/v1/chat/threads/{thread['id']}/messages")
    ).json()
    agent, task = await _start_blocking_stream(client, app, thread["id"])

    try:
        busy = await client.post(
            f"/api/v1/chat/threads/{thread['id']}/messages/{messages[0]['id']}/edit/stream",
            json={"message": "Concurrent edit"},
        )
        assert busy.status_code == 409
        assert busy.json()["error"]["code"] == "chat_turn_conflict"
    finally:
        await _finish_blocking_stream(
            client,
            app,
            thread_id=thread["id"],
            agent=agent,
            task=task,
        )


async def test_preparation_failure_releases_thread_turn_lock(client, app) -> None:
    model = _CountingStreamingChatModel()
    _install_test_pdf_chat_agent(app, model=model)
    project = (
        await client.post("/api/v1/projects", json={"name": "Prepare failure lock"})
    ).json()
    thread = await _create_chat_thread(client, project["id"])
    await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs/stream",
        json={"message": "Original"},
    )
    messages = (
        await client.get(f"/api/v1/chat/threads/{thread['id']}/messages")
    ).json()

    invalid = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/messages/{messages[0]['id']}/rerun/stream",
        json={},
    )
    followup = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs/stream",
        json={"message": "After preparation failure"},
    )

    assert invalid.status_code == 409
    assert invalid.json()["error"]["code"] == "chat_invalid_rerun_target"
    assert followup.status_code == 200
    assert "Answer 2: After preparation failure" in followup.text


async def test_stream_finalization_releases_thread_turn_lock_when_timing_cancelled(
    monkeypatch,
) -> None:
    thread_id = uuid4()
    manager = ThreadTurnLockManager()
    turn_lock = await manager.acquire(thread_id)
    request = _stream_test_request("req_cancelled_cleanup")
    prepared = _prepared_stream_test_run(
        thread_id=thread_id,
        title_text="Cancelled cleanup",
    )

    async def fake_stream_agent_chunks(**kwargs):
        del kwargs
        yield FinishChunk(finish_reason="stop")

    async def cancelled_record_chat_stream_timing(**kwargs):
        del kwargs
        raise asyncio.CancelledError()

    monkeypatch.setattr(
        streaming_response,
        "_stream_agent_chunks",
        fake_stream_agent_chunks,
    )
    monkeypatch.setattr(
        streaming_response,
        "record_chat_stream_timing",
        cancelled_record_chat_stream_timing,
    )

    with pytest.raises(asyncio.CancelledError):
        [
            chunk
            async for chunk in streaming_response.stream_chat_response(
                request=request,
                prepared=prepared,
                turn_lock=turn_lock,
            )
        ]

    await _assert_thread_lock_released(manager, thread_id)


async def test_stream_cancellation_before_first_chunk_records_cancelled(
    monkeypatch,
) -> None:
    thread_id = uuid4()
    manager = ThreadTurnLockManager()
    turn_lock = await manager.acquire(thread_id)
    request = _stream_test_request("req_cancelled_before_chunk")
    prepared = _prepared_stream_test_run(thread_id=thread_id)
    recorded_calls = []

    async def fake_stream_agent_chunks(**kwargs):
        del kwargs
        if False:
            yield StartChunk()
        raise asyncio.CancelledError("client disconnected")

    async def capture_record_chat_stream_timing(**kwargs):
        recorded_calls.append(kwargs)

    monkeypatch.setattr(
        streaming_response,
        "_stream_agent_chunks",
        fake_stream_agent_chunks,
    )
    monkeypatch.setattr(
        streaming_response,
        "record_chat_stream_timing",
        capture_record_chat_stream_timing,
    )

    chunks = []
    with pytest.raises(asyncio.CancelledError):
        async for chunk in streaming_response.stream_chat_response(
            request=request,
            prepared=prepared,
            turn_lock=turn_lock,
        ):
            chunks.append(chunk)

    assert chunks == []
    assert len(recorded_calls) == 1
    assert recorded_calls[0]["status"] == "cancelled"
    assert recorded_calls[0]["error_type"] == "CancelledError"
    assert recorded_calls[0]["error_message"] == "client disconnected"
    await _assert_thread_lock_released(manager, thread_id)


async def test_stream_cancellation_after_chunk_records_cancelled(
    monkeypatch,
) -> None:
    thread_id = uuid4()
    manager = ThreadTurnLockManager()
    turn_lock = await manager.acquire(thread_id)
    request = _stream_test_request("req_cancelled_after_chunk")
    prepared = _prepared_stream_test_run(thread_id=thread_id)
    recorded_calls = []

    async def fake_stream_agent_chunks(**kwargs):
        del kwargs
        yield StartChunk(message_id=str(uuid4()))
        raise asyncio.CancelledError()

    async def capture_record_chat_stream_timing(**kwargs):
        recorded_calls.append(kwargs)

    monkeypatch.setattr(
        streaming_response,
        "_stream_agent_chunks",
        fake_stream_agent_chunks,
    )
    monkeypatch.setattr(
        streaming_response,
        "record_chat_stream_timing",
        capture_record_chat_stream_timing,
    )

    chunks = []
    with pytest.raises(asyncio.CancelledError):
        async for chunk in streaming_response.stream_chat_response(
            request=request,
            prepared=prepared,
            turn_lock=turn_lock,
        ):
            chunks.append(chunk)

    assert len(chunks) == 1
    assert '"type":"start"' in chunks[0]
    assert "[DONE]" not in "".join(chunks)
    assert len(recorded_calls) == 1
    assert recorded_calls[0]["status"] == "cancelled"
    assert recorded_calls[0]["error_type"] == "CancelledError"
    assert recorded_calls[0]["error_message"] is None
    await _assert_thread_lock_released(manager, thread_id)


async def test_stream_cancellation_thrown_into_generator_records_cancelled(
    monkeypatch,
) -> None:
    thread_id = uuid4()
    manager = ThreadTurnLockManager()
    turn_lock = await manager.acquire(thread_id)
    request = _stream_test_request("req_cancelled_thrown")
    prepared = _prepared_stream_test_run(thread_id=thread_id)
    recorded_calls = []

    async def fake_stream_agent_chunks(**kwargs):
        del kwargs
        yield StartChunk(message_id=str(uuid4()))
        yield FinishChunk(finish_reason="stop")

    async def capture_record_chat_stream_timing(**kwargs):
        recorded_calls.append(kwargs)

    monkeypatch.setattr(
        streaming_response,
        "_stream_agent_chunks",
        fake_stream_agent_chunks,
    )
    monkeypatch.setattr(
        streaming_response,
        "record_chat_stream_timing",
        capture_record_chat_stream_timing,
    )

    generator = streaming_response.stream_chat_response(
        request=request,
        prepared=prepared,
        turn_lock=turn_lock,
    )
    first_chunk = await anext(generator)

    with pytest.raises(asyncio.CancelledError):
        await generator.athrow(asyncio.CancelledError("consumer cancelled"))

    assert '"type":"start"' in first_chunk
    assert len(recorded_calls) == 1
    assert recorded_calls[0]["status"] == "cancelled"
    assert recorded_calls[0]["error_type"] == "CancelledError"
    assert recorded_calls[0]["error_message"] == "consumer cancelled"
    await _assert_thread_lock_released(manager, thread_id)


async def test_stream_generator_close_records_cancelled(
    monkeypatch,
) -> None:
    thread_id = uuid4()
    manager = ThreadTurnLockManager()
    turn_lock = await manager.acquire(thread_id)
    request = _stream_test_request("req_generator_close")
    prepared = _prepared_stream_test_run(thread_id=thread_id)
    recorded_calls = []

    async def fake_stream_agent_chunks(**kwargs):
        del kwargs
        yield StartChunk(message_id=str(uuid4()))
        yield FinishChunk(finish_reason="stop")

    async def capture_record_chat_stream_timing(**kwargs):
        recorded_calls.append(kwargs)

    monkeypatch.setattr(
        streaming_response,
        "_stream_agent_chunks",
        fake_stream_agent_chunks,
    )
    monkeypatch.setattr(
        streaming_response,
        "record_chat_stream_timing",
        capture_record_chat_stream_timing,
    )

    generator = streaming_response.stream_chat_response(
        request=request,
        prepared=prepared,
        turn_lock=turn_lock,
    )
    first_chunk = await anext(generator)
    await generator.aclose()

    assert '"type":"start"' in first_chunk
    assert len(recorded_calls) == 1
    assert recorded_calls[0]["status"] == "cancelled"
    assert recorded_calls[0]["error_type"] == "GeneratorExit"
    assert recorded_calls[0]["error_message"] is None
    await _assert_thread_lock_released(manager, thread_id)


async def test_chat_threads_are_listed_by_project(client) -> None:
    project = (await client.post("/api/v1/projects", json={"name": "Threads"})).json()
    created = (
        await client.post(
            f"/api/v1/projects/{project['id']}/chat/threads",
            json={"title": "  A   thread  "},
        )
    ).json()

    threads = (
        await client.get(f"/api/v1/projects/{project['id']}/chat/threads")
    ).json()

    assert len(threads) == 1
    assert threads[0]["id"] == created["id"]
    assert threads[0]["title"] == "A thread"
    assert threads[0]["preview"] == "A thread"


async def test_chat_thread_title_is_required_and_not_blank(client) -> None:
    project = (await client.post("/api/v1/projects", json={"name": "Threads"})).json()

    missing = await client.post(
        f"/api/v1/projects/{project['id']}/chat/threads",
        json={},
    )
    blank = await client.post(
        f"/api/v1/projects/{project['id']}/chat/threads",
        json={"title": "   "},
    )

    assert missing.status_code == 422
    assert blank.status_code == 422


async def test_project_chat_thread_delete_removes_thread_messages_and_anchors(
    client,
    session_factory: async_sessionmaker[AsyncSession],
    pdf_bytes: bytes,
) -> None:
    project = (await client.post("/api/v1/projects", json={"name": "Delete"})).json()
    upload = await client.post(
        f"/api/v1/projects/{project['id']}/documents/upload",
        files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
    )
    assert upload.status_code == 201
    document = upload.json()
    thread = await _create_chat_thread(
        client,
        project["id"],
        title="Delete me",
    )
    message_id = uuid4()
    async with session_factory() as session:
        session.add(
            ChatMessage(
                id=message_id,
                thread_id=UUID(thread["id"]),
                role=ChatMessageRole.human,
                content="Explain this selection",
            )
        )
        await session.commit()

    anchor_response = await client.post(
        f"/api/v1/documents/{document['id']}/chat-anchors",
        json={
            "thread_id": thread["id"],
            "message_id": str(message_id),
            "selected_text": "selected text",
            "pages": [
                {
                    "page_index": 0,
                    "rects": [{"x0": 1, "y0": 2, "x1": 3, "y1": 4}],
                }
            ],
            "source_offsets": {"start": 0, "end": 13},
            "sentence_indices": [0],
        },
    )
    assert anchor_response.status_code == 201
    anchor = anchor_response.json()

    delete_response = await client.delete(
        f"/api/v1/projects/{project['id']}/chat/threads/{thread['id']}"
    )
    assert delete_response.status_code == 204

    threads = (
        await client.get(f"/api/v1/projects/{project['id']}/chat/threads")
    ).json()
    assert threads == []
    messages_response = await client.get(
        f"/api/v1/chat/threads/{thread['id']}/messages"
    )
    assert messages_response.status_code == 404
    anchors_response = await client.get(
        f"/api/v1/documents/{document['id']}/chat-anchors"
    )
    assert anchors_response.json() == []
    async with session_factory() as session:
        assert await session.get(ChatMessage, message_id) is None
        assert await session.get(DocumentChatAnchor, UUID(anchor["id"])) is None


async def test_project_chat_thread_delete_requires_matching_project(client) -> None:
    first_project = (
        await client.post("/api/v1/projects", json={"name": "Delete P1"})
    ).json()
    second_project = (
        await client.post("/api/v1/projects", json={"name": "Delete P2"})
    ).json()
    thread = await _create_chat_thread(client, first_project["id"], title="Keep me")

    wrong_project_response = await client.delete(
        f"/api/v1/projects/{second_project['id']}/chat/threads/{thread['id']}"
    )
    assert wrong_project_response.status_code == 404

    threads = (
        await client.get(f"/api/v1/projects/{first_project['id']}/chat/threads")
    ).json()
    assert [item["id"] for item in threads] == [thread["id"]]


async def test_active_selection_payload_reaches_agent_context(client, app) -> None:
    class CapturingAgent:
        context: dict | None = None

        async def astream(
            self,
            agent_input: PdfTurnAgentInput,
            *,
            config: dict,
            context: dict,
            stream_mode: object,
            version: str,
        ) -> AsyncIterator[dict]:
            del config, stream_mode, version
            self.context = context
            del agent_input
            yield _message_stream_part(f"Selection: {context['selection']['text']}")

    agent = CapturingAgent()
    app.state.pdf_chat_agent = agent
    project = (await client.post("/api/v1/projects", json={"name": "Selection"})).json()
    thread = await _create_chat_thread(client, project["id"])
    selection = {
        "document_id": str(uuid4()),
        "text": "selected integral",
        "pages": [{"page_index": 0, "rects": [{"x0": 1, "y0": 2, "x1": 3, "y1": 4}]}],
    }

    response = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs/stream",
        json={
            "message": "Explain this",
            "selection": selection,
            "currentPdfName": "Active Paper.pdf",
            "currentPdfDocumentId": str(uuid4()),
        },
    )

    assert response.status_code == 200
    assert "Selection: selected integral" in response.text
    assert agent.context is not None
    assert agent.context["project_id"] == project["id"]
    assert agent.context["selection"] == selection
    assert agent.context["currentPdfName"] == "Active Paper.pdf"
    assert agent.context["currentPdfDocumentId"] is not None


async def test_stream_error_does_not_persist_assistant_message(client, app) -> None:
    app.state.pdf_chat_agent = _FailingAgent()
    project = (await client.post("/api/v1/projects", json={"name": "Errors"})).json()
    thread = await _create_chat_thread(client, project["id"])

    response = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs/stream",
        json={"message": "This should fail"},
    )

    assert response.status_code == 200
    assert _chunk_types(response.text) == [
        "start",
        "error",
        "finish",
        "[DONE]",
    ]
    assert "bad llm configuration" in response.text

    messages = (
        await client.get(f"/api/v1/chat/threads/{thread['id']}/messages")
    ).json()
    assert [message["role"] for message in messages] == ["human"]
    assert messages[0]["content"] == "This should fail"


async def test_system_message_stream_chunk_is_rejected_without_leaking_content(
    client,
    app,
) -> None:
    class SystemMessageAgent:
        async def astream(
            self,
            agent_input: PdfTurnAgentInput,
            *,
            config: dict,
            context: dict,
            stream_mode: object,
            version: str,
        ) -> AsyncIterator[dict]:
            del agent_input, config, context, stream_mode, version
            yield {
                "type": "messages",
                "data": (
                    SystemMessage(content="private generated context"),
                    {AGENT_RUNTIME_STEP_METADATA_KEY: "agent"},
                ),
            }

    app.state.pdf_chat_agent = SystemMessageAgent()
    project = (
        await client.post("/api/v1/projects", json={"name": "System privacy"})
    ).json()
    thread = await _create_chat_thread(client, project["id"])

    response = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs/stream",
        json={"message": "Do not leak context"},
    )

    assert response.status_code == 200
    assert _chunk_types(response.text) == ["start", "error", "finish", "[DONE]"]
    assert "Internal system messages cannot be streamed to the UI." in response.text
    assert "private generated context" not in response.text

    messages = (
        await client.get(f"/api/v1/chat/threads/{thread['id']}/messages")
    ).json()
    assert [message["role"] for message in messages] == ["human"]


async def test_empty_successful_stream_persists_empty_assistant_marker(
    client, app
) -> None:
    app.state.pdf_chat_agent = _EmptyAgent()
    project = (
        await client.post("/api/v1/projects", json={"name": "Empty output"})
    ).json()
    thread = await _create_chat_thread(client, project["id"])

    response = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs/stream",
        json={"message": "Return nothing"},
    )

    assert response.status_code == 200
    assert _chunk_types(response.text) == [
        "start",
        "message-metadata",
        "finish",
        "[DONE]",
    ]
    messages = (
        await client.get(f"/api/v1/chat/threads/{thread['id']}/messages")
    ).json()
    assert [message["role"] for message in messages] == ["human", "ai"]
    assert messages[-1]["content"] == ""
    assert messages[-1]["metadata_json"] == {"empty_response": True}


async def test_rerun_stream_error_keeps_existing_turn(client, app) -> None:
    model = _CountingStreamingChatModel()
    _install_test_pdf_chat_agent(app, model=model)
    project = (
        await client.post("/api/v1/projects", json={"name": "Rerun failure"})
    ).json()
    thread = await _create_chat_thread(client, project["id"])
    selection = {
        "document_id": str(uuid4()),
        "text": "selected theorem",
        "pages": [{"page_index": 0, "rects": [{"x0": 1, "y0": 2, "x1": 3, "y1": 4}]}],
    }

    await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs/stream",
        json={"message": "Original rerun text", "selection": selection},
    )
    original_messages = (
        await client.get(f"/api/v1/chat/threads/{thread['id']}/messages")
    ).json()

    app.state.pdf_chat_agent = _FailingAgent()
    response = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/messages/{original_messages[-1]['id']}/rerun/stream",
        json={"selection": None},
    )

    assert response.status_code == 200
    assert _chunk_types(response.text) == ["start", "error", "finish", "[DONE]"]
    messages = (
        await client.get(f"/api/v1/chat/threads/{thread['id']}/messages")
    ).json()
    assert messages == original_messages
    assert messages[0]["metadata_json"] == {"selection": selection}


async def test_edit_stream_error_keeps_existing_turn(client, app) -> None:
    model = _CountingStreamingChatModel()
    _install_test_pdf_chat_agent(app, model=model)
    project = (
        await client.post("/api/v1/projects", json={"name": "Edit failure"})
    ).json()
    thread = await _create_chat_thread(client, project["id"])
    selection = {
        "document_id": str(uuid4()),
        "text": "selected lemma",
        "pages": [{"page_index": 0, "rects": [{"x0": 1, "y0": 2, "x1": 3, "y1": 4}]}],
    }

    await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs/stream",
        json={"message": "Original edit text", "selection": selection},
    )
    original_messages = (
        await client.get(f"/api/v1/chat/threads/{thread['id']}/messages")
    ).json()

    app.state.pdf_chat_agent = _FailingAgent()
    response = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/messages/{original_messages[0]['id']}/edit/stream",
        json={"message": "Edited text", "selection": None},
    )

    assert response.status_code == 200
    assert _chunk_types(response.text) == ["start", "error", "finish", "[DONE]"]
    messages = (
        await client.get(f"/api/v1/chat/threads/{thread['id']}/messages")
    ).json()
    assert messages == original_messages
    assert messages[0]["metadata_json"] == {"selection": selection}


async def test_stream_error_closes_open_tool_step(client, app) -> None:
    class FailingAfterToolStartAgent:
        async def astream(
            self,
            agent_input: PdfTurnAgentInput,
            *,
            config: dict,
            context: dict,
            stream_mode: object,
            version: str,
        ) -> AsyncIterator[dict]:
            del agent_input, config, context, stream_mode, version
            yield {
                "type": "updates",
                "data": {
                    "agent": {
                        "messages": [
                            AIMessage(
                                content="",
                                tool_calls=[
                                    {
                                        "name": "list_project_documents",
                                        "args": {},
                                        "id": "call-list",
                                        "type": "tool_call",
                                    }
                                ],
                            )
                        ]
                    }
                },
            }
            raise RuntimeError("tool step failed")

    app.state.pdf_chat_agent = FailingAfterToolStartAgent()
    project = (
        await client.post("/api/v1/projects", json={"name": "Step errors"})
    ).json()
    thread = await _create_chat_thread(client, project["id"])

    response = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs/stream",
        json={"message": "Start a tool then fail"},
    )

    assert response.status_code == 200
    assert _chunk_types(response.text) == [
        "start",
        "start-step",
        "tool-input-available",
        "finish-step",
        "error",
        "finish",
        "[DONE]",
    ]
    assert "tool step failed" in response.text

    messages = (
        await client.get(f"/api/v1/chat/threads/{thread['id']}/messages")
    ).json()
    assert [message["role"] for message in messages] == ["human"]


async def test_chat_streams_multiple_text_deltas(client, app) -> None:
    class ChunkedAgent:
        async def astream(
            self,
            agent_input: PdfTurnAgentInput,
            *,
            config: dict,
            context: dict,
            stream_mode: object,
            version: str,
        ) -> AsyncIterator[dict]:
            del agent_input, config, context
            assert stream_mode == ["updates", "messages"]
            assert version == "v2"
            yield _message_stream_part("Hello ")
            yield _message_stream_part("stream")

    app.state.pdf_chat_agent = ChunkedAgent()
    project = (await client.post("/api/v1/projects", json={"name": "Deltas"})).json()
    thread = await _create_chat_thread(client, project["id"])

    response = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs/stream",
        json={"message": "Stream this"},
    )

    assert response.status_code == 200
    assert _chunk_types(response.text) == [
        "start",
        "text-start",
        "text-delta",
        "text-delta",
        "text-end",
        "message-metadata",
        "finish",
        "[DONE]",
    ]
    chunks = _ui_chunks(response.text)
    start_chunk = next(
        chunk
        for chunk in chunks
        if isinstance(chunk, dict) and chunk["type"] == "start"
    )
    metadata_chunk = next(
        chunk
        for chunk in chunks
        if isinstance(chunk, dict) and chunk["type"] == "message-metadata"
    )
    assert "citation_context" not in start_chunk["messageMetadata"]
    assert "citation_context" not in metadata_chunk["messageMetadata"]
    messages = (
        await client.get(f"/api/v1/chat/threads/{thread['id']}/messages")
    ).json()
    assert messages[-1]["content"] == "Hello stream"
    assert messages[-1]["metadata_json"] is None


async def test_chat_stream_persists_citation_context_for_current_pdf(
    client, app
) -> None:
    class ChunkedAgent:
        async def astream(
            self,
            agent_input: PdfTurnAgentInput,
            *,
            config: dict,
            context: dict,
            stream_mode: object,
            version: str,
        ) -> AsyncIterator[dict]:
            del agent_input, config, context, stream_mode, version
            yield _message_stream_part("Cited answer")

    app.state.pdf_chat_agent = ChunkedAgent()
    project = (
        await client.post("/api/v1/projects", json={"name": "Citation context"})
    ).json()
    thread = await _create_chat_thread(client, project["id"])

    response = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs/stream",
        json={
            "message": "Stream this",
            "currentPdfDocumentId": "doc-active",
        },
    )

    assert response.status_code == 200
    chunks = _ui_chunks(response.text)
    start_chunk = next(
        chunk
        for chunk in chunks
        if isinstance(chunk, dict) and chunk["type"] == "start"
    )
    metadata_chunk = next(
        chunk
        for chunk in chunks
        if isinstance(chunk, dict) and chunk["type"] == "message-metadata"
    )
    assert start_chunk["messageMetadata"]["citation_context"] == {
        "current_pdf_document_id": "doc-active"
    }
    assert metadata_chunk["messageMetadata"]["citation_context"] == {
        "current_pdf_document_id": "doc-active"
    }
    messages = (
        await client.get(f"/api/v1/chat/threads/{thread['id']}/messages")
    ).json()
    assert messages[-1]["metadata_json"] == {
        "citation_context": {"current_pdf_document_id": "doc-active"}
    }


async def test_chat_streams_reasoning_without_persisting_reasoning_text(
    client, app
) -> None:
    class ReasoningAgent:
        async def astream(
            self,
            agent_input: PdfTurnAgentInput,
            *,
            config: dict,
            context: dict,
            stream_mode: object,
            version: str,
        ) -> AsyncIterator[dict]:
            del agent_input, config, context, stream_mode, version
            yield {
                "type": "messages",
                "data": (
                    AIMessageChunk(
                        content=[
                            {"type": "reasoning", "text": "private thought"},
                            {"type": "text", "text": "Public answer"},
                        ]
                    ),
                    {AGENT_RUNTIME_STEP_METADATA_KEY: "agent"},
                ),
            }

    app.state.pdf_chat_agent = ReasoningAgent()
    project = (await client.post("/api/v1/projects", json={"name": "Reasoning"})).json()
    thread = await _create_chat_thread(client, project["id"])

    response = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs/stream",
        json={"message": "Think"},
    )

    assert response.status_code == 200
    assert _chunk_types(response.text) == [
        "start",
        "reasoning-start",
        "reasoning-delta",
        "text-start",
        "text-delta",
        "reasoning-end",
        "text-end",
        "message-metadata",
        "finish",
        "[DONE]",
    ]
    messages = (
        await client.get(f"/api/v1/chat/threads/{thread['id']}/messages")
    ).json()
    assert messages[-1]["content"] == "Public answer"
    assert "private thought" not in messages[-1]["content"]


async def test_chat_restarts_reasoning_after_tool_step_finish(client, app) -> None:
    class ReasoningToolAgent:
        async def astream(
            self,
            agent_input: PdfTurnAgentInput,
            *,
            config: dict,
            context: dict,
            stream_mode: object,
            version: str,
        ) -> AsyncIterator[dict]:
            del agent_input, config, context, stream_mode, version
            yield {
                "type": "messages",
                "data": (
                    AIMessageChunk(content=[{"type": "reasoning", "text": "plan"}]),
                    {AGENT_RUNTIME_STEP_METADATA_KEY: "agent"},
                ),
            }
            yield {
                "type": "updates",
                "data": {
                    "agent": {
                        "messages": [
                            AIMessage(
                                content="",
                                tool_calls=[
                                    {
                                        "name": "list_project_documents",
                                        "args": {},
                                        "id": "call-list",
                                        "type": "tool_call",
                                    }
                                ],
                            )
                        ]
                    }
                },
            }
            yield {
                "type": "updates",
                "data": {
                    "tools": {
                        "messages": [
                            ToolMessage(
                                content="[]",
                                name="list_project_documents",
                                tool_call_id="call-list",
                            )
                        ]
                    }
                },
            }
            yield {
                "type": "messages",
                "data": (
                    AIMessageChunk(
                        content=[
                            {"type": "reasoning", "text": "after tool"},
                            {"type": "text", "text": "Final answer"},
                        ]
                    ),
                    {AGENT_RUNTIME_STEP_METADATA_KEY: "agent"},
                ),
            }

    app.state.pdf_chat_agent = ReasoningToolAgent()
    project = (
        await client.post("/api/v1/projects", json={"name": "Reasoning tools"})
    ).json()
    thread = await _create_chat_thread(client, project["id"])

    response = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs/stream",
        json={"message": "Think and use a tool"},
    )

    assert response.status_code == 200
    assert _chunk_types(response.text) == [
        "start",
        "reasoning-start",
        "reasoning-delta",
        "start-step",
        "tool-input-available",
        "tool-output-available",
        "reasoning-end",
        "finish-step",
        "reasoning-start",
        "reasoning-delta",
        "text-start",
        "text-delta",
        "reasoning-end",
        "text-end",
        "message-metadata",
        "finish",
        "[DONE]",
    ]

    chunks = _ui_chunks(response.text)
    reasoning_starts = [
        chunk
        for chunk in chunks
        if isinstance(chunk, dict) and chunk["type"] == "reasoning-start"
    ]
    assert len(reasoning_starts) == 2
    assert reasoning_starts[1]["id"].endswith("-2")

    messages = (
        await client.get(f"/api/v1/chat/threads/{thread['id']}/messages")
    ).json()
    assert messages[-1]["content"] == "Final answer"
    assert "after tool" not in messages[-1]["content"]


async def test_chat_streams_unknown_content_blocks_as_text(client, app) -> None:
    class UnknownBlockAgent:
        async def astream(
            self,
            agent_input: PdfTurnAgentInput,
            *,
            config: dict,
            context: dict,
            stream_mode: object,
            version: str,
        ) -> AsyncIterator[dict]:
            del agent_input, config, context, stream_mode, version
            yield {
                "type": "messages",
                "data": (
                    AIMessageChunk(content=[{"type": "code", "text": "x = 1"}]),
                    {AGENT_RUNTIME_STEP_METADATA_KEY: "agent"},
                ),
            }

    app.state.pdf_chat_agent = UnknownBlockAgent()
    project = (await client.post("/api/v1/projects", json={"name": "Blocks"})).json()
    thread = await _create_chat_thread(client, project["id"])

    response = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs/stream",
        json={"message": "Show code"},
    )

    assert response.status_code == 200
    assert _chunk_types(response.text) == [
        "start",
        "text-start",
        "text-delta",
        "text-end",
        "message-metadata",
        "finish",
        "[DONE]",
    ]
    chunks = _ui_chunks(response.text)
    text_delta = next(
        chunk
        for chunk in chunks
        if isinstance(chunk, dict) and chunk["type"] == "text-delta"
    )
    assert text_delta["delta"] == "x = 1"
    messages = (
        await client.get(f"/api/v1/chat/threads/{thread['id']}/messages")
    ).json()
    assert messages[-1]["content"] == "x = 1"


async def test_chat_streams_tool_steps_before_final_answer(client, app) -> None:
    class ToolAgent:
        async def astream(
            self,
            agent_input: PdfTurnAgentInput,
            *,
            config: dict,
            context: dict,
            stream_mode: object,
            version: str,
        ) -> AsyncIterator[dict]:
            del agent_input, config, context, stream_mode, version
            yield {
                "type": "updates",
                "data": {
                    "agent": {
                        "messages": [
                            AIMessage(
                                content="",
                                tool_calls=[
                                    {
                                        "name": "list_project_documents",
                                        "args": {},
                                        "id": "call-list",
                                        "type": "tool_call",
                                    }
                                ],
                            )
                        ]
                    }
                },
            }
            yield {
                "type": "updates",
                "data": {
                    "tools": {
                        "messages": [
                            ToolMessage(
                                content="[]",
                                name="list_project_documents",
                                tool_call_id="call-list",
                            )
                        ]
                    }
                },
            }
            yield _message_stream_part("Done.")

    app.state.pdf_chat_agent = ToolAgent()
    project = (await client.post("/api/v1/projects", json={"name": "Tools"})).json()
    thread = await _create_chat_thread(client, project["id"])

    response = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs/stream",
        json={"message": "Use a tool"},
    )

    assert response.status_code == 200
    assert _chunk_types(response.text) == [
        "start",
        "start-step",
        "tool-input-available",
        "tool-output-available",
        "finish-step",
        "text-start",
        "text-delta",
        "text-end",
        "message-metadata",
        "finish",
        "[DONE]",
    ]
    chunks = _ui_chunks(response.text)
    tool_input = next(
        chunk
        for chunk in chunks
        if isinstance(chunk, dict) and chunk["type"] == "tool-input-available"
    )
    assert tool_input["toolName"] == "list_project_documents"
    messages = (
        await client.get(f"/api/v1/chat/threads/{thread['id']}/messages")
    ).json()
    assert messages[-1]["metadata_json"]["ui_parts"][1]["state"] == "output-available"


async def test_chat_streams_tool_error_and_persists_error_state(client, app) -> None:
    class ToolAgent:
        async def astream(
            self,
            agent_input: PdfTurnAgentInput,
            *,
            config: dict,
            context: dict,
            stream_mode: object,
            version: str,
        ) -> AsyncIterator[dict]:
            del agent_input, config, context, stream_mode, version
            yield {
                "type": "updates",
                "data": {
                    "agent": {
                        "messages": [
                            AIMessage(
                                content="",
                                tool_calls=[
                                    {
                                        "name": "read_file",
                                        "args": {"document_id": "doc-missing"},
                                        "id": "call-read",
                                        "type": "tool_call",
                                    }
                                ],
                            )
                        ]
                    }
                },
            }
            yield {
                "type": "updates",
                "data": {
                    "tools": {
                        "messages": [
                            ToolMessage(
                                content="Document OCR unavailable",
                                name="read_file",
                                tool_call_id="call-read",
                                status="error",
                            )
                        ]
                    }
                },
            }
            yield _message_stream_part("Done.")

    app.state.pdf_chat_agent = ToolAgent()
    project = (
        await client.post("/api/v1/projects", json={"name": "Tool errors"})
    ).json()
    thread = await _create_chat_thread(client, project["id"])

    response = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs/stream",
        json={"message": "Use a broken tool"},
    )

    assert response.status_code == 200
    assert _chunk_types(response.text) == [
        "start",
        "start-step",
        "tool-input-available",
        "tool-output-error",
        "finish-step",
        "text-start",
        "text-delta",
        "text-end",
        "message-metadata",
        "finish",
        "[DONE]",
    ]
    chunks = _ui_chunks(response.text)
    tool_output = next(
        chunk
        for chunk in chunks
        if isinstance(chunk, dict) and chunk["type"] == "tool-output-error"
    )
    assert tool_output["errorText"] == "Document OCR unavailable"
    messages = (
        await client.get(f"/api/v1/chat/threads/{thread['id']}/messages")
    ).json()
    tool_part = messages[-1]["metadata_json"]["ui_parts"][1]
    assert tool_part["state"] == "output-error"
    assert tool_part["errorText"] == "Document OCR unavailable"
    assert "output" not in tool_part


async def test_langchain_chat_agent_streams_model_token_deltas(client, app) -> None:
    _install_test_pdf_chat_agent(
        app,
        model=_StreamingChatModel(["Hello ", "agent stream"]),
    )
    project = (await client.post("/api/v1/projects", json={"name": "Agent"})).json()
    thread = await _create_chat_thread(client, project["id"])

    response = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs/stream",
        json={"message": "Stream through agent"},
    )

    assert response.status_code == 200
    assert _chunk_types(response.text) == [
        "start",
        "text-start",
        "text-delta",
        "text-delta",
        "text-end",
        "message-metadata",
        "finish",
        "[DONE]",
    ]
    messages = (
        await client.get(f"/api/v1/chat/threads/{thread['id']}/messages")
    ).json()
    assert messages[-1]["content"] == "Hello agent stream"


async def test_rerun_replaces_latest_assistant_response(client, app) -> None:
    model = _CountingStreamingChatModel()
    _install_test_pdf_chat_agent(app, model=model)
    project = (await client.post("/api/v1/projects", json={"name": "Rerun"})).json()
    thread = await _create_chat_thread(client, project["id"])

    await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs/stream",
        json={"message": "Explain reruns"},
    )
    messages = (
        await client.get(f"/api/v1/chat/threads/{thread['id']}/messages")
    ).json()
    assert [message["content"] for message in messages] == [
        "Explain reruns",
        "Answer 1: Explain reruns",
    ]

    response = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/messages/{messages[-1]['id']}/rerun/stream",
        json={},
    )

    assert response.status_code == 200
    assert "Answer 2: Explain reruns" in response.text
    messages = (
        await client.get(f"/api/v1/chat/threads/{thread['id']}/messages")
    ).json()
    assert [message["content"] for message in messages] == [
        "Explain reruns",
        "Answer 2: Explain reruns",
    ]

    state = await app.state.pdf_chat_agent.aget_state(
        pdf_chat_agent_config(thread["id"])
    )
    checkpoint_contents = [
        message.content
        for message in state.values["messages"]
        if getattr(message, "type", None) in {"human", "ai"}
    ]
    assert checkpoint_contents == ["Explain reruns", "Answer 2: Explain reruns"]


async def test_rerun_success_does_not_duplicate_generated_context(
    client,
    app,
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    model = _CountingStreamingChatModel()
    _install_test_pdf_chat_agent(app, model=model)
    project = (
        await client.post("/api/v1/projects", json={"name": "Rerun context"})
    ).json()
    thread = await _create_chat_thread(client, project["id"])
    selection = {
        "document_id": str(uuid4()),
        "text": "selected theorem",
        "pages": [{"page_index": 0, "rects": [{"x0": 1, "y0": 2, "x1": 3, "y1": 4}]}],
    }

    await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs/stream",
        json={"message": "Explain selected text", "selection": selection},
    )
    visible_messages = (
        await client.get(f"/api/v1/chat/threads/{thread['id']}/messages")
    ).json()

    response = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/messages/{visible_messages[-1]['id']}/rerun/stream",
        json={},
    )

    assert response.status_code == 200
    async with session_factory() as session:
        stored_messages = await ChatRepository(session).list_messages(
            UUID(thread["id"])
        )
    context_messages = [
        message
        for message in stored_messages
        if message.role == ChatMessageRole.context
    ]
    assert len(context_messages) == 1
    assert context_messages[0].context_event == "active_selection"
    assert (
        str(context_messages[0].context_human_message_id) == visible_messages[0]["id"]
    )
    assert "selected theorem" in context_messages[0].content


async def test_rerun_empty_success_replaces_latest_assistant_with_marker(
    client, app
) -> None:
    model = _CountingStreamingChatModel()
    _install_test_pdf_chat_agent(app, model=model)
    project = (
        await client.post("/api/v1/projects", json={"name": "Empty rerun"})
    ).json()
    thread = await _create_chat_thread(client, project["id"])

    await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs/stream",
        json={"message": "Explain empty reruns"},
    )
    messages = (
        await client.get(f"/api/v1/chat/threads/{thread['id']}/messages")
    ).json()

    app.state.pdf_chat_agent = _EmptyAgent()
    response = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/messages/{messages[-1]['id']}/rerun/stream",
        json={},
    )

    assert response.status_code == 200
    assert _chunk_types(response.text) == [
        "start",
        "message-metadata",
        "finish",
        "[DONE]",
    ]
    messages = (
        await client.get(f"/api/v1/chat/threads/{thread['id']}/messages")
    ).json()
    assert [message["content"] for message in messages] == [
        "Explain empty reruns",
        "",
    ]
    assert messages[-1]["metadata_json"] == {"empty_response": True}


async def test_edit_latest_user_message_rewrites_turn(client, app) -> None:
    model = _CountingStreamingChatModel()
    _install_test_pdf_chat_agent(app, model=model)
    project = (await client.post("/api/v1/projects", json={"name": "Edit"})).json()
    thread = await _create_chat_thread(client, project["id"])

    await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs/stream",
        json={"message": "Original text"},
    )
    messages = (
        await client.get(f"/api/v1/chat/threads/{thread['id']}/messages")
    ).json()

    response = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/messages/{messages[0]['id']}/edit/stream",
        json={"message": "Edited text"},
    )

    assert response.status_code == 200
    assert "Answer 2: Edited text" in response.text
    messages = (
        await client.get(f"/api/v1/chat/threads/{thread['id']}/messages")
    ).json()
    assert [message["content"] for message in messages] == [
        "Edited text",
        "Answer 2: Edited text",
    ]

    state = await app.state.pdf_chat_agent.aget_state(
        pdf_chat_agent_config(thread["id"])
    )
    checkpoint_contents = [
        message.content
        for message in state.values["messages"]
        if getattr(message, "type", None) in {"human", "ai"}
    ]
    assert checkpoint_contents == ["Edited text", "Answer 2: Edited text"]


async def test_edit_success_deletes_cleared_generated_context(
    client,
    app,
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    model = _CountingStreamingChatModel()
    _install_test_pdf_chat_agent(app, model=model)
    project = (
        await client.post("/api/v1/projects", json={"name": "Edit context"})
    ).json()
    thread = await _create_chat_thread(client, project["id"])
    selection = {
        "document_id": str(uuid4()),
        "text": "selected lemma",
        "pages": [{"page_index": 0, "rects": [{"x0": 1, "y0": 2, "x1": 3, "y1": 4}]}],
    }

    await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs/stream",
        json={"message": "Original text", "selection": selection},
    )
    visible_messages = (
        await client.get(f"/api/v1/chat/threads/{thread['id']}/messages")
    ).json()

    response = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/messages/{visible_messages[0]['id']}/edit/stream",
        json={"message": "Edited text", "selection": None},
    )

    assert response.status_code == 200
    async with session_factory() as session:
        stored_messages = await ChatRepository(session).list_messages(
            UUID(thread["id"])
        )
    assert [message.role for message in stored_messages] == [
        ChatMessageRole.human,
        ChatMessageRole.ai,
    ]
    assert stored_messages[0].metadata_json is None


async def test_edit_empty_success_rewrites_turn_with_empty_assistant_marker(
    client, app
) -> None:
    model = _CountingStreamingChatModel()
    _install_test_pdf_chat_agent(app, model=model)
    project = (
        await client.post("/api/v1/projects", json={"name": "Empty edit"})
    ).json()
    thread = await _create_chat_thread(client, project["id"])

    await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs/stream",
        json={"message": "Original empty edit"},
    )
    messages = (
        await client.get(f"/api/v1/chat/threads/{thread['id']}/messages")
    ).json()

    app.state.pdf_chat_agent = _EmptyAgent()
    response = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/messages/{messages[0]['id']}/edit/stream",
        json={"message": "Edited empty"},
    )

    assert response.status_code == 200
    assert _chunk_types(response.text) == [
        "start",
        "message-metadata",
        "finish",
        "[DONE]",
    ]
    messages = (
        await client.get(f"/api/v1/chat/threads/{thread['id']}/messages")
    ).json()
    assert [message["content"] for message in messages] == ["Edited empty", ""]
    assert messages[-1]["metadata_json"] == {"empty_response": True}


async def test_edit_latest_user_message_uses_client_provided_run_message_id(
    client, app
) -> None:
    model = _CountingStreamingChatModel()
    _install_test_pdf_chat_agent(app, model=model)
    project = (await client.post("/api/v1/projects", json={"name": "Client ID"})).json()
    thread = await _create_chat_thread(client, project["id"])
    client_message_id = uuid4()

    await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs/stream",
        json={
            "message": "Original client-id text",
            "message_id": str(client_message_id),
        },
    )
    messages = (
        await client.get(f"/api/v1/chat/threads/{thread['id']}/messages")
    ).json()
    assert messages[0]["id"] == str(client_message_id)

    response = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/messages/{client_message_id}/edit/stream",
        json={"message": "Edited client-id text"},
    )

    assert response.status_code == 200
    assert "Answer 2: Edited client-id text" in response.text
    messages = (
        await client.get(f"/api/v1/chat/threads/{thread['id']}/messages")
    ).json()
    assert [message["content"] for message in messages] == [
        "Edited client-id text",
        "Answer 2: Edited client-id text",
    ]


async def test_rerun_and_edit_reject_non_latest_or_wrong_role(client) -> None:
    project = (await client.post("/api/v1/projects", json={"name": "Conflicts"})).json()
    thread = await _create_chat_thread(client, project["id"])
    await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs/stream",
        json={"message": "First"},
    )
    await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs/stream",
        json={"message": "Second"},
    )
    messages = (
        await client.get(f"/api/v1/chat/threads/{thread['id']}/messages")
    ).json()

    rerun_response = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/messages/{messages[1]['id']}/rerun/stream",
        json={},
    )
    edit_response = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/messages/{messages[1]['id']}/edit/stream",
        json={"message": "Wrong role"},
    )

    assert rerun_response.status_code == 409
    assert edit_response.status_code == 409
