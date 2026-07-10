from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from uuid import UUID, uuid4

import pytest

from app.chat.agent.input_types import PdfTurnAgentInput
from app.chat.exceptions import ChatTurnConflictError
from app.chat.runs.turn_locks import ThreadTurnLock, ThreadTurnLockManager

from tests.app.chat_streaming_helpers import (
    _CountingStreamingChatModel,
    _create_chat_thread,
    _install_test_pdf_chat_agent,
    _message_stream_part,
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


class _ObservedThreadTurnLockManager(ThreadTurnLockManager):
    def __init__(self) -> None:
        super().__init__()
        self.waiting_acquire_started = asyncio.Event()

    async def acquire_when_available(self, thread_id: UUID) -> ThreadTurnLock:
        self.waiting_acquire_started.set()
        return await super().acquire_when_available(thread_id)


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


async def test_waiting_delete_reservation_keeps_new_runs_fail_fast() -> None:
    manager = _ObservedThreadTurnLockManager()
    thread_id = uuid4()
    active_lock = await manager.acquire(thread_id)
    waiting_acquire = asyncio.create_task(manager.acquire_when_available(thread_id))

    await asyncio.wait_for(manager.waiting_acquire_started.wait(), timeout=2)
    assert not waiting_acquire.done()
    with pytest.raises(ChatTurnConflictError):
        await manager.acquire(thread_id)

    await active_lock.release()
    delete_lock = await asyncio.wait_for(waiting_acquire, timeout=2)
    try:
        with pytest.raises(ChatTurnConflictError):
            await manager.acquire(thread_id)
    finally:
        await delete_lock.release()

    followup_lock = await manager.acquire(thread_id)
    await followup_lock.release()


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


async def test_run_on_different_thread_proceeds_while_stream_is_active(
    client, app
) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": "Independent threads"})
    ).json()
    blocked_thread = await _create_chat_thread(client, project["id"])
    independent_thread = await _create_chat_thread(client, project["id"])
    agent, task = await _start_blocking_stream(client, app, blocked_thread["id"])

    try:
        _install_test_pdf_chat_agent(app, model=_CountingStreamingChatModel())
        independent = await client.post(
            f"/api/v1/chat/threads/{independent_thread['id']}/runs/stream",
            json={"message": "Independent turn"},
        )
        assert independent.status_code == 200
        assert "Answer 1: Independent turn" in independent.text
    finally:
        await _finish_blocking_stream(
            client,
            app,
            thread_id=blocked_thread["id"],
            agent=agent,
            task=task,
        )


async def test_project_chat_thread_delete_waits_for_active_stream_then_deletes(
    client, app
) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": "Busy delete"})
    ).json()
    thread = await _create_chat_thread(client, project["id"])
    manager = _ObservedThreadTurnLockManager()
    app.state.thread_turn_lock_manager = manager
    agent, task = await _start_blocking_stream(client, app, thread["id"])

    delete_task = asyncio.create_task(
        client.delete(f"/api/v1/projects/{project['id']}/chat/threads/{thread['id']}")
    )
    await asyncio.wait_for(manager.waiting_acquire_started.wait(), timeout=2)
    assert not delete_task.done()

    agent.release.set()
    stream_response = await asyncio.wait_for(task, timeout=2)
    delete_response = await asyncio.wait_for(delete_task, timeout=2)

    assert stream_response.status_code == 200
    assert delete_response.status_code == 204
    threads = (
        await client.get(f"/api/v1/projects/{project['id']}/chat/threads")
    ).json()
    assert threads == []
    messages_response = await client.get(
        f"/api/v1/chat/threads/{thread['id']}/messages"
    )
    assert messages_response.status_code == 404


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
