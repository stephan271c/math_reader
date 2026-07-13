from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from uuid import UUID, uuid4

import pytest
from langchain_core.messages import HumanMessage

from app.chat.agent.input_types import PdfTurnAgentInput
from app.chat.agent.runtime_config import (
    CHAT_ASSISTANT_RUN_ID_METADATA_KEY,
    pdf_chat_agent_config,
)
from app.chat.models import ChatMessage
from app.chat.repository import ChatRepository
from tests.app.chat_agent_helpers import _pdf_chat_model_call_context


class _RecordingBlockingAgent:
    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.assistant_message_id: str | None = None

    async def astream(
        self,
        agent_input: PdfTurnAgentInput,
        *,
        config: dict,
        context: dict,
        stream_mode: object,
        version: str,
    ) -> AsyncIterator[dict]:
        del agent_input, context, stream_mode, version
        self.assistant_message_id = config["metadata"][
            CHAT_ASSISTANT_RUN_ID_METADATA_KEY
        ]
        self.started.set()
        await asyncio.Event().wait()
        if False:
            yield {}


class _RecordingFailingAgent:
    def __init__(self) -> None:
        self.assistant_message_id: str | None = None

    async def astream(
        self,
        agent_input: PdfTurnAgentInput,
        *,
        config: dict,
        context: dict,
        stream_mode: object,
        version: str,
    ) -> AsyncIterator[dict]:
        del agent_input, context, stream_mode, version
        self.assistant_message_id = config["metadata"][
            CHAT_ASSISTANT_RUN_ID_METADATA_KEY
        ]
        raise RuntimeError("failed partial assistant")
        yield {}


async def _create_thread(client, project_id: str, *, title: str) -> dict:
    response = await client.put(
        f"/api/v1/projects/{project_id}/chat/threads/{uuid4()}",
        json={"title": title},
    )
    assert response.status_code == 200, response.text
    return response.json()


async def _run(client, thread_id: str, message: str) -> None:
    for _ in range(100):
        response = await client.post(
            f"/api/v1/chat/threads/{thread_id}/runs",
            json={"message": message},
        )
        if response.status_code != 409:
            break
        await asyncio.sleep(0.01)
    assert response.status_code == 202, response.text
    for _ in range(100):
        messages = (
            await client.get(f"/api/v1/chat/threads/{thread_id}/messages")
        ).json()
        if messages and messages[-1]["role"] == "ai":
            return
        await asyncio.sleep(0.01)
    raise AssertionError("Retained chat run did not complete")


async def _messages(client, thread_id: str) -> list[dict]:
    response = await client.get(f"/api/v1/chat/threads/{thread_id}/messages")
    assert response.status_code == 200, response.text
    return response.json()


async def _wait_for_run(app, thread_id: str) -> None:
    lock = await app.state.thread_run_coordinator.acquire_mutation_lease(
        UUID(thread_id)
    )
    await lock.release()


async def _checkpoint_contents(app, thread_id: str, assistant: dict) -> list[str]:
    checkpoint_id = assistant["metadata_json"]["canonical_checkpoint"]["checkpoint_id"]
    checkpoint = await app.state.pdf_chat_checkpoint_history.checkpointer.aget_tuple(
        pdf_chat_agent_config(thread_id, checkpoint_id=checkpoint_id)
    )
    assert checkpoint is not None
    return [
        message.content
        for message in checkpoint.checkpoint["channel_values"]["messages"]
        if getattr(message, "type", None) in {"human", "ai"}
    ]


async def _fork(client, thread_id: str, assistant_message_id: str) -> dict:
    response = await client.post(
        f"/api/v1/chat/threads/{thread_id}/messages/{assistant_message_id}/fork"
    )
    assert response.status_code == 201, response.text
    return response.json()


async def test_fork_creates_named_thread_with_history_through_target(client) -> None:
    project = (await client.post("/api/v1/projects", json={"name": "Forks"})).json()
    source = await _create_thread(client, project["id"], title="Thread A")
    await _run(client, source["id"], "First question")
    await _run(client, source["id"], "Second question")
    source_messages = await _messages(client, source["id"])

    first_fork = await _fork(client, source["id"], source_messages[1]["id"])

    assert first_fork["title"] == "Thread A (2)"
    fork_messages = await _messages(client, first_fork["id"])
    assert [(message["role"], message["content"]) for message in fork_messages] == [
        ("human", "First question"),
        ("ai", "Echo: First question"),
    ]
    assert {message["id"] for message in fork_messages}.isdisjoint(
        {message["id"] for message in source_messages}
    )

    await _run(client, first_fork["id"], "Fork-only question")
    continued_messages = await _messages(client, first_fork["id"])
    assert [message["content"] for message in continued_messages] == [
        "First question",
        "Echo: First question",
        "Fork-only question",
        "Echo: Fork-only question",
    ]
    assert [
        message["content"] for message in await _messages(client, source["id"])
    ] == [
        "First question",
        "Echo: First question",
        "Second question",
        "Echo: Second question",
    ]


async def test_fork_a5_regenerates_and_continues_without_mutating_a10(
    client,
    app,
) -> None:
    project = (await client.post("/api/v1/projects", json={"name": "Deep fork"})).json()
    source = await _create_thread(client, project["id"], title="Ten turns")
    for turn in range(1, 11):
        await _run(client, source["id"], f"Question {turn}")
    source_messages = await _messages(client, source["id"])
    source_a5 = source_messages[9]

    forked = await _fork(client, source["id"], source_a5["id"])
    fork_messages = await _messages(client, forked["id"])

    assert [message["content"] for message in fork_messages] == [
        content
        for turn in range(1, 6)
        for content in (f"Question {turn}", f"Echo: Question {turn}")
    ]
    assert len(fork_messages) == 10
    assert {message["id"] for message in fork_messages}.isdisjoint(
        {message["id"] for message in source_messages}
    )
    for assistant in fork_messages[1::2]:
        assert (
            assistant["metadata_json"]["canonical_checkpoint"][
                "producer_assistant_run_id"
            ]
            == assistant["id"]
        )

    copied_a5_id = fork_messages[-1]["id"]
    regeneration = await client.post(
        f"/api/v1/chat/threads/{forked['id']}/messages/{fork_messages[-2]['id']}/regenerate",
        json={"expected_assistant_message_id": copied_a5_id},
    )
    assert regeneration.status_code == 202, regeneration.text
    await _wait_for_run(app, forked["id"])
    regenerated = await _messages(client, forked["id"])
    assert len(regenerated) == 10
    assert regenerated[-1]["id"] != copied_a5_id
    assert regenerated[-1]["content"] == "Echo: Question 5"

    await _run(client, forked["id"], "Fork-only question")
    continued = await _messages(client, forked["id"])
    assert [message["content"] for message in continued[-2:]] == [
        "Fork-only question",
        "Echo: Fork-only question",
    ]

    copied_a3 = regenerated[5]
    nested_fork = await _fork(client, forked["id"], copied_a3["id"])
    nested_messages = await _messages(client, nested_fork["id"])
    assert [message["content"] for message in nested_messages] == [
        content
        for turn in range(1, 4)
        for content in (f"Question {turn}", f"Echo: Question {turn}")
    ]
    assert await _messages(client, source["id"]) == source_messages


async def test_fork_and_next_submit_ignore_newer_raw_checkpoint_branches(
    client,
    app,
) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": "Exact fork head"})
    ).json()
    source = await _create_thread(client, project["id"], title="Canonical source")
    await _run(client, source["id"], "First")
    await _run(client, source["id"], "Second")
    source_messages = await _messages(client, source["id"])
    first_assistant = source_messages[1]
    second_assistant = source_messages[3]
    second_ref = second_assistant["metadata_json"]["canonical_checkpoint"]

    rogue_source_assistant_id = uuid4()
    await app.state.pdf_chat_agent.ainvoke(
        {"messages": [HumanMessage(content="Uncommitted rerun", id=str(uuid4()))]},
        config=pdf_chat_agent_config(
            source["id"],
            checkpoint_id=first_assistant["metadata_json"]["canonical_checkpoint"][
                "checkpoint_id"
            ],
            turn_id=second_ref["turn_id"],
            assistant_run_id=str(rogue_source_assistant_id),
        ),
        context=_pdf_chat_model_call_context(
            project_id=project["id"],
            observability_thread_id=source["id"],
            observability_chat_message_id=str(rogue_source_assistant_id),
            observability_chat_turn_id=second_ref["turn_id"],
        ),
    )

    forked = await _fork(client, source["id"], second_assistant["id"])
    fork_messages = await _messages(client, forked["id"])
    assert await _checkpoint_contents(app, forked["id"], fork_messages[-1]) == [
        "First",
        "Echo: First",
        "Second",
        "Echo: Second",
    ]

    copied_ref = fork_messages[-1]["metadata_json"]["canonical_checkpoint"]
    rogue_fork_turn_id = uuid4()
    rogue_fork_assistant_id = uuid4()
    await app.state.pdf_chat_agent.ainvoke(
        {"messages": [HumanMessage(content="Raw-latest only", id=str(uuid4()))]},
        config=pdf_chat_agent_config(
            forked["id"],
            checkpoint_id=copied_ref["checkpoint_id"],
            turn_id=str(rogue_fork_turn_id),
            assistant_run_id=str(rogue_fork_assistant_id),
        ),
        context=_pdf_chat_model_call_context(
            project_id=project["id"],
            observability_thread_id=forked["id"],
            observability_chat_message_id=str(rogue_fork_assistant_id),
            observability_chat_turn_id=str(rogue_fork_turn_id),
        ),
    )

    await _run(client, forked["id"], "Canonical continuation")
    continued = await _messages(client, forked["id"])
    assert await _checkpoint_contents(app, forked["id"], continued[-1]) == [
        "First",
        "Echo: First",
        "Second",
        "Echo: Second",
        "Canonical continuation",
        "Echo: Canonical continuation",
    ]


async def test_fork_failed_next_turn_can_regenerate_unanswered_human(
    client,
    app,
) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": "Fork recovery"})
    ).json()
    source = await _create_thread(client, project["id"], title="Source")
    await _run(client, source["id"], "First")
    source_messages = await _messages(client, source["id"])
    forked = await _fork(client, source["id"], source_messages[-1]["id"])

    compiled_agent = app.state.pdf_chat_agent
    failing = _RecordingFailingAgent()
    app.state.pdf_chat_agent = failing
    failed_admission = await client.post(
        f"/api/v1/chat/threads/{forked['id']}/runs",
        json={"message": "Retry me"},
    )
    assert failed_admission.status_code == 202
    await _wait_for_run(app, forked["id"])
    failed_messages = await _messages(client, forked["id"])
    assert [message["content"] for message in failed_messages] == [
        "First",
        "Echo: First",
        "Retry me",
    ]

    app.state.pdf_chat_agent = compiled_agent
    regeneration = await client.post(
        f"/api/v1/chat/threads/{forked['id']}/messages/{failed_messages[-1]['id']}/regenerate",
        json={},
    )
    assert regeneration.status_code == 202, regeneration.text
    await _wait_for_run(app, forked["id"])
    recovered = await _messages(client, forked["id"])
    assert [message["content"] for message in recovered] == [
        "First",
        "Echo: First",
        "Retry me",
        "Echo: Retry me",
    ]
    assert await _messages(client, source["id"]) == source_messages


async def test_fork_names_increment_across_the_same_lineage(client) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": "Fork names"})
    ).json()
    source = await _create_thread(client, project["id"], title="Thread A")
    await _run(client, source["id"], "Question")
    source_assistant = (await _messages(client, source["id"]))[1]

    second = await _fork(client, source["id"], source_assistant["id"])
    third = await _fork(client, source["id"], source_assistant["id"])
    second_assistant = (await _messages(client, second["id"]))[1]
    fourth = await _fork(client, second["id"], second_assistant["id"])

    assert [second["title"], third["title"], fourth["title"]] == [
        "Thread A (2)",
        "Thread A (3)",
        "Thread A (4)",
    ]


async def test_renamed_fork_starts_new_naming_lineage_without_reusing_old_number(
    client,
) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": "Renamed forks"})
    ).json()
    source = await _create_thread(client, project["id"], title="Thread A")
    await _run(client, source["id"], "Question")
    source_assistant = (await _messages(client, source["id"]))[1]
    second = await _fork(client, source["id"], source_assistant["id"])

    rename_response = await client.patch(
        f"/api/v1/chat/threads/{second['id']}",
        json={"title": "  My   fork  "},
    )
    assert rename_response.status_code == 200, rename_response.text
    assert rename_response.json()["title"] == "My fork"

    renamed_assistant = (await _messages(client, second["id"]))[1]
    renamed_child = await _fork(client, second["id"], renamed_assistant["id"])
    original_child = await _fork(client, source["id"], source_assistant["id"])

    assert renamed_child["title"] == "My fork (2)"
    assert original_child["title"] == "Thread A (3)"


async def test_fork_rejects_non_assistant_target(client) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": "Invalid fork"})
    ).json()
    thread = await _create_thread(client, project["id"], title="Thread")
    await _run(client, thread["id"], "Question")
    human_message = (await _messages(client, thread["id"]))[0]

    response = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/messages/{human_message['id']}/fork"
    )

    assert response.status_code == 409
    assert response.json()["error"]["code"] == "chat_invalid_fork_target"


async def test_fork_rejects_live_failed_and_unknown_assistant_ids(client, app) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": "Transient targets"})
    ).json()

    live_thread = await _create_thread(client, project["id"], title="Live")
    blocking = _RecordingBlockingAgent()
    app.state.pdf_chat_agent = blocking
    admitted = await client.post(
        f"/api/v1/chat/threads/{live_thread['id']}/runs",
        json={"message": "Still running"},
    )
    assert admitted.status_code == 202
    await asyncio.wait_for(blocking.started.wait(), timeout=1)
    assert blocking.assistant_message_id is not None

    live_response = await asyncio.wait_for(
        client.post(
            f"/api/v1/chat/threads/{live_thread['id']}/messages/{blocking.assistant_message_id}/fork"
        ),
        timeout=1,
    )
    assert live_response.status_code == 409
    assert live_response.json()["error"]["code"] == "chat_invalid_fork_target"
    await client.delete(f"/api/v1/chat/threads/{live_thread['id']}/runs/current")
    await _wait_for_run(app, live_thread["id"])

    failed_thread = await _create_thread(client, project["id"], title="Failed")
    failing = _RecordingFailingAgent()
    app.state.pdf_chat_agent = failing
    failed_admission = await client.post(
        f"/api/v1/chat/threads/{failed_thread['id']}/runs",
        json={"message": "Fails"},
    )
    assert failed_admission.status_code == 202
    await _wait_for_run(app, failed_thread["id"])
    assert failing.assistant_message_id is not None

    for target_id in (failing.assistant_message_id, str(uuid4())):
        response = await client.post(
            f"/api/v1/chat/threads/{failed_thread['id']}/messages/{target_id}/fork"
        )
        assert response.status_code == 409
        assert response.json()["error"]["code"] == "chat_invalid_fork_target"


async def test_fork_rolls_back_thread_when_checkpoint_history_is_missing(
    client,
    app,
) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": "Missing checkpoint"})
    ).json()
    source = await _create_thread(client, project["id"], title="Source")
    await _run(client, source["id"], "Question")
    assistant_message = (await _messages(client, source["id"]))[1]
    await app.state.pdf_chat_checkpoint_history.delete_thread(UUID(source["id"]))

    response = await client.post(
        f"/api/v1/chat/threads/{source['id']}/messages/{assistant_message['id']}/fork"
    )

    assert response.status_code == 409
    assert response.json()["error"]["code"] == "chat_checkpoint_unavailable"
    threads = (
        await client.get(f"/api/v1/projects/{project['id']}/chat/threads")
    ).json()
    assert [thread["id"] for thread in threads] == [source["id"]]


async def test_fork_revalidates_assistant_after_membership_and_source_lease(
    client,
    app,
    session_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": "Fork revalidation"})
    ).json()
    source = await _create_thread(client, project["id"], title="Source")
    await _run(client, source["id"], "Question")
    assistant = (await _messages(client, source["id"]))[-1]
    coordinator = app.state.thread_run_coordinator
    history = app.state.pdf_chat_checkpoint_history
    membership_attempted = asyncio.Event()
    allow_membership = asyncio.Event()
    original_membership_acquire = coordinator.acquire_project_membership_lease
    original_checkpoint_fork = history.fork_thread_at_assistant_turn
    checkpoint_fork_calls = 0

    async def paused_membership_acquire(project_id: UUID):
        membership_attempted.set()
        await allow_membership.wait()
        return await original_membership_acquire(project_id)

    async def observed_checkpoint_fork(*args, **kwargs):
        nonlocal checkpoint_fork_calls
        checkpoint_fork_calls += 1
        return await original_checkpoint_fork(*args, **kwargs)

    monkeypatch.setattr(
        coordinator,
        "acquire_project_membership_lease",
        paused_membership_acquire,
    )
    monkeypatch.setattr(
        history,
        "fork_thread_at_assistant_turn",
        observed_checkpoint_fork,
    )

    fork = asyncio.create_task(
        client.post(
            f"/api/v1/chat/threads/{source['id']}/messages/{assistant['id']}/fork"
        )
    )
    await asyncio.wait_for(membership_attempted.wait(), timeout=2)
    async with session_factory() as session:
        persisted_assistant = await session.get(ChatMessage, UUID(assistant["id"]))
        assert persisted_assistant is not None
        await session.delete(persisted_assistant)
        await session.commit()
    allow_membership.set()

    response = await fork

    assert response.status_code == 409
    assert response.json()["error"]["code"] == "chat_invalid_fork_target"
    assert checkpoint_fork_calls == 0
    threads = (
        await client.get(f"/api/v1/projects/{project['id']}/chat/threads")
    ).json()
    assert [thread["id"] for thread in threads] == [source["id"]]


async def test_partial_checkpoint_copy_failure_removes_target_thread_and_namespace(
    client,
    app,
    monkeypatch,
) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": "Copy failure"})
    ).json()
    source = await _create_thread(client, project["id"], title="Source")
    await _run(client, source["id"], "Question")
    source_messages = await _messages(client, source["id"])
    assistant = source_messages[-1]
    history = app.state.pdf_chat_checkpoint_history
    checkpointer = history.checkpointer
    original_aput = checkpointer.aput
    original_delete_thread = history.delete_thread
    put_calls = 0
    deleted_thread_ids: list[UUID] = []

    async def fail_after_one_checkpoint(*args, **kwargs):
        nonlocal put_calls
        put_calls += 1
        if put_calls == 2:
            raise RuntimeError("checkpoint copy failed")
        return await original_aput(*args, **kwargs)

    async def record_delete_thread(thread_id: UUID) -> None:
        deleted_thread_ids.append(thread_id)
        await original_delete_thread(thread_id)

    monkeypatch.setattr(checkpointer, "aput", fail_after_one_checkpoint)
    monkeypatch.setattr(history, "delete_thread", record_delete_thread)

    with pytest.raises(RuntimeError, match="checkpoint copy failed"):
        await client.post(
            f"/api/v1/chat/threads/{source['id']}/messages/{assistant['id']}/fork"
        )

    assert put_calls == 2
    assert len(deleted_thread_ids) == 1
    assert (
        await checkpointer.aget_tuple(pdf_chat_agent_config(str(deleted_thread_ids[0])))
        is None
    )
    threads = (
        await client.get(f"/api/v1/projects/{project['id']}/chat/threads")
    ).json()
    assert [thread["id"] for thread in threads] == [source["id"]]
    assert await _messages(client, source["id"]) == source_messages


async def test_relational_failure_after_checkpoint_copy_cleans_both_stores(
    client,
    app,
    monkeypatch,
) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": "SQL failure"})
    ).json()
    source = await _create_thread(client, project["id"], title="Source")
    await _run(client, source["id"], "Question")
    source_messages = await _messages(client, source["id"])
    assistant = source_messages[-1]
    history = app.state.pdf_chat_checkpoint_history
    original_delete_thread = history.delete_thread
    original_workspace_read = ChatRepository.thread_workspace_read
    deleted_thread_ids: list[UUID] = []
    workspace_read_failed = False

    async def fail_workspace_read(self, thread, **kwargs):
        nonlocal workspace_read_failed
        if not workspace_read_failed:
            workspace_read_failed = True
            raise RuntimeError("relational fork failed")
        return await original_workspace_read(self, thread, **kwargs)

    async def record_delete_thread(thread_id: UUID) -> None:
        deleted_thread_ids.append(thread_id)
        await original_delete_thread(thread_id)

    monkeypatch.setattr(ChatRepository, "thread_workspace_read", fail_workspace_read)
    monkeypatch.setattr(history, "delete_thread", record_delete_thread)

    with pytest.raises(RuntimeError, match="relational fork failed"):
        await client.post(
            f"/api/v1/chat/threads/{source['id']}/messages/{assistant['id']}/fork"
        )

    assert len(deleted_thread_ids) == 1
    assert (
        await history.checkpointer.aget_tuple(
            pdf_chat_agent_config(str(deleted_thread_ids[0]))
        )
        is None
    )
    threads = (
        await client.get(f"/api/v1/projects/{project['id']}/chat/threads")
    ).json()
    assert [thread["id"] for thread in threads] == [source["id"]]
    assert await _messages(client, source["id"]) == source_messages
