from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from uuid import UUID, uuid4

import pytest
from langchain_core.messages import HumanMessage
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.chat.agent.input_types import PdfTurnAgentInput
from app.chat.agent.runtime_config import (
    CHAT_ASSISTANT_RUN_ID_METADATA_KEY,
    pdf_chat_agent_config,
)
from app.chat.models import ChatMessage
from app.chat.repository import ChatRepository
from app.documents.models import DocumentChatAnchor
from app.documents.repositories.chat_anchors import DocumentChatAnchorRepository
from tests.app.chat_agent_helpers import _pdf_chat_model_call_context
from tests.app.chat_streaming_helpers import _wait_for_run
from tests.app.factories import AppTestFactory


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


async def _run(client, app, thread_id: str, message: str) -> None:
    response = await client.post(
        f"/api/v1/chat/threads/{thread_id}/runs",
        json={
            "message": message,
            "message_id": str(uuid4()),
            "workspaceState": _workspace_state(),
            "selections": [],
        },
    )
    assert response.status_code == 202, response.text
    await _wait_for_run(app, thread_id)
    messages = await _messages(client, thread_id)
    assert messages[-1]["role"] == "ai"


async def _messages(client, thread_id: str) -> list[dict]:
    response = await client.get(f"/api/v1/chat/threads/{thread_id}/messages")
    assert response.status_code == 200, response.text
    return response.json()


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


def _workspace_state(
    document_id: str | None = None,
    *,
    page_number: int = 1,
) -> dict[str, object]:
    return {
        "openDocumentIds": [] if document_id is None else [document_id],
        "activeDocumentId": document_id,
        "pageByDocumentId": ({} if document_id is None else {document_id: page_number}),
    }


async def _fork(
    client,
    thread_id: str,
    assistant_message_id: str,
    *,
    workspace_state: dict[str, object] | None = None,
) -> dict:
    response = await client.post(
        f"/api/v1/chat/threads/{thread_id}/messages/{assistant_message_id}/fork",
        json={"workspaceState": workspace_state or _workspace_state()},
    )
    assert response.status_code == 201, response.text
    return response.json()


def _message_graph_snapshot(messages: list[ChatMessage]) -> list[tuple[object, ...]]:
    return sorted(
        (
            str(message.id),
            str(message.thread_id),
            message.role,
            message.content,
            message.is_generated_context,
            message.context_event,
            (
                str(message.context_human_message_id)
                if message.context_human_message_id is not None
                else None
            ),
        )
        for message in messages
    )


async def _anchors_for_thread(
    session: AsyncSession,
    thread_id: UUID,
) -> list[DocumentChatAnchor]:
    return list(
        (
            await session.scalars(
                select(DocumentChatAnchor).where(
                    DocumentChatAnchor.thread_id == thread_id
                )
            )
        ).all()
    )


def _anchor_graph_snapshot(
    anchors: list[DocumentChatAnchor],
) -> list[tuple[str, str, str, str | None]]:
    return sorted(
        (
            str(anchor.id),
            str(anchor.thread_id),
            str(anchor.message_id),
            anchor.selected_text,
        )
        for anchor in anchors
    )


async def test_fork_creates_named_thread_with_history_through_target(
    client,
    app,
    app_factory: AppTestFactory,
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    project = (await client.post("/api/v1/projects", json={"name": "Forks"})).json()
    document_id = await app_factory.create_document(title="Live fork paper")
    await app_factory.link_document(UUID(project["id"]), document_id)
    source = await _create_thread(client, project["id"], title="Thread A")
    await _run(client, app, source["id"], "First question")
    await _run(client, app, source["id"], "Second question")
    source_messages = await _messages(client, source["id"])

    source_workspace = _workspace_state(str(document_id), page_number=2)
    async with session_factory() as session:
        await ChatRepository(session).update_thread_workspace_state(
            UUID(source["id"]),
            open_document_ids=[document_id],
            active_document_id=document_id,
            page_by_document_id={document_id: 2},
        )
        await session.commit()
    fork_workspace = _workspace_state(str(document_id), page_number=9)

    first_fork = await _fork(
        client,
        source["id"],
        source_messages[1]["id"],
        workspace_state=fork_workspace,
    )

    assert first_fork["title"] == "Thread A (2)"
    assert first_fork["workspaceState"] == fork_workspace | {"schemaVersion": 1}
    source_after_fork = (
        await client.get(f"/api/v1/chat/threads/{source['id']}")
    ).json()
    assert source_after_fork["workspaceState"] == source_workspace | {
        "schemaVersion": 1
    }
    fork_messages = await _messages(client, first_fork["id"])
    assert [(message["role"], message["content"]) for message in fork_messages] == [
        ("human", "First question"),
        ("ai", "Echo: First question"),
    ]
    assert {message["id"] for message in fork_messages}.isdisjoint(
        {message["id"] for message in source_messages}
    )

    await _run(client, app, first_fork["id"], "Fork-only question")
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


async def test_fork_copies_only_relational_anchor_prefix(
    client,
    app,
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": "Fork graph"})
    ).json()
    project_id = UUID(project["id"])
    source = await _create_thread(client, project["id"], title="Graph source")
    source_thread_id = UUID(source["id"])
    await _run(client, app, source["id"], "First question")
    await _run(client, app, source["id"], "Second question")
    source_visible = await _messages(client, source["id"])
    first_human_id = UUID(source_visible[0]["id"])
    first_assistant_id = UUID(source_visible[1]["id"])
    second_human_id = UUID(source_visible[2]["id"])

    document_id = await app_factory.create_document(title="Anchored paper")
    await app_factory.link_document(project_id, document_id)

    async with session_factory() as session:
        repository = ChatRepository(session)
        anchor_repository = DocumentChatAnchorRepository(session)
        prefix_anchor = await anchor_repository.create_chat_anchor(
            document_id=document_id,
            thread_id=source_thread_id,
            message_id=first_human_id,
            selected_text="prefix anchor",
            pages_json=[
                {
                    "page_index": 0,
                    "rects": [{"x0": 1, "y0": 2, "x1": 3, "y1": 4}],
                }
            ],
            source_offsets_json={"start": 0, "end": 6},
            sentence_indices_json=[0],
        )
        later_anchor = await anchor_repository.create_chat_anchor(
            document_id=document_id,
            thread_id=source_thread_id,
            message_id=second_human_id,
            selected_text="later anchor",
            pages_json=[
                {
                    "page_index": 1,
                    "rects": [{"x0": 5, "y0": 6, "x1": 7, "y1": 8}],
                }
            ],
            source_offsets_json={"start": 7, "end": 12},
            sentence_indices_json=[1],
        )
        await session.commit()

        source_row_snapshot = _message_graph_snapshot(
            await repository.list_messages(source_thread_id)
        )
        source_anchor_snapshot = _anchor_graph_snapshot([prefix_anchor, later_anchor])
        source_first_assistant = await repository.get_message(
            source_thread_id, first_assistant_id
        )
        assert source_first_assistant is not None
        source_canonical_ref = dict(
            source_first_assistant.metadata_json["canonical_checkpoint"]
        )
        prefix_anchor_id = UUID(str(prefix_anchor.id))

    forked = await _fork(client, source["id"], str(first_assistant_id))
    fork_thread_id = UUID(forked["id"])
    fork_visible = await _messages(client, forked["id"])
    assert [(message["role"], message["content"]) for message in fork_visible] == [
        ("human", "First question"),
        ("ai", "Echo: First question"),
    ]
    fork_human_id = UUID(fork_visible[0]["id"])
    fork_assistant_id = UUID(fork_visible[1]["id"])

    async with session_factory() as session:
        fork_rows = await ChatRepository(session).list_messages(fork_thread_id)
        fork_rows_by_content = {message.content: message for message in fork_rows}
        assert set(fork_rows_by_content) == {
            "First question",
            "Echo: First question",
        }

        copied_assistant = fork_rows_by_content["Echo: First question"]
        copied_canonical_ref = copied_assistant.metadata_json["canonical_checkpoint"]
        assert copied_canonical_ref == {
            **source_canonical_ref,
            "producer_assistant_run_id": str(fork_assistant_id),
        }

        fork_anchors = await _anchors_for_thread(session, fork_thread_id)
        assert len(fork_anchors) == 1
        copied_anchor = fork_anchors[0]
        assert UUID(str(copied_anchor.id)) != prefix_anchor_id
        assert UUID(str(copied_anchor.document_id)) == document_id
        assert UUID(str(copied_anchor.thread_id)) == fork_thread_id
        assert UUID(str(copied_anchor.message_id)) == fork_human_id
        assert copied_anchor.selected_text == "prefix anchor"
        assert copied_anchor.pages_json == [
            {
                "page_index": 0,
                "rects": [{"x0": 1, "y0": 2, "x1": 3, "y1": 4}],
            }
        ]
        assert copied_anchor.source_offsets_json == {"start": 0, "end": 6}
        assert copied_anchor.sentence_indices_json == [0]

        source_rows_after = await ChatRepository(session).list_messages(
            source_thread_id
        )
        assert _message_graph_snapshot(source_rows_after) == source_row_snapshot
        assert (
            _anchor_graph_snapshot(await _anchors_for_thread(session, source_thread_id))
            == source_anchor_snapshot
        )
        source_first_assistant = await session.get(ChatMessage, first_assistant_id)
        assert source_first_assistant is not None
        assert (
            source_first_assistant.metadata_json["canonical_checkpoint"]
            == source_canonical_ref
        )


async def test_fork_a5_regenerates_and_continues_without_mutating_a10(
    client,
    app,
) -> None:
    project = (await client.post("/api/v1/projects", json={"name": "Deep fork"})).json()
    source = await _create_thread(client, project["id"], title="Ten turns")
    for turn in range(1, 11):
        await _run(client, app, source["id"], f"Question {turn}")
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

    await _run(client, app, forked["id"], "Fork-only question")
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
    await _run(client, app, source["id"], "First")
    await _run(client, app, source["id"], "Second")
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

    await _run(client, app, forked["id"], "Canonical continuation")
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
    await _run(client, app, source["id"], "First")
    source_messages = await _messages(client, source["id"])
    forked = await _fork(client, source["id"], source_messages[-1]["id"])

    compiled_agent = app.state.pdf_chat_agent
    failing = _RecordingFailingAgent()
    app.state.pdf_chat_agent = failing
    failed_admission = await client.post(
        f"/api/v1/chat/threads/{forked['id']}/runs",
        json={
            "message": "Retry me",
            "message_id": str(uuid4()),
            "workspaceState": _workspace_state(),
            "selections": [],
        },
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


async def test_fork_names_increment_across_the_same_lineage(client, app) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": "Fork names"})
    ).json()
    source = await _create_thread(client, project["id"], title="Thread A")
    await _run(client, app, source["id"], "Question")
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
    app,
) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": "Renamed forks"})
    ).json()
    source = await _create_thread(client, project["id"], title="Thread A")
    await _run(client, app, source["id"], "Question")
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


async def test_fork_rejects_non_assistant_target(client, app) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": "Invalid fork"})
    ).json()
    thread = await _create_thread(client, project["id"], title="Thread")
    await _run(client, app, thread["id"], "Question")
    human_message = (await _messages(client, thread["id"]))[0]

    response = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/messages/{human_message['id']}/fork",
        json={"workspaceState": _workspace_state()},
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
        json={
            "message": "Still running",
            "message_id": str(uuid4()),
            "workspaceState": _workspace_state(),
            "selections": [],
        },
    )
    assert admitted.status_code == 202
    await asyncio.wait_for(blocking.started.wait(), timeout=1)
    assert blocking.assistant_message_id is not None

    live_response = await asyncio.wait_for(
        client.post(
            f"/api/v1/chat/threads/{live_thread['id']}/messages/{blocking.assistant_message_id}/fork",
            json={"workspaceState": _workspace_state()},
        ),
        timeout=1,
    )
    assert live_response.status_code == 409
    assert live_response.json()["error"]["code"] == "chat_turn_conflict"
    await client.delete(f"/api/v1/chat/threads/{live_thread['id']}/runs/current")
    await _wait_for_run(app, live_thread["id"])

    failed_thread = await _create_thread(client, project["id"], title="Failed")
    failing = _RecordingFailingAgent()
    app.state.pdf_chat_agent = failing
    failed_admission = await client.post(
        f"/api/v1/chat/threads/{failed_thread['id']}/runs",
        json={
            "message": "Fails",
            "message_id": str(uuid4()),
            "workspaceState": _workspace_state(),
            "selections": [],
        },
    )
    assert failed_admission.status_code == 202
    await _wait_for_run(app, failed_thread["id"])
    assert failing.assistant_message_id is not None

    for target_id in (failing.assistant_message_id, str(uuid4())):
        response = await client.post(
            f"/api/v1/chat/threads/{failed_thread['id']}/messages/{target_id}/fork",
            json={"workspaceState": _workspace_state()},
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
    await _run(client, app, source["id"], "Question")
    assistant_message = (await _messages(client, source["id"]))[1]
    await app.state.pdf_chat_checkpoint_history.delete_thread(UUID(source["id"]))

    response = await client.post(
        f"/api/v1/chat/threads/{source['id']}/messages/{assistant_message['id']}/fork",
        json={"workspaceState": _workspace_state()},
    )

    assert response.status_code == 409
    assert response.json()["error"]["code"] == "chat_checkpoint_unavailable"
    threads = (
        await client.get(f"/api/v1/projects/{project['id']}/chat/threads")
    ).json()
    assert [thread["id"] for thread in threads] == [source["id"]]


async def test_fork_rejects_active_source_then_stop_and_idle_allow_retry(
    client,
    app,
) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": "Active fork source"})
    ).json()
    source = await _create_thread(client, project["id"], title="Source")
    await _run(client, app, source["id"], "First question")
    assistant = (await _messages(client, source["id"]))[-1]

    blocking = _RecordingBlockingAgent()
    app.state.pdf_chat_agent = blocking
    admitted = await client.post(
        f"/api/v1/chat/threads/{source['id']}/runs",
        json={
            "message": "Active follow-up",
            "message_id": str(uuid4()),
            "workspaceState": _workspace_state(),
            "selections": [],
        },
    )
    assert admitted.status_code == 202
    await blocking.started.wait()

    rejected = await client.post(
        f"/api/v1/chat/threads/{source['id']}/messages/{assistant['id']}/fork",
        json={"workspaceState": _workspace_state()},
    )
    assert rejected.status_code == 409
    assert rejected.json()["error"]["code"] == "chat_turn_conflict"

    assert (
        await client.delete(f"/api/v1/chat/threads/{source['id']}/runs/current")
    ).status_code == 204
    await _wait_for_run(app, source["id"])
    retry = await client.post(
        f"/api/v1/chat/threads/{source['id']}/messages/{assistant['id']}/fork",
        json={"workspaceState": _workspace_state()},
    )
    assert retry.status_code == 201


async def test_partial_checkpoint_copy_failure_removes_target_thread_and_namespace(
    client,
    app,
    monkeypatch,
) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": "Copy failure"})
    ).json()
    source = await _create_thread(client, project["id"], title="Source")
    await _run(client, app, source["id"], "Question")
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
            f"/api/v1/chat/threads/{source['id']}/messages/{assistant['id']}/fork",
            json={"workspaceState": _workspace_state()},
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


async def test_invalid_fork_workspace_leaves_no_clone_or_checkpoint_residue(
    client,
    app,
    app_factory: AppTestFactory,
    monkeypatch,
) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": "Invalid fork"})
    ).json()
    source = await _create_thread(client, project["id"], title="Source")
    await _run(client, app, source["id"], "Question")
    source_messages = await _messages(client, source["id"])
    assistant = source_messages[-1]
    _, foreign_document_id = await app_factory.create_project_with_document()
    checkpoint_copy_calls = 0

    async def reject_checkpoint_copy(*args, **kwargs):
        nonlocal checkpoint_copy_calls
        del args, kwargs
        checkpoint_copy_calls += 1
        raise AssertionError("Invalid workspace must fail before checkpoint copying.")

    monkeypatch.setattr(
        app.state.pdf_chat_checkpoint_history,
        "fork_thread_at_assistant_turn",
        reject_checkpoint_copy,
    )

    response = await client.post(
        f"/api/v1/chat/threads/{source['id']}/messages/{assistant['id']}/fork",
        json={
            "workspaceState": _workspace_state(str(foreign_document_id)),
        },
    )

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "chat_workspace_state_invalid"
    assert checkpoint_copy_calls == 0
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
    await _run(client, app, source["id"], "Question")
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
            f"/api/v1/chat/threads/{source['id']}/messages/{assistant['id']}/fork",
            json={"workspaceState": _workspace_state()},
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
