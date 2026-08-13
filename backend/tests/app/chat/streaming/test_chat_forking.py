from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from copy import deepcopy
from uuid import UUID, uuid4

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.chat import routes as chat_routes
from app.chat.agent.input_types import PdfTurnAgentInput
from app.chat.agent.runtime_config import (
    CHAT_ASSISTANT_RUN_ID_METADATA_KEY,
    pdf_chat_agent_config,
)
from app.chat.context.assistant_metadata import assistant_metadata_from_storage
from app.chat.context.turn_context_snapshot import TurnContextSnapshot
from app.chat.forking import ChatForkService
from app.chat.models import ChatMessage, ChatThread
from app.chat.repository import ChatRepository
from app.chat.runs.service import PreparedChatRun
from app.chat.streaming.protocol import StartChunk
from app.documents.enums import DocumentChatAnchorSource
from app.documents.models import DocumentChatAnchor
from app.llm_registry.provenance import (
    model_execution_ref_from_message,
    model_execution_refs_from_checkpoint_messages,
)
from tests.app.chat_agent_helpers import _pdf_chat_model_call_context
from tests.app.chat_message_test_support import list_persisted_chat_messages
from tests.app.chat_streaming_helpers import (
    _ReasoningStreamingChatModel,
    _install_test_pdf_chat_agent,
    _start_test_retained_run,
)
from tests.app.factories import AppTestFactory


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
    response = await client.post(
        f"/api/v1/projects/{project_id}/chat/threads",
        headers={"Idempotency-Key": f"test-create-{uuid4()}"},
        json={"title": title},
    )
    assert response.status_code == 200, response.text
    return response.json()


async def _run(client, app, thread_id: str, message: str) -> None:
    del app
    response = await client.post(
        f"/api/v1/chat/threads/{thread_id}/stream",
        json={
            "command": "submit",
            "text": message,
            "workspaceState": _workspace_state(),
            "selections": [],
        },
    )
    assert response.status_code == 200, response.text
    messages = await _messages(client, thread_id)
    assert messages[-1]["role"] == "ai"


async def _messages(client, thread_id: str) -> list[dict]:
    response = await client.get(f"/api/v1/chat/threads/{thread_id}/messages")
    assert response.status_code == 200, response.text
    rows = response.json()["messages"]
    projected: list[dict] = []
    for row in rows:
        item = dict(row)
        if row["role"] == "human":
            item["content"] = row["text"]
            item["metadata_json"] = (
                {"selections": row["selections"]} if "selections" in row else None
            )
        else:
            item["content"] = "".join(
                part["text"] for part in row["parts"] if part["type"] == "text"
            )
            item["metadata_json"] = {"ui_parts": row["parts"]}
            if "citation_context" in row:
                item["metadata_json"]["citation_context"] = row["citation_context"]
        projected.append(item)
    return projected


async def _checkpoint_contents(
    app,
    session_factory: async_sessionmaker[AsyncSession],
    thread_id: str,
    assistant: dict,
) -> list[str]:
    async with session_factory() as session:
        assistant_row = await ChatRepository(session).get_message(
            UUID(thread_id), UUID(assistant["id"])
        )
        assert assistant_row is not None
        assert assistant_row.metadata_json is not None
        checkpoint_id = assistant_row.metadata_json["canonical_checkpoint"][
            "checkpoint_id"
        ]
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


def _capture_checkpoint_fork_targets(
    app,
    monkeypatch: pytest.MonkeyPatch,
) -> list[UUID]:
    checkpoint_forker = app.state.pdf_chat_checkpoint_forker
    original_fork = checkpoint_forker.fork_thread_at_assistant_turn
    target_ids: list[UUID] = []

    async def record_target(*, target_thread_id: UUID, **kwargs):
        target_ids.append(target_thread_id)
        return await original_fork(target_thread_id=target_thread_id, **kwargs)

    monkeypatch.setattr(
        checkpoint_forker,
        "fork_thread_at_assistant_turn",
        record_target,
    )
    return target_ids


def _message_graph_snapshot(messages: list[ChatMessage]) -> list[tuple[object, ...]]:
    return sorted(
        (
            str(message.id),
            str(message.thread_id),
            message.role,
            message.content,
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
    monkeypatch: pytest.MonkeyPatch,
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    project = (await client.post("/api/v1/projects", json={"name": "Forks"})).json()
    document_id = await app_factory.create_document(title="Live fork paper")
    await app_factory.link_document(UUID(project["id"]), document_id)
    source = await _create_thread(client, project["id"], title="Thread A")
    await _run(client, app, source["id"], "First question")
    await _run(client, app, source["id"], "Second question")
    source_messages = await _messages(client, source["id"])
    failed_target_cleanup_calls: list[UUID] = []

    async def record_failed_target_cleanup(target_thread_id: UUID) -> None:
        failed_target_cleanup_calls.append(target_thread_id)

    monkeypatch.setattr(
        app.state.pdf_chat_checkpoint_history,
        "delete_thread",
        record_failed_target_cleanup,
    )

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
    assert first_fork["workspaceState"] == fork_workspace
    source_after_fork = (
        await client.get(f"/api/v1/chat/threads/{source['id']}")
    ).json()
    assert source_after_fork["workspaceState"] == source_workspace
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
    assert failed_target_cleanup_calls == []


async def test_fork_and_regeneration_keep_message_level_reasoning_semantics(
    client,
    app,
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    _install_test_pdf_chat_agent(app, model=_ReasoningStreamingChatModel())
    project = (
        await client.post("/api/v1/projects", json={"name": "Reasoning fork"})
    ).json()
    source = await _create_thread(client, project["id"], title="Reasoning source")
    await _run(client, app, source["id"], "Trace this first")
    await _run(client, app, source["id"], "Trace this second")
    await _run(client, app, source["id"], "Later source suffix")
    source_messages = await _messages(client, source["id"])
    source_assistant = source_messages[-3]
    source_selected_prefix = source_messages[:-2]
    source_later_suffix = source_messages[-2:]
    assert [message["content"] for message in source_later_suffix] == [
        "Later source suffix",
        "Answer with trace",
    ]
    expected_ui_parts = [
        {"type": "reasoning", "text": "Plan exactly.", "state": "done"},
        {"type": "text", "text": "Answer with trace", "state": "done"},
    ]
    assert all(
        assistant["metadata_json"] == {"ui_parts": expected_ui_parts}
        for assistant in source_messages[1::2]
    )

    async with session_factory() as session:
        source_rows = await list_persisted_chat_messages(
            session,
            UUID(source["id"]),
            include_turn_context=True,
        )
        source_metadata_before = [
            deepcopy(row.metadata_json) for row in source_rows[1::2]
        ]
        source_target_assistant_row = source_rows[-3]
        source_target_human_row = source_rows[-4]
        source_target_metadata = assistant_metadata_from_storage(
            source_target_assistant_row.metadata_json,
            message_id=source_target_assistant_row.id,
        )
        source_admitted = TurnContextSnapshot.from_metadata(
            source_target_human_row.turn_context_json
        ).requested_model_route
        source_latest_metadata = assistant_metadata_from_storage(
            source_rows[-1].metadata_json,
            message_id=source_rows[-1].id,
        )
    assert source_target_metadata.canonical_checkpoint is not None
    assert source_target_metadata.model_route is not None
    assert source_latest_metadata.canonical_checkpoint is not None
    source_checkpoint = (
        await app.state.pdf_chat_checkpoint_history.checkpointer.aget_tuple(
            pdf_chat_agent_config(
                source["id"],
                checkpoint_id=(
                    source_target_metadata.canonical_checkpoint.checkpoint_id
                ),
            )
        )
    )
    assert source_checkpoint is not None
    source_checkpoint_messages = deepcopy(
        source_checkpoint.checkpoint["channel_values"]["messages"]
    )
    source_actual = model_execution_refs_from_checkpoint_messages(
        source_checkpoint_messages,
        after_human_message_id=source_target_human_row.id,
    )
    assert source_target_metadata.model_route.requested == source_admitted
    assert source_target_metadata.model_route.actual == source_actual
    source_latest_checkpoint = (
        await app.state.pdf_chat_checkpoint_history.checkpointer.aget_tuple(
            pdf_chat_agent_config(
                source["id"],
                checkpoint_id=(
                    source_latest_metadata.canonical_checkpoint.checkpoint_id
                ),
            )
        )
    )
    assert source_latest_checkpoint is not None
    source_latest_checkpoint_messages = deepcopy(
        source_latest_checkpoint.checkpoint["channel_values"]["messages"]
    )
    source_provenance = [
        (message.id, model_execution_ref_from_message(message))
        for message in source_checkpoint_messages
        if isinstance(message, AIMessage)
    ]
    source_latest_provenance = [
        (message.id, model_execution_ref_from_message(message))
        for message in source_latest_checkpoint_messages
        if isinstance(message, AIMessage)
    ]
    assert source_latest_provenance[:-1] == source_provenance
    assert source_latest_provenance[-1][0] not in {
        message_id for message_id, _ in source_provenance
    }
    assert source_latest_provenance[-1][1] is not None

    forked = await _fork(client, source["id"], source_assistant["id"])
    fork_messages = await _messages(client, forked["id"])
    copied_assistant = fork_messages[-1]
    assert copied_assistant["id"] != source_assistant["id"]
    assert [message["content"] for message in fork_messages] == [
        message["content"] for message in source_selected_prefix
    ]
    assert all(message["content"] != "Later source suffix" for message in fork_messages)
    assert all(
        assistant["metadata_json"] == {"ui_parts": expected_ui_parts}
        for assistant in fork_messages[1::2]
    )

    async with session_factory() as session:
        fork_rows = await list_persisted_chat_messages(
            session,
            UUID(forked["id"]),
            include_turn_context=True,
        )
        copied_target_metadata = assistant_metadata_from_storage(
            fork_rows[-1].metadata_json,
            message_id=fork_rows[-1].id,
        )
        copied_admitted = TurnContextSnapshot.from_metadata(
            fork_rows[-2].turn_context_json
        ).requested_model_route
    assert copied_target_metadata.canonical_checkpoint is not None
    copied_checkpoint = (
        await app.state.pdf_chat_checkpoint_history.checkpointer.aget_tuple(
            pdf_chat_agent_config(
                forked["id"],
                checkpoint_id=(
                    copied_target_metadata.canonical_checkpoint.checkpoint_id
                ),
            )
        )
    )
    assert copied_checkpoint is not None
    copied_checkpoint_messages = copied_checkpoint.checkpoint["channel_values"][
        "messages"
    ]
    assert [
        (message.type, message.content)
        for message in copied_checkpoint_messages
        if isinstance(message, (HumanMessage, AIMessage))
    ] == [
        (message.type, message.content)
        for message in source_checkpoint_messages
        if isinstance(message, (HumanMessage, AIMessage))
    ]
    copied_refs = [
        model_execution_ref_from_message(message)
        for message in copied_checkpoint_messages
        if isinstance(message, AIMessage)
    ]
    source_refs = [
        model_execution_ref_from_message(message)
        for message in source_checkpoint_messages
        if isinstance(message, AIMessage)
    ]
    assert all(ref is not None for ref in copied_refs)
    assert copied_refs == source_refs
    assert len(copied_refs) + 1 == len(source_latest_provenance)
    assert copied_target_metadata.model_route is not None
    copied_actual = model_execution_refs_from_checkpoint_messages(
        copied_checkpoint_messages,
        after_human_message_id=fork_rows[-2].id,
    )
    assert copied_target_metadata.model_route.requested == copied_admitted
    assert copied_target_metadata.model_route.actual == copied_actual

    regenerated_response = await client.post(
        f"/api/v1/chat/threads/{forked['id']}/stream",
        json={
            "command": "regenerate",
            "targetMessageId": copied_assistant["id"],
        },
    )
    assert regenerated_response.status_code == 200, regenerated_response.text
    regenerated = await _messages(client, forked["id"])
    assert regenerated[-1]["id"] != copied_assistant["id"]
    assert regenerated[-1]["metadata_json"] == {"ui_parts": expected_ui_parts}
    assert [message["content"] for message in regenerated[:-1]] == [
        message["content"] for message in source_selected_prefix[:-1]
    ]
    assert all(message["content"] != "Later source suffix" for message in regenerated)

    async with session_factory() as session:
        regenerated_rows = await list_persisted_chat_messages(
            session,
            UUID(forked["id"]),
            include_turn_context=True,
        )
        regenerated_human = regenerated_rows[-2]
        regenerated_assistant = regenerated_rows[-1]
        regenerated_metadata = assistant_metadata_from_storage(
            regenerated_assistant.metadata_json,
            message_id=regenerated_assistant.id,
        )
        admitted = TurnContextSnapshot.from_metadata(
            regenerated_human.turn_context_json
        ).requested_model_route
    assert regenerated_metadata.canonical_checkpoint is not None
    assert regenerated_metadata.model_route is not None
    regenerated_checkpoint = (
        await app.state.pdf_chat_checkpoint_history.checkpointer.aget_tuple(
            pdf_chat_agent_config(
                forked["id"],
                checkpoint_id=regenerated_metadata.canonical_checkpoint.checkpoint_id,
            )
        )
    )
    assert regenerated_checkpoint is not None
    regenerated_checkpoint_messages = regenerated_checkpoint.checkpoint[
        "channel_values"
    ]["messages"]
    assert [
        message.id
        for message in regenerated_checkpoint_messages
        if isinstance(message, HumanMessage)
    ] == [str(fork_rows[0].id), str(regenerated_human.id)]
    assert [
        message.id
        for message in regenerated_checkpoint_messages
        if isinstance(message, AIMessage)
    ][0] == next(
        message.id
        for message in copied_checkpoint_messages
        if isinstance(message, AIMessage)
    )
    assert (
        model_execution_ref_from_message(
            next(
                message
                for message in regenerated_checkpoint_messages
                if isinstance(message, AIMessage)
            )
        )
        == copied_refs[0]
    )
    assert sum(
        isinstance(message, AIMessage) for message in regenerated_checkpoint_messages
    ) == len(copied_refs)
    actual = model_execution_refs_from_checkpoint_messages(
        regenerated_checkpoint_messages,
        after_human_message_id=regenerated_human.id,
    )
    assert regenerated_metadata.model_route.requested == admitted
    assert regenerated_metadata.model_route.actual == actual

    assert await _messages(client, source["id"]) == source_messages
    async with session_factory() as session:
        source_rows_after = await list_persisted_chat_messages(
            session,
            UUID(source["id"]),
            include_turn_context=True,
        )
    assert [row.metadata_json for row in source_rows_after[1::2]] == (
        source_metadata_before
    )
    source_checkpoint_after = (
        await app.state.pdf_chat_checkpoint_history.checkpointer.aget_tuple(
            pdf_chat_agent_config(
                source["id"],
                checkpoint_id=source_target_metadata.canonical_checkpoint.checkpoint_id,
            )
        )
    )
    assert source_checkpoint_after is not None
    assert source_checkpoint_after.checkpoint["channel_values"]["messages"] == (
        source_checkpoint_messages
    )
    source_latest_checkpoint_after = (
        await app.state.pdf_chat_checkpoint_history.checkpointer.aget_tuple(
            pdf_chat_agent_config(
                source["id"],
                checkpoint_id=(
                    source_latest_metadata.canonical_checkpoint.checkpoint_id
                ),
            )
        )
    )
    assert source_latest_checkpoint_after is not None
    assert (
        source_latest_checkpoint_after.checkpoint["channel_values"]["messages"]
        == source_latest_checkpoint_messages
    )


async def test_fork_rejects_active_source_then_succeeds_after_settlement(
    client,
    app,
) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": "Fork fence"})
    ).json()
    source = await _create_thread(client, project["id"], title="Source")
    await _run(client, app, source["id"], "Canonical question")
    assistant = (await _messages(client, source["id"]))[-1]
    release = asyncio.Event()

    async def blocked(_prepared: PreparedChatRun):
        yield StartChunk(messageId=str(uuid4()))
        await release.wait()

    admission = await _start_test_retained_run(
        app,
        project_id=UUID(project["id"]),
        thread_id=UUID(source["id"]),
        stream_factory=blocked,
    )
    assert await anext(admission.reader)

    active_response = await client.post(
        f"/api/v1/chat/threads/{source['id']}/messages/{assistant['id']}/fork",
        json={"workspaceState": _workspace_state()},
    )
    assert active_response.status_code == 409
    assert active_response.json()["error"]["code"] == "chat_run_active"

    release.set()
    async for _chunk in admission.reader:
        pass
    fork = await _fork(client, source["id"], assistant["id"])
    assert fork["project_id"] == project["id"]


async def test_fork_commit_boundary_pauses_source_admission(
    client,
    app,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": "Fork admission gate"})
    ).json()
    source = await _create_thread(client, project["id"], title="Source")
    await _run(client, app, source["id"], "Canonical question")
    assistant = (await _messages(client, source["id"]))[-1]
    fork_boundary_entered = asyncio.Event()
    release_fork = asyncio.Event()
    original_fork = ChatForkService.fork_at_assistant_message

    async def slow_fork(self, **kwargs):
        fork_boundary_entered.set()
        await release_fork.wait()
        return await original_fork(self, **kwargs)

    monkeypatch.setattr(ChatForkService, "fork_at_assistant_message", slow_fork)
    fork_task = asyncio.create_task(
        client.post(
            f"/api/v1/chat/threads/{source['id']}/messages/{assistant['id']}/fork",
            json={"workspaceState": _workspace_state()},
        )
    )
    await asyncio.wait_for(fork_boundary_entered.wait(), timeout=2)

    async def completed(_prepared: PreparedChatRun):
        yield StartChunk(messageId=str(uuid4()))

    admission_task = asyncio.create_task(
        _start_test_retained_run(
            app,
            project_id=UUID(project["id"]),
            thread_id=UUID(source["id"]),
            stream_factory=completed,
        )
    )
    await asyncio.sleep(0)
    assert not admission_task.done()

    release_fork.set()
    fork_response, admission = await asyncio.gather(fork_task, admission_task)
    assert fork_response.status_code == 201, fork_response.text
    async for _chunk in admission.reader:
        pass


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
        prefix_anchor = DocumentChatAnchor(
            document_id=document_id,
            thread_id=source_thread_id,
            message_id=first_human_id,
            selection_index=0,
            source=DocumentChatAnchorSource.submitted_selection,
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
        later_anchor = DocumentChatAnchor(
            document_id=document_id,
            thread_id=source_thread_id,
            message_id=second_human_id,
            selection_index=0,
            source=DocumentChatAnchorSource.submitted_selection,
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
        session.add_all([prefix_anchor, later_anchor])
        await session.flush()
        await session.commit()

        source_row_snapshot = _message_graph_snapshot(
            await list_persisted_chat_messages(session, source_thread_id)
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
        fork_rows = await list_persisted_chat_messages(session, fork_thread_id)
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
        assert len(fork_anchors) == 2
        copied_anchor = next(
            anchor
            for anchor in fork_anchors
            if anchor.source == DocumentChatAnchorSource.submitted_selection
        )
        stable_anchor = next(
            anchor
            for anchor in fork_anchors
            if anchor.source == DocumentChatAnchorSource.thread_anchor
        )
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
        assert stable_anchor.id not in {prefix_anchor.id, copied_anchor.id}
        assert stable_anchor.thread_id == fork_thread_id
        assert stable_anchor.document_id == document_id
        assert stable_anchor.message_id is None
        assert stable_anchor.selection_index is None
        assert stable_anchor.selected_text == "prefix anchor"
        assert stable_anchor.pages_json == copied_anchor.pages_json
        assert stable_anchor.source_offsets_json is None
        assert stable_anchor.sentence_indices_json is None

        source_rows_after = await list_persisted_chat_messages(
            session, source_thread_id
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
    session_factory: async_sessionmaker[AsyncSession],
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
    async with session_factory() as session:
        fork_rows = await list_persisted_chat_messages(session, UUID(forked["id"]))
        for assistant_row in fork_rows[1::2]:
            assert assistant_row.metadata_json is not None
            assert assistant_row.metadata_json["canonical_checkpoint"][
                "producer_assistant_run_id"
            ] == str(assistant_row.id)

    copied_a5_id = fork_messages[-1]["id"]
    regeneration = await client.post(
        f"/api/v1/chat/threads/{forked['id']}/stream",
        json={
            "command": "regenerate",
            "targetMessageId": copied_a5_id,
        },
    )
    assert regeneration.status_code == 200, regeneration.text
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
    session_factory: async_sessionmaker[AsyncSession],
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
    async with session_factory() as session:
        repository = ChatRepository(session)
        first_assistant_row = await repository.get_message(
            UUID(source["id"]), UUID(first_assistant["id"])
        )
        second_assistant_row = await repository.get_message(
            UUID(source["id"]), UUID(second_assistant["id"])
        )
        assert first_assistant_row is not None
        assert first_assistant_row.metadata_json is not None
        assert second_assistant_row is not None
        assert second_assistant_row.metadata_json is not None
        first_ref = dict(first_assistant_row.metadata_json["canonical_checkpoint"])
        second_ref = dict(second_assistant_row.metadata_json["canonical_checkpoint"])

    rogue_source_assistant_id = uuid4()
    await app.state.pdf_chat_agent.ainvoke(
        {"messages": [HumanMessage(content="Uncommitted rerun", id=str(uuid4()))]},
        config=pdf_chat_agent_config(
            source["id"],
            checkpoint_id=first_ref["checkpoint_id"],
            turn_id=second_ref["turn_id"],
            assistant_run_id=str(rogue_source_assistant_id),
        ),
        context=_pdf_chat_model_call_context(
            project_id=project["id"],
            correlation_thread_id=source["id"],
            correlation_chat_message_id=str(rogue_source_assistant_id),
            correlation_chat_turn_id=second_ref["turn_id"],
        ),
    )

    forked = await _fork(client, source["id"], second_assistant["id"])
    fork_messages = await _messages(client, forked["id"])
    assert await _checkpoint_contents(
        app, session_factory, forked["id"], fork_messages[-1]
    ) == [
        "First",
        "Echo: First",
        "Second",
        "Echo: Second",
    ]

    async with session_factory() as session:
        copied_assistant = await ChatRepository(session).get_message(
            UUID(forked["id"]), UUID(fork_messages[-1]["id"])
        )
        assert copied_assistant is not None
        assert copied_assistant.metadata_json is not None
        copied_ref = dict(copied_assistant.metadata_json["canonical_checkpoint"])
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
            correlation_thread_id=forked["id"],
            correlation_chat_message_id=str(rogue_fork_assistant_id),
            correlation_chat_turn_id=str(rogue_fork_turn_id),
        ),
    )

    await _run(client, app, forked["id"], "Canonical continuation")
    continued = await _messages(client, forked["id"])
    assert await _checkpoint_contents(
        app, session_factory, forked["id"], continued[-1]
    ) == [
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
        f"/api/v1/chat/threads/{forked['id']}/stream",
        json={
            "command": "submit",
            "text": "Retry me",
            "workspaceState": _workspace_state(),
            "selections": [],
        },
    )
    assert failed_admission.status_code == 200
    failed_messages = await _messages(client, forked["id"])
    assert [message["content"] for message in failed_messages] == [
        "First",
        "Echo: First",
        "Retry me",
    ]

    app.state.pdf_chat_agent = compiled_agent
    regeneration = await client.post(
        f"/api/v1/chat/threads/{forked['id']}/stream",
        json={
            "command": "regenerate",
            "targetMessageId": failed_messages[-1]["id"],
        },
    )
    assert regeneration.status_code == 200, regeneration.text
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


async def test_fork_rejects_non_assistant_target(
    client,
    app,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": "Invalid fork"})
    ).json()
    thread = await _create_thread(client, project["id"], title="Thread")
    await _run(client, app, thread["id"], "Question")
    human_message = (await _messages(client, thread["id"]))[0]
    cleanup_calls: list[UUID] = []

    async def record_cleanup(target_thread_id: UUID) -> None:
        cleanup_calls.append(target_thread_id)

    monkeypatch.setattr(
        app.state.pdf_chat_checkpoint_history,
        "delete_thread",
        record_cleanup,
    )

    response = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/messages/{human_message['id']}/fork",
        json={"workspaceState": _workspace_state()},
    )

    assert response.status_code == 409
    assert response.json()["error"]["code"] == "chat_invalid_fork_target"
    assert cleanup_calls == []


async def test_fork_rejects_failed_and_unknown_assistant_ids(client, app) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": "Transient targets"})
    ).json()

    failed_thread = await _create_thread(client, project["id"], title="Failed")
    failing = _RecordingFailingAgent()
    app.state.pdf_chat_agent = failing
    failed_admission = await client.post(
        f"/api/v1/chat/threads/{failed_thread['id']}/stream",
        json={
            "command": "submit",
            "text": "Fails",
            "workspaceState": _workspace_state(),
            "selections": [],
        },
    )
    assert failed_admission.status_code == 200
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


async def test_undecodable_earlier_assistant_rolls_back_fork_before_checkpoint_copy(
    client,
    app,
    monkeypatch: pytest.MonkeyPatch,
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    project = (
        await client.post(
            "/api/v1/projects",
            json={"name": "Invalid earlier checkpoint"},
        )
    ).json()
    source = await _create_thread(client, project["id"], title="Source")
    await _run(client, app, source["id"], "First question")
    await _run(client, app, source["id"], "Second question")
    source_messages = await _messages(client, source["id"])
    first_assistant_id = UUID(source_messages[1]["id"])
    target_assistant_id = source_messages[3]["id"]

    async with session_factory() as session:
        first_assistant = await session.get(ChatMessage, first_assistant_id)
        assert first_assistant is not None
        assert first_assistant.metadata_json is not None
        metadata = dict(first_assistant.metadata_json)
        canonical_ref = dict(metadata["canonical_checkpoint"])
        canonical_ref["producer_assistant_run_id"] = "not-a-uuid"
        metadata["canonical_checkpoint"] = canonical_ref
        first_assistant.metadata_json = metadata
        await session.commit()

    checkpoint_copy_calls = 0

    async def reject_checkpoint_copy(*_args, **_kwargs) -> None:
        nonlocal checkpoint_copy_calls
        checkpoint_copy_calls += 1
        raise AssertionError("Malformed SQL metadata must fail before checkpoint copy.")

    monkeypatch.setattr(
        app.state.pdf_chat_checkpoint_forker,
        "fork_thread_at_assistant_turn",
        reject_checkpoint_copy,
    )

    response = await client.post(
        f"/api/v1/chat/threads/{source['id']}/messages/{target_assistant_id}/fork",
        json={"workspaceState": _workspace_state()},
    )

    assert response.status_code == 409
    assert response.json()["error"]["code"] == "chat_checkpoint_unavailable"
    assert checkpoint_copy_calls == 0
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
    await _run(client, app, source["id"], "Question")
    source_messages = await _messages(client, source["id"])
    assistant = source_messages[-1]
    history = app.state.pdf_chat_checkpoint_history
    checkpointer = history.checkpointer
    original_aput = checkpointer.aput
    original_delete_thread = history.delete_thread
    put_calls = 0
    copied_target_ids = _capture_checkpoint_fork_targets(app, monkeypatch)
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
    assert len(copied_target_ids) == 1
    copied_target_id = copied_target_ids[0]
    assert deleted_thread_ids == [copied_target_id]
    assert (
        await checkpointer.aget_tuple(pdf_chat_agent_config(str(copied_target_id)))
        is None
    )
    threads = (
        await client.get(f"/api/v1/projects/{project['id']}/chat/threads")
    ).json()
    assert [thread["id"] for thread in threads] == [source["id"]]
    assert await _messages(client, source["id"]) == source_messages


async def test_failed_fork_cleanup_releases_chat_gates_after_sql_rollback(
    client,
    app,
    monkeypatch: pytest.MonkeyPatch,
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": "Cleanup ordering"})
    ).json()
    source = await _create_thread(client, project["id"], title="Source")
    unrelated = await _create_thread(client, project["id"], title="Unrelated")
    await _run(client, app, source["id"], "Question")
    source_messages = await _messages(client, source["id"])
    assistant = source_messages[-1]
    history = app.state.pdf_chat_checkpoint_history
    original_delete_thread = history.delete_thread
    original_workspace_read = ChatRepository.thread_workspace_read
    cleanup_started = asyncio.Event()
    release_cleanup = asyncio.Event()
    copied_target_ids = _capture_checkpoint_fork_targets(app, monkeypatch)
    cleanup_calls: list[UUID] = []
    workspace_read_failed = False

    async def fail_workspace_read(self, thread, **kwargs):
        nonlocal workspace_read_failed
        if not workspace_read_failed:
            workspace_read_failed = True
            raise RuntimeError("authoritative fork failure")
        return await original_workspace_read(self, thread, **kwargs)

    async def block_checkpoint_cleanup(target_thread_id: UUID) -> None:
        cleanup_calls.append(target_thread_id)
        cleanup_started.set()
        await release_cleanup.wait()
        await original_delete_thread(target_thread_id)

    monkeypatch.setattr(ChatRepository, "thread_workspace_read", fail_workspace_read)
    monkeypatch.setattr(history, "delete_thread", block_checkpoint_cleanup)

    fork_task = asyncio.create_task(
        client.post(
            f"/api/v1/chat/threads/{source['id']}/messages/{assistant['id']}/fork",
            json={"workspaceState": _workspace_state()},
        )
    )
    try:
        await asyncio.wait_for(cleanup_started.wait(), timeout=2)
        assert len(copied_target_ids) == 1
        copied_target_id = copied_target_ids[0]
        assert cleanup_calls == [copied_target_id]

        # Cleanup starts only after rollback: no cloned SQL graph or workspace
        # metadata remains visible while checkpoint deletion is still blocked.
        async with session_factory() as session:
            assert await session.get(ChatThread, copied_target_id) is None
            assert (
                list(
                    (
                        await session.scalars(
                            select(ChatMessage).where(
                                ChatMessage.thread_id == copied_target_id
                            )
                        )
                    ).all()
                )
                == []
            )
            assert await _anchors_for_thread(session, copied_target_id) == []

        # Both the SQL mutation authority and the coarse admission gate are free
        # before the failed-target checkpoint cleanup is allowed to finish.
        async with asyncio.timeout(1):
            async with app.state.chat_mutation_authority.local_chat_mutation():
                pass

        async def completed(_prepared: PreparedChatRun):
            yield StartChunk(messageId=str(uuid4()))

        async with asyncio.timeout(1):
            admission = await _start_test_retained_run(
                app,
                project_id=UUID(project["id"]),
                thread_id=UUID(unrelated["id"]),
                stream_factory=completed,
            )
            async for _chunk in admission.reader:
                pass
    finally:
        release_cleanup.set()

    with pytest.raises(RuntimeError, match="authoritative fork failure"):
        await fork_task

    assert cleanup_calls == [copied_target_id]
    assert (
        await history.checkpointer.aget_tuple(
            pdf_chat_agent_config(str(copied_target_id))
        )
        is None
    )
    threads = (
        await client.get(f"/api/v1/projects/{project['id']}/chat/threads")
    ).json()
    assert {thread["id"] for thread in threads} == {source["id"], unrelated["id"]}
    assert await _messages(client, source["id"]) == source_messages


async def test_failed_fork_cleanup_error_preserves_original_failure_and_logs_target(
    client,
    app,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": "Cleanup error"})
    ).json()
    source = await _create_thread(client, project["id"], title="Source")
    await _run(client, app, source["id"], "Question")
    assistant = (await _messages(client, source["id"]))[-1]
    history = app.state.pdf_chat_checkpoint_history
    original_workspace_read = ChatRepository.thread_workspace_read
    copied_target_ids = _capture_checkpoint_fork_targets(app, monkeypatch)
    cleanup_calls: list[UUID] = []
    warning_calls: list[tuple[str, tuple[object, ...], dict[str, object]]] = []
    workspace_read_failed = False

    async def fail_workspace_read(self, thread, **kwargs):
        nonlocal workspace_read_failed
        if not workspace_read_failed:
            workspace_read_failed = True
            raise RuntimeError("original fork failure")
        return await original_workspace_read(self, thread, **kwargs)

    async def fail_checkpoint_cleanup(target_thread_id: UUID) -> None:
        cleanup_calls.append(target_thread_id)
        raise RuntimeError("checkpoint cleanup failure")

    def record_warning(
        message: str,
        *args: object,
        **kwargs: object,
    ) -> None:
        warning_calls.append((message, args, kwargs))

    monkeypatch.setattr(ChatRepository, "thread_workspace_read", fail_workspace_read)
    monkeypatch.setattr(history, "delete_thread", fail_checkpoint_cleanup)
    monkeypatch.setattr(chat_routes.logger, "warning", record_warning)

    with pytest.raises(RuntimeError, match="original fork failure"):
        await client.post(
            f"/api/v1/chat/threads/{source['id']}/messages/{assistant['id']}/fork",
            json={"workspaceState": _workspace_state()},
        )

    assert len(copied_target_ids) == 1
    copied_target_id = copied_target_ids[0]
    assert cleanup_calls == [copied_target_id]
    assert len(warning_calls) == 1
    message, args, kwargs = warning_calls[0]
    assert "failed chat Fork target" in message
    assert str(copied_target_id) in message % args
    assert kwargs == {"exc_info": True}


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
    cleanup_calls: list[UUID] = []

    async def reject_checkpoint_copy(*args, **kwargs):
        nonlocal checkpoint_copy_calls
        del args, kwargs
        checkpoint_copy_calls += 1
        raise AssertionError("Invalid workspace must fail before checkpoint copying.")

    async def record_cleanup(target_thread_id: UUID) -> None:
        cleanup_calls.append(target_thread_id)

    monkeypatch.setattr(
        app.state.pdf_chat_checkpoint_forker,
        "fork_thread_at_assistant_turn",
        reject_checkpoint_copy,
    )
    monkeypatch.setattr(
        app.state.pdf_chat_checkpoint_history,
        "delete_thread",
        record_cleanup,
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
    assert cleanup_calls == []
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
    copied_target_ids = _capture_checkpoint_fork_targets(app, monkeypatch)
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

    assert len(copied_target_ids) == 1
    copied_target_id = copied_target_ids[0]
    assert deleted_thread_ids == [copied_target_id]
    assert (
        await history.checkpointer.aget_tuple(
            pdf_chat_agent_config(str(copied_target_id))
        )
        is None
    )
    threads = (
        await client.get(f"/api/v1/projects/{project['id']}/chat/threads")
    ).json()
    assert [thread["id"] for thread in threads] == [source["id"]]
    assert await _messages(client, source["id"]) == source_messages
