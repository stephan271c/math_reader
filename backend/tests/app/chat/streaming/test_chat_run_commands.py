from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from uuid import UUID, uuid4

import pytest
from fastapi import Request
from langchain_core.messages import AIMessage, AIMessageChunk
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from starlette.requests import ClientDisconnect

from app.chat.agent.checkpoint_history import CanonicalCheckpointRef
from app.chat.agent.input_types import PdfTurnAgentInput
from app.chat.agent.runtime_config import pdf_chat_agent_config
from app.chat.enums import ChatMessageRole
from app.chat.models import ChatMessage
from app.chat.repository import ChatRepository
from app.chat.routes import observe_chat_thread_events
from app.chat.runs.regeneration import IneligibleRegeneration
from app.chat.streaming.langchain_adapter import AGENT_RUNTIME_STEP_METADATA_KEY
from tests.app.chat_streaming_helpers import (
    _CountingStreamingChatModel,
    _cancel_unsettled_task,
    _create_chat_thread,
    _EmptyAgent,
    _FailingAgent,
    _install_test_pdf_chat_agent,
    _message_stream_part,
    _wait_for_run,
)


async def _messages(client, thread_id: str):
    return (await client.get(f"/api/v1/chat/threads/{thread_id}/messages")).json()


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


def _run_payload(
    message: str,
    *,
    message_id: UUID | str | None = None,
    workspace_state: dict[str, object] | None = None,
    **extra: object,
) -> dict[str, object]:
    return {
        "message": message,
        "message_id": str(message_id or uuid4()),
        "selections": [],
        "workspaceState": workspace_state or _workspace_state(),
        **extra,
    }


def _edit_payload(message: str, **extra: object) -> dict[str, object]:
    return {
        "message": message,
        "workspaceState": _workspace_state(),
        **extra,
    }


async def _ineligible_regeneration() -> IneligibleRegeneration:
    return IneligibleRegeneration()


async def _canonical_checkpoint_contents(app, thread_id: str, assistant: dict):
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


def _sse_record(chunk: str) -> tuple[str, dict]:
    fields = dict(line.split(": ", 1) for line in chunk.strip().splitlines())
    return fields["event"], json.loads(fields["data"])


def _sse_records(body: str) -> list[tuple[str, dict]]:
    return [_sse_record(chunk) for chunk in body.strip().split("\n\n") if chunk.strip()]


async def _event_response(app, thread_id: str):
    request = Request({"type": "http", "app": app, "headers": []})
    response = await observe_chat_thread_events(UUID(thread_id), request)
    return response, response.body_iterator


async def test_event_response_cancellation_before_first_yield_closes_subscription(
    client,
    app,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": "Early disconnect"})
    ).json()
    thread = await _create_chat_thread(client, project["id"])
    coordinator = app.state.thread_run_coordinator
    original_subscribe = coordinator.subscribe
    subscriptions = []

    async def observed_subscribe(*args, **kwargs):
        subscription = await original_subscribe(*args, **kwargs)
        subscriptions.append(subscription)
        return subscription

    monkeypatch.setattr(coordinator, "subscribe", observed_subscribe)
    response, event_body = await _event_response(app, thread["id"])
    response_started = asyncio.Event()

    async def receive():
        return {"type": "http.disconnect"}

    async def send(message) -> None:
        assert message["type"] == "http.response.start"
        response_started.set()
        await asyncio.Event().wait()

    response_task = asyncio.create_task(
        response(
            {"type": "http", "asgi": {"spec_version": "2.4"}},
            receive,
            send,
        )
    )
    try:
        await asyncio.wait_for(response_started.wait(), timeout=1)
        response_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await response_task
    finally:
        await _cancel_unsettled_task(response_task)
        await event_body.aclose()

    assert len(subscriptions) == 1
    assert subscriptions[0].closed is True


async def test_event_response_disconnect_before_first_yield_closes_subscription(
    client,
    app,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": "Early send failure"})
    ).json()
    thread = await _create_chat_thread(client, project["id"])
    coordinator = app.state.thread_run_coordinator
    original_subscribe = coordinator.subscribe
    subscriptions = []

    async def observed_subscribe(*args, **kwargs):
        subscription = await original_subscribe(*args, **kwargs)
        subscriptions.append(subscription)
        return subscription

    monkeypatch.setattr(coordinator, "subscribe", observed_subscribe)
    response, event_body = await _event_response(app, thread["id"])

    async def receive():
        return {"type": "http.disconnect"}

    async def send(message) -> None:
        assert message["type"] == "http.response.start"
        raise OSError("client disconnected")

    try:
        with pytest.raises(ClientDisconnect):
            await response(
                {"type": "http", "asgi": {"spec_version": "2.4"}},
                receive,
                send,
            )
    finally:
        await event_body.aclose()

    assert len(subscriptions) == 1
    assert subscriptions[0].closed is True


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


class _SnapshotGateAgent:
    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.context_seen: dict | None = None

    async def astream(
        self,
        agent_input: PdfTurnAgentInput,
        *,
        config: dict,
        context: dict,
        stream_mode: object,
        version: str,
    ) -> AsyncIterator[dict]:
        del agent_input, config, stream_mode, version
        self.started.set()
        await self.release.wait()
        self.context_seen = context
        yield _message_stream_part("Frozen snapshot")


class _CompletedCheckpointHistory:
    """Test boundary for raw agents that intentionally bypass LangGraph."""

    async def canonical_ref_for_completed_assistant(
        self,
        *,
        thread_id: UUID,
        turn_id: UUID,
        assistant_run_id: UUID,
    ) -> CanonicalCheckpointRef:
        del thread_id
        return CanonicalCheckpointRef(
            checkpoint_id=f"completed:{assistant_run_id}",
            turn_id=turn_id,
            producer_assistant_run_id=assistant_run_id,
        )


def _install_completed_checkpoint_history(app) -> None:
    app.state.pdf_chat_checkpoint_history = _CompletedCheckpointHistory()


@pytest.mark.parametrize(
    "payload",
    [
        {"message": "Missing identity"},
        {"message": "Invalid identity", "message_id": "not-a-uuid"},
    ],
)
async def test_start_command_requires_valid_human_message_identity(
    client,
    payload: dict[str, str],
) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": "Submit identity"})
    ).json()
    thread = await _create_chat_thread(client, project["id"])

    response = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs",
        json=payload | {"workspaceState": _workspace_state()},
    )

    assert response.status_code == 422


async def test_start_command_returns_accepted_and_persists_in_background(
    client, app
) -> None:
    _install_test_pdf_chat_agent(app, model=_CountingStreamingChatModel())
    project = (await client.post("/api/v1/projects", json={"name": "Commands"})).json()
    thread = await _create_chat_thread(client, project["id"])
    human_message_id = uuid4()

    response = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs",
        json=_run_payload("Detached", message_id=human_message_id),
    )

    assert response.status_code == 202
    assert response.json() == {
        "threadId": thread["id"],
        "humanMessageId": str(human_message_id),
    }
    for _ in range(100):
        messages = (
            await client.get(f"/api/v1/chat/threads/{thread['id']}/messages")
        ).json()
        if len(messages) == 2:
            break
        await asyncio.sleep(0.01)
    assert [message["content"] for message in messages] == [
        "Detached",
        "Answer 1: Detached",
    ]


async def test_committed_human_id_replay_returns_canonical_without_model_call(
    client,
    app,
) -> None:
    model = _CountingStreamingChatModel()
    _install_test_pdf_chat_agent(app, model=model)
    project = (
        await client.post("/api/v1/projects", json={"name": "Submit replay"})
    ).json()
    thread = await _create_chat_thread(client, project["id"])
    first_human_id = uuid4()

    first = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs",
        json=_run_payload("First payload", message_id=first_human_id),
    )
    assert first.status_code == 202
    await _wait_for_run(app, thread["id"])

    later = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs",
        json=_run_payload("Later mutable state"),
    )
    assert later.status_code == 202
    await _wait_for_run(app, thread["id"])
    assert model._calls == 2

    replay = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs",
        json=_run_payload("Changed replay payload", message_id=first_human_id),
    )
    assert replay.status_code == 202
    assert replay.json() == {
        "threadId": thread["id"],
        "humanMessageId": str(first_human_id),
    }
    assert model._calls == 2
    assert len(await _messages(client, thread["id"])) == 4


async def test_submit_identity_reuse_returns_scoped_errors_instead_of_500(
    client,
    app_factory,
) -> None:
    project_id = await app_factory.create_project(name="Identity conflicts")
    _, first_thread_id = await app_factory.create_thread(project_id=project_id)
    _, second_thread_id = await app_factory.create_thread(project_id=project_id)
    human_id, assistant_id = await app_factory.seed_messages(
        first_thread_id,
        [
            (ChatMessageRole.human, "Canonical human"),
            (ChatMessageRole.ai, "Canonical assistant"),
        ],
    )

    cross_thread = await client.post(
        f"/api/v1/chat/threads/{second_thread_id}/runs",
        json=_run_payload("Must not alias", message_id=human_id),
    )
    wrong_role = await client.post(
        f"/api/v1/chat/threads/{first_thread_id}/runs",
        json=_run_payload("Must not become human", message_id=assistant_id),
    )

    assert cross_thread.status_code == 404, cross_thread.text
    assert cross_thread.json()["error"]["code"] == "chat_thread_not_found"
    assert wrong_role.status_code == 409, wrong_role.text
    assert wrong_role.json()["error"]["code"] == "chat_turn_conflict"


async def test_workspace_mutation_after_admission_cannot_change_agent_snapshot(
    client,
    app,
    app_factory,
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    agent = _SnapshotGateAgent()
    app.state.pdf_chat_agent = agent
    _install_completed_checkpoint_history(app)
    project_id, before_id = await app_factory.create_project_with_document(
        title="before.pdf"
    )
    after_id = await app_factory.add_project_document(
        project_id,
        title="after.pdf",
        with_ocr=False,
    )
    thread = await _create_chat_thread(client, str(project_id))
    before_document_id = str(before_id)

    admitted = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs",
        json=_run_payload(
            "Use the admitted document",
            workspace_state=_workspace_state(before_document_id),
        ),
    )
    assert admitted.status_code == 202
    await asyncio.wait_for(agent.started.wait(), timeout=1)
    admitted_thread = (await client.get(f"/api/v1/chat/threads/{thread['id']}")).json()
    assert admitted_thread["workspaceState"] == _workspace_state(before_document_id) | {
        "schemaVersion": 1
    }

    async with session_factory() as session:
        await ChatRepository(session).update_thread_workspace_state(
            UUID(thread["id"]),
            open_document_ids=[after_id],
            active_document_id=after_id,
            page_by_document_id={after_id: 9},
        )
        await session.commit()
    agent.release.set()
    await _wait_for_run(app, thread["id"])

    assert agent.context_seen is not None
    assert agent.context_seen["currentPdf"] == {
        "name": "before.pdf",
        "document_id": before_document_id,
        "page": {"page_index": 0, "markdown_window": None},
    }


async def test_pre_admission_context_failure_rolls_back_without_run_failure(
    client, app, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": "Rejected admission"})
    ).json()
    thread = await _create_chat_thread(client, project["id"])

    async def fail_context(*_args, **_kwargs) -> None:
        raise RuntimeError("context preparation failed")

    monkeypatch.setattr(
        ChatRepository,
        "replace_context_messages_for_human",
        fail_context,
    )
    with pytest.raises(RuntimeError, match="context preparation failed"):
        await client.post(
            f"/api/v1/chat/threads/{thread['id']}/runs",
            json=_run_payload("Must roll back"),
        )

    assert await _messages(client, thread["id"]) == []
    subscription = await app.state.thread_run_coordinator.subscribe(
        UUID(thread["id"]),
        _ineligible_regeneration,
    )
    assert subscription.initial.activity == "idle"
    assert subscription.initial.error is None
    assert subscription.initial.regeneration.availability == "ineligible"
    await subscription.close()


async def test_retained_run_persists_empty_citation_reasoning_and_tool_effects(
    client, app, app_factory
) -> None:
    class RichAgent:
        async def astream(self, *args, **kwargs):
            del args, kwargs
            yield {
                "type": "messages",
                "data": (
                    AIMessageChunk(
                        content=[
                            {"type": "reasoning", "text": "private"},
                            {"type": "text", "text": "Public"},
                        ]
                    ),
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

    project_id, document_id = await app_factory.create_project_with_document(
        title="active.pdf"
    )
    project = {"id": str(project_id)}
    active_document_id = str(document_id)
    _install_completed_checkpoint_history(app)

    empty_thread = await _create_chat_thread(client, project["id"])
    app.state.pdf_chat_agent = _EmptyAgent()
    assert (
        await client.post(
            f"/api/v1/chat/threads/{empty_thread['id']}/runs",
            json=_run_payload("Empty"),
        )
    ).status_code == 202
    await _wait_for_run(app, empty_thread["id"])
    empty_messages = await _messages(client, empty_thread["id"])
    assert empty_messages[-1]["content"] == ""
    empty_metadata = empty_messages[-1]["metadata_json"]
    assert empty_metadata["empty_response"] is True
    canonical_checkpoint = empty_metadata["canonical_checkpoint"]
    UUID(canonical_checkpoint["turn_id"])
    assert canonical_checkpoint == {
        "checkpoint_id": f"completed:{empty_messages[-1]['id']}",
        "turn_id": canonical_checkpoint["turn_id"],
        "producer_assistant_run_id": empty_messages[-1]["id"],
    }

    rich_thread = await _create_chat_thread(client, project["id"])
    app.state.pdf_chat_agent = RichAgent()
    assert (
        await client.post(
            f"/api/v1/chat/threads/{rich_thread['id']}/runs",
            json=_run_payload(
                "Rich",
                workspace_state=_workspace_state(active_document_id),
            ),
        )
    ).status_code == 202
    await _wait_for_run(app, rich_thread["id"])
    rich_messages = await _messages(client, rich_thread["id"])
    assistant = rich_messages[-1]
    assert assistant["content"] == "Public"
    assert "private" not in assistant["content"]
    assert assistant["metadata_json"]["citation_context"] == {
        "current_pdf_document_id": active_document_id
    }
    assert set(assistant["metadata_json"]) == {
        "canonical_checkpoint",
        "citation_context",
        "ui_parts",
    }
    serialized_metadata = json.dumps(assistant["metadata_json"])
    for live_only_key in ("delta", "reasoning", "sequence", "revision"):
        assert live_only_key not in serialized_metadata
    assert assistant["metadata_json"]["ui_parts"][1] == {
        "type": "tool-list_project_documents",
        "toolCallId": "call-list",
        "state": "input-available",
        "input": {},
        "title": "Listing documents",
    }


async def test_failed_command_regenerates_human_without_duplication(
    client, app
) -> None:
    project = (await client.post("/api/v1/projects", json={"name": "Retry"})).json()
    thread = await _create_chat_thread(client, project["id"])
    app.state.pdf_chat_agent = _FailingAgent()

    admitted = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs",
        json=_run_payload("Try once"),
    )
    assert admitted.status_code == 202
    await _wait_for_run(app, thread["id"])
    failed_messages = await _messages(client, thread["id"])
    assert [message["content"] for message in failed_messages] == ["Try once"]

    _install_test_pdf_chat_agent(app, model=_CountingStreamingChatModel())
    regenerated = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/messages/{failed_messages[0]['id']}/regenerate",
        json={},
    )
    assert regenerated.status_code == 202
    await _wait_for_run(app, thread["id"])
    messages = await _messages(client, thread["id"])
    assert [message["content"] for message in messages] == [
        "Try once",
        "Answer 1: Try once",
    ]


async def test_regeneration_after_initial_persistence_failure_uses_clean_root(
    client, app, monkeypatch
) -> None:
    _install_test_pdf_chat_agent(app, model=_CountingStreamingChatModel())
    project = (
        await client.post(
            "/api/v1/projects", json={"name": "Initial regeneration root"}
        )
    ).json()
    thread = await _create_chat_thread(client, project["id"])
    original_create = ChatRepository.create_message
    fail_assistant = True

    async def fail_one_assistant(self, **kwargs) -> ChatMessage:
        nonlocal fail_assistant
        if fail_assistant and kwargs.get("role") == ChatMessageRole.ai:
            fail_assistant = False
            raise RuntimeError("assistant persistence failed")
        return await original_create(self, **kwargs)

    monkeypatch.setattr(ChatRepository, "create_message", fail_one_assistant)
    await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs",
        json=_run_payload("Try once"),
    )
    await _wait_for_run(app, thread["id"])
    failed = await _messages(client, thread["id"])
    assert [message["content"] for message in failed] == ["Try once"]

    regenerated = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/messages/{failed[0]['id']}/regenerate",
        json={},
    )
    assert regenerated.status_code == 202
    await _wait_for_run(app, thread["id"])
    messages = await _messages(client, thread["id"])
    assert await _canonical_checkpoint_contents(app, thread["id"], messages[-1]) == [
        "Try once",
        "Answer 2: Try once",
    ]


async def test_regenerate_unanswered_later_turn_uses_preceding_checkpoint(
    client, app
) -> None:
    compiled_agent = _install_test_pdf_chat_agent(
        app, model=_CountingStreamingChatModel()
    )
    project = (
        await client.post("/api/v1/projects", json={"name": "Retry ancestry"})
    ).json()
    thread = await _create_chat_thread(client, project["id"])
    await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs",
        json=_run_payload("First"),
    )
    await _wait_for_run(app, thread["id"])

    # This agent fails before writing any target-turn checkpoint. Regeneration
    # must fall back to the preceding canonical assistant checkpoint.
    app.state.pdf_chat_agent = _FailingAgent()
    await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs",
        json=_run_payload("Second"),
    )
    await _wait_for_run(app, thread["id"])
    failed = await _messages(client, thread["id"])
    assert [message["content"] for message in failed] == [
        "First",
        "Answer 1: First",
        "Second",
    ]

    app.state.pdf_chat_agent = compiled_agent
    regenerated = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/messages/{failed[-1]['id']}/regenerate",
        json={},
    )
    assert regenerated.status_code == 202
    await _wait_for_run(app, thread["id"])
    messages = await _messages(client, thread["id"])
    assert len(messages) == 4
    assert messages[-1]["role"] == "ai"


async def test_failed_edit_and_regeneration_preserve_canonical_tail(
    client, app
) -> None:
    _install_test_pdf_chat_agent(app, model=_CountingStreamingChatModel())
    project = (
        await client.post("/api/v1/projects", json={"name": "Replacement failure"})
    ).json()
    thread = await _create_chat_thread(client, project["id"])
    await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs",
        json=_run_payload("Original"),
    )
    await _wait_for_run(app, thread["id"])
    original = await _messages(client, thread["id"])

    app.state.pdf_chat_agent = _FailingAgent()
    regeneration = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/messages/{original[0]['id']}/regenerate",
        json={"expected_assistant_message_id": original[-1]["id"]},
    )
    assert regeneration.status_code == 202
    await _wait_for_run(app, thread["id"])
    assert await _messages(client, thread["id"]) == original

    edit = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/messages/{original[0]['id']}/edit",
        json=_edit_payload("Edited"),
    )
    assert edit.status_code == 202
    await _wait_for_run(app, thread["id"])
    assert await _messages(client, thread["id"]) == original


async def test_failed_regeneration_checkpoint_is_not_base_for_next_submit(
    client, app, monkeypatch
) -> None:
    _install_test_pdf_chat_agent(app, model=_CountingStreamingChatModel())
    project = (
        await client.post("/api/v1/projects", json={"name": "Orphan checkpoint"})
    ).json()
    thread = await _create_chat_thread(client, project["id"])
    await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs",
        json=_run_payload("Original"),
    )
    await _wait_for_run(app, thread["id"])
    original = await _messages(client, thread["id"])

    original_create = ChatRepository.create_message
    fail_assistant = True

    async def fail_one_assistant(self, **kwargs) -> ChatMessage:
        nonlocal fail_assistant
        if fail_assistant and kwargs.get("role") == ChatMessageRole.ai:
            fail_assistant = False
            raise RuntimeError("assistant persistence failed")
        return await original_create(self, **kwargs)

    monkeypatch.setattr(ChatRepository, "create_message", fail_one_assistant)
    await client.post(
        f"/api/v1/chat/threads/{thread['id']}/messages/{original[0]['id']}/regenerate",
        json={"expected_assistant_message_id": original[-1]["id"]},
    )
    await _wait_for_run(app, thread["id"])
    assert await _messages(client, thread["id"]) == original

    await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs",
        json=_run_payload("Next"),
    )
    await _wait_for_run(app, thread["id"])
    messages = await _messages(client, thread["id"])
    assert [message["content"] for message in messages] == [
        "Original",
        "Answer 1: Original",
        "Next",
        "Answer 3: Next",
    ]
    assert await _canonical_checkpoint_contents(app, thread["id"], messages[-1]) == [
        "Original",
        "Answer 1: Original",
        "Next",
        "Answer 3: Next",
    ]


async def test_cancelled_regeneration_keeps_canonical_predecessor(client, app) -> None:
    compiled_agent = _install_test_pdf_chat_agent(
        app, model=_CountingStreamingChatModel()
    )
    checkpoint_history = app.state.pdf_chat_checkpoint_history
    project = (
        await client.post("/api/v1/projects", json={"name": "Cancelled regeneration"})
    ).json()
    thread = await _create_chat_thread(client, project["id"])
    for prompt in ("First", "Second"):
        await client.post(
            f"/api/v1/chat/threads/{thread['id']}/runs",
            json=_run_payload(prompt),
        )
        await _wait_for_run(app, thread["id"])
    canonical = await _messages(client, thread["id"])

    blocking = _BlockingAgent()
    app.state.pdf_chat_agent = blocking
    await client.post(
        f"/api/v1/chat/threads/{thread['id']}/messages/{canonical[-2]['id']}/regenerate",
        json={"expected_assistant_message_id": canonical[-1]["id"]},
    )
    await asyncio.wait_for(blocking.started.wait(), timeout=1)
    await client.delete(f"/api/v1/chat/threads/{thread['id']}/runs/current")
    assert await _messages(client, thread["id"]) == canonical

    app.state.pdf_chat_agent = compiled_agent
    app.state.pdf_chat_checkpoint_history = checkpoint_history
    await client.post(
        f"/api/v1/chat/threads/{thread['id']}/messages/{canonical[-2]['id']}/regenerate",
        json={"expected_assistant_message_id": canonical[-1]["id"]},
    )
    await _wait_for_run(app, thread["id"])
    regenerated = await _messages(client, thread["id"])
    assert await _canonical_checkpoint_contents(app, thread["id"], regenerated[-1]) == [
        "First",
        "Answer 1: First",
        "Second",
        "Answer 3: Second",
    ]


async def test_repeated_regeneration_uses_current_committed_replacement_branch(
    client, app
) -> None:
    _install_test_pdf_chat_agent(app, model=_CountingStreamingChatModel())
    project = (
        await client.post("/api/v1/projects", json={"name": "Repeated regeneration"})
    ).json()
    thread = await _create_chat_thread(client, project["id"])
    for prompt in ("First", "Second"):
        await client.post(
            f"/api/v1/chat/threads/{thread['id']}/runs",
            json=_run_payload(prompt),
        )
        await _wait_for_run(app, thread["id"])

    for _ in range(2):
        current = await _messages(client, thread["id"])
        await client.post(
            f"/api/v1/chat/threads/{thread['id']}/messages/{current[-2]['id']}/regenerate",
            json={"expected_assistant_message_id": current[-1]["id"]},
        )
        await _wait_for_run(app, thread["id"])

    messages = await _messages(client, thread["id"])
    assert await _canonical_checkpoint_contents(app, thread["id"], messages[-1]) == [
        "First",
        "Answer 1: First",
        "Second",
        "Answer 4: Second",
    ]


async def test_edit_rewinds_to_exact_canonical_predecessor(client, app) -> None:
    _install_test_pdf_chat_agent(app, model=_CountingStreamingChatModel())
    project = (
        await client.post("/api/v1/projects", json={"name": "Exact edit"})
    ).json()
    thread = await _create_chat_thread(client, project["id"])
    for prompt in ("First", "Second"):
        await client.post(
            f"/api/v1/chat/threads/{thread['id']}/runs",
            json=_run_payload(prompt),
        )
        await _wait_for_run(app, thread["id"])
    before = await _messages(client, thread["id"])

    await client.post(
        f"/api/v1/chat/threads/{thread['id']}/messages/{before[-2]['id']}/edit",
        json=_edit_payload("Edited second"),
    )
    await _wait_for_run(app, thread["id"])
    messages = await _messages(client, thread["id"])
    assert await _canonical_checkpoint_contents(app, thread["id"], messages[-1]) == [
        "First",
        "Answer 1: First",
        "Edited second",
        "Answer 3: Edited second",
    ]


@pytest.mark.parametrize("operation", ["regenerate", "edit"])
async def test_first_turn_replacement_uses_clean_root(client, app, operation) -> None:
    _install_test_pdf_chat_agent(app, model=_CountingStreamingChatModel())
    project = (
        await client.post("/api/v1/projects", json={"name": "First turn root"})
    ).json()
    thread = await _create_chat_thread(client, project["id"])
    await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs",
        json=_run_payload("Original"),
    )
    await _wait_for_run(app, thread["id"])
    original = await _messages(client, thread["id"])

    if operation == "regenerate":
        response = await client.post(
            f"/api/v1/chat/threads/{thread['id']}/messages/{original[0]['id']}/regenerate",
            json={"expected_assistant_message_id": original[-1]["id"]},
        )
        expected_human = "Original"
    else:
        response = await client.post(
            f"/api/v1/chat/threads/{thread['id']}/messages/{original[0]['id']}/edit",
            json=_edit_payload("Edited"),
        )
        expected_human = "Edited"
    assert response.status_code == 202
    await _wait_for_run(app, thread["id"])
    messages = await _messages(client, thread["id"])
    assert await _canonical_checkpoint_contents(app, thread["id"], messages[-1]) == [
        expected_human,
        f"Answer 2: {expected_human}",
    ]


async def test_successful_edit_and_regeneration_replace_atomically(client, app) -> None:
    model = _CountingStreamingChatModel()
    _install_test_pdf_chat_agent(app, model=model)
    project = (
        await client.post("/api/v1/projects", json={"name": "Replacement success"})
    ).json()
    thread = await _create_chat_thread(client, project["id"])
    await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs",
        json=_run_payload("Original"),
    )
    await _wait_for_run(app, thread["id"])
    messages = await _messages(client, thread["id"])

    regeneration = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/messages/{messages[0]['id']}/regenerate",
        json={"expected_assistant_message_id": messages[-1]["id"]},
    )
    assert regeneration.status_code == 202
    await _wait_for_run(app, thread["id"])
    regenerated_messages = await _messages(client, thread["id"])
    assert [message["content"] for message in regenerated_messages] == [
        "Original",
        "Answer 2: Original",
    ]

    edit = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/messages/{regenerated_messages[0]['id']}/edit",
        json=_edit_payload("Edited"),
    )
    assert edit.status_code == 202
    await _wait_for_run(app, thread["id"])
    assert [
        message["content"] for message in await _messages(client, thread["id"])
    ] == [
        "Edited",
        "Answer 3: Edited",
    ]


async def test_edit_persistence_failure_rolls_back_replacement_and_assistant(
    client, app, monkeypatch
) -> None:
    _install_test_pdf_chat_agent(app, model=_CountingStreamingChatModel())
    project = (await client.post("/api/v1/projects", json={"name": "Rollback"})).json()
    thread = await _create_chat_thread(client, project["id"])
    await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs",
        json=_run_payload("Original"),
    )
    await _wait_for_run(app, thread["id"])
    original = await _messages(client, thread["id"])
    original_create = ChatRepository.create_message

    async def fail_assistant(self, **kwargs) -> ChatMessage:
        if kwargs.get("role") == ChatMessageRole.ai:
            raise RuntimeError("assistant persistence failed")
        return await original_create(self, **kwargs)

    monkeypatch.setattr(ChatRepository, "create_message", fail_assistant)
    response = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/messages/{original[0]['id']}/edit",
        json=_edit_payload("Edited"),
    )
    assert response.status_code == 202
    await _wait_for_run(app, thread["id"])

    assert await _messages(client, thread["id"]) == original


async def test_same_thread_conflicts_while_different_thread_runs(client, app) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": "Concurrency"})
    ).json()
    blocked_thread = await _create_chat_thread(client, project["id"])
    other_thread = await _create_chat_thread(client, project["id"])
    blocking = _BlockingAgent()
    app.state.pdf_chat_agent = blocking

    first = await client.post(
        f"/api/v1/chat/threads/{blocked_thread['id']}/runs",
        json=_run_payload("Blocked"),
    )
    assert first.status_code == 202
    await asyncio.wait_for(blocking.started.wait(), timeout=1)
    conflict = await client.post(
        f"/api/v1/chat/threads/{blocked_thread['id']}/runs",
        json=_run_payload("Duplicate"),
    )
    assert conflict.status_code == 409
    assert conflict.json()["error"]["code"] == "chat_turn_conflict"

    _install_test_pdf_chat_agent(app, model=_CountingStreamingChatModel())
    independent = await client.post(
        f"/api/v1/chat/threads/{other_thread['id']}/runs",
        json=_run_payload("Independent"),
    )
    assert independent.status_code == 202
    await _wait_for_run(app, other_thread["id"])
    assert len(await _messages(client, other_thread["id"])) == 2

    blocking.release.set()
    await _wait_for_run(app, blocked_thread["id"])


async def test_command_response_and_subscribers_can_end_before_persistence(
    client, app
) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": "Detached lifetime"})
    ).json()
    thread = await _create_chat_thread(client, project["id"])
    blocking = _BlockingAgent()
    app.state.pdf_chat_agent = blocking
    _install_completed_checkpoint_history(app)

    accepted = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs",
        json=_run_payload("Persist later"),
    )
    assert accepted.status_code == 202
    await asyncio.wait_for(blocking.started.wait(), timeout=1)
    assert [
        message["content"] for message in await _messages(client, thread["id"])
    ] == ["Persist later"]

    blocking.release.set()
    await _wait_for_run(app, thread["id"])
    assert [
        message["content"] for message in await _messages(client, thread["id"])
    ] == [
        "Persist later",
        "Released",
    ]


async def test_stop_cancels_exact_active_run_and_idle_stop_is_harmless(
    client, app
) -> None:
    project = (await client.post("/api/v1/projects", json={"name": "Stop"})).json()
    thread = await _create_chat_thread(client, project["id"])
    blocking = _BlockingAgent()
    app.state.pdf_chat_agent = blocking
    await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs",
        json=_run_payload("Cancel me"),
    )
    await asyncio.wait_for(blocking.started.wait(), timeout=1)

    stopped = await client.delete(f"/api/v1/chat/threads/{thread['id']}/runs/current")
    assert stopped.status_code == 204
    assert [
        message["content"] for message in await _messages(client, thread["id"])
    ] == ["Cancel me"]
    idle = await client.delete(f"/api/v1/chat/threads/{thread['id']}/runs/current")
    assert idle.status_code == 204

    _install_test_pdf_chat_agent(app, model=_CountingStreamingChatModel())
    regenerated = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/messages/{(await _messages(client, thread['id']))[0]['id']}/regenerate",
        json={},
    )
    assert regenerated.status_code == 202
    await _wait_for_run(app, thread["id"])
    assert len(await _messages(client, thread["id"])) == 2


async def test_thread_deletion_rejects_active_run_then_stop_and_idle_allow_retry(
    client, app
) -> None:
    project = (await client.post("/api/v1/projects", json={"name": "Delete"})).json()
    thread = await _create_chat_thread(client, project["id"])
    blocking = _BlockingAgent()
    app.state.pdf_chat_agent = blocking
    await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs",
        json=_run_payload("Finish before delete"),
    )
    await asyncio.wait_for(blocking.started.wait(), timeout=1)

    deletion = await client.delete(
        f"/api/v1/projects/{project['id']}/chat/threads/{thread['id']}"
    )
    assert deletion.status_code == 409
    assert deletion.json()["error"]["code"] == "chat_turn_conflict"
    assert (await client.get(f"/api/v1/chat/threads/{thread['id']}")).status_code == 200

    assert (
        await client.delete(f"/api/v1/chat/threads/{thread['id']}/runs/current")
    ).status_code == 204

    retry = await client.delete(
        f"/api/v1/projects/{project['id']}/chat/threads/{thread['id']}"
    )
    assert retry.status_code == 204

    assert (
        await client.get(f"/api/v1/chat/threads/{thread['id']}/events")
    ).status_code == 404
    assert (
        await client.post(
            f"/api/v1/chat/threads/{thread['id']}/runs",
            json=_run_payload("Do not recreate"),
        )
    ).status_code == 404


async def test_event_subscription_orders_delete_after_final_scope_validation(
    client,
    app,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = (
        await client.post(
            "/api/v1/projects",
            json={"name": "Event subscription deletion race"},
        )
    ).json()
    thread = await _create_chat_thread(client, project["id"])
    coordinator = app.state.thread_run_coordinator
    original_local_chat_mutation = coordinator.local_chat_mutation
    original_subscribe = coordinator.subscribe
    registration_reached = asyncio.Event()
    allow_registration = asyncio.Event()
    deletion_attempted = asyncio.Event()

    @asynccontextmanager
    async def observed_local_chat_mutation():
        if registration_reached.is_set():
            deletion_attempted.set()
        async with original_local_chat_mutation():
            yield

    async def blocked_subscribe(thread_id, eligibility_loader):
        registration_reached.set()
        await allow_registration.wait()
        return await original_subscribe(thread_id, eligibility_loader)

    monkeypatch.setattr(
        coordinator,
        "local_chat_mutation",
        observed_local_chat_mutation,
    )
    monkeypatch.setattr(coordinator, "subscribe", blocked_subscribe)

    observing = asyncio.create_task(_event_response(app, thread["id"]))
    await registration_reached.wait()
    deleting = asyncio.create_task(
        client.delete(f"/api/v1/projects/{project['id']}/chat/threads/{thread['id']}")
    )
    await deletion_attempted.wait()
    assert not deleting.done()
    allow_registration.set()

    response, event_body = await observing
    deleted = await deleting
    assert response.status_code == 200
    assert deleted.status_code == 204

    initial = _sse_record(await anext(event_body))
    assert initial[1]["threadId"] == thread["id"]
    with pytest.raises(StopAsyncIteration):
        await anext(event_body)

    recreated = await client.put(
        f"/api/v1/projects/{project['id']}/chat/threads/{thread['id']}",
        json={"title": "Recreated after stale subscriber closed"},
    )
    assert recreated.status_code == 200
    with pytest.raises(StopAsyncIteration):
        await anext(event_body)


async def test_command_request_validation_remains_strict(client, app) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": "Validation"})
    ).json()
    thread = await _create_chat_thread(client, project["id"])
    response = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs",
        json=_run_payload("No extras", thread_id=thread["id"]),
    )
    assert response.status_code == 422


async def test_partial_agent_route_validation_does_not_expose_api_key(client) -> None:
    project = (
        await client.post(
            "/api/v1/projects",
            json={"name": "Secret-safe route validation"},
        )
    ).json()
    thread = await _create_chat_thread(client, project["id"])
    secret = "sk-http-route-validation-sentinel"

    response = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs",
        json=_run_payload(
            "Reject a partial route",
            agentModel="partial-model",
            agentApiKey=secret,
        ),
    )

    assert response.status_code == 422
    body = response.json()
    assert body["error"]["code"] == "request_validation_failed"
    assert body["error"]["details"]["issues"] == [
        {
            "path": ["body", "agentBaseUrl"],
            "message": (
                "Value error, agentModel, agentProvider, and agentBaseUrl "
                "must be provided together"
            ),
            "type": "value_error",
        }
    ]
    assert secret not in response.text
    assert secret not in json.dumps(body, sort_keys=True)


async def test_edit_and_regeneration_reject_wrong_state_and_non_latest_targets(
    client, app
) -> None:
    _install_test_pdf_chat_agent(app, model=_CountingStreamingChatModel())
    project = (await client.post("/api/v1/projects", json={"name": "Targets"})).json()
    thread = await _create_chat_thread(client, project["id"])
    for prompt in ("First", "Second"):
        assert (
            await client.post(
                f"/api/v1/chat/threads/{thread['id']}/runs",
                json=_run_payload(prompt),
            )
        ).status_code == 202
        await _wait_for_run(app, thread["id"])
    messages = await _messages(client, thread["id"])

    non_latest_regeneration = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/messages/{messages[0]['id']}/regenerate",
        json={"expected_assistant_message_id": messages[1]["id"]},
    )
    stale_assistant_regeneration = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/messages/{messages[-2]['id']}/regenerate",
        json={"expected_assistant_message_id": messages[1]["id"]},
    )
    wrong_answer_state_regeneration = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/messages/{messages[-2]['id']}/regenerate",
        json={},
    )
    wrong_role_edit = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/messages/{messages[1]['id']}/edit",
        json=_edit_payload("Wrong role"),
    )
    non_latest_edit = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/messages/{messages[0]['id']}/edit",
        json=_edit_payload("Too old"),
    )

    assert non_latest_regeneration.status_code == 409
    assert stale_assistant_regeneration.status_code == 409
    assert wrong_answer_state_regeneration.status_code == 409
    assert wrong_role_edit.status_code == 409
    assert non_latest_edit.status_code == 409


async def test_events_endpoint_emits_real_retained_run_lifecycle(
    client,
    app,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = (await client.post("/api/v1/projects", json={"name": "Events"})).json()
    thread = await _create_chat_thread(client, project["id"])
    blocking = _BlockingAgent()
    app.state.pdf_chat_agent = blocking
    _install_completed_checkpoint_history(app)
    coordinator = app.state.thread_run_coordinator
    original_subscribe = coordinator.subscribe
    subscribed = asyncio.Event()

    async def observed_subscribe(*args, **kwargs):
        subscription = await original_subscribe(*args, **kwargs)
        subscribed.set()
        return subscription

    monkeypatch.setattr(coordinator, "subscribe", observed_subscribe)
    event_request = asyncio.create_task(
        client.get(f"/api/v1/chat/threads/{thread['id']}/events")
    )
    try:
        await asyncio.wait_for(subscribed.wait(), timeout=1)
        admitted = await client.post(
            f"/api/v1/chat/threads/{thread['id']}/runs",
            json=_run_payload("Watch me"),
        )
        assert admitted.status_code == 202
        await asyncio.wait_for(blocking.started.wait(), timeout=1)
        blocking.release.set()
        await _wait_for_run(app, thread["id"])
        assert [
            message["content"] for message in await _messages(client, thread["id"])
        ] == [
            "Watch me",
            "Released",
        ]

        deleted = await client.delete(
            f"/api/v1/projects/{project['id']}/chat/threads/{thread['id']}"
        )
        assert deleted.status_code == 204
        response = await asyncio.wait_for(event_request, timeout=1)
    finally:
        await _cancel_unsettled_task(event_request)

    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["cache-control"] == "no-cache"
    records = _sse_records(response.text)
    event_types = [event_type for event_type, _data in records]
    assert all(event_type == data["type"] for event_type, data in records)
    assert all(data["threadId"] == thread["id"] for _event_type, data in records)

    first_type, first = records[0]
    assert first_type == "thread.run.status"
    assert first["activity"] == "idle"
    assert "activeRunId" not in first

    started_records = [
        (index, data)
        for index, (event_type, data) in enumerate(records)
        if event_type == "thread.run.started"
    ]
    assert len(started_records) == 1
    started_index, started = started_records[0]
    run_id = started["runId"]
    assistant_id = started["assistantId"]
    UUID(run_id)
    UUID(assistant_id)

    chunk_records = [
        (index, data)
        for index, (event_type, data) in enumerate(records)
        if event_type == "thread.run.chunk"
    ]
    assert chunk_records
    assert all(index > started_index for index, _data in chunk_records)
    assert all(data["runId"] == run_id for _index, data in chunk_records)

    start_chunks = [
        data["chunk"]
        for _index, data in chunk_records
        if data["chunk"]["type"] == "start"
    ]
    assert len(start_chunks) == 1
    assert start_chunks[0]["messageId"] == assistant_id
    assert "message_id" not in start_chunks[0]

    text_deltas = [
        (index, data["chunk"]["delta"])
        for index, data in chunk_records
        if data["chunk"]["type"] == "text-delta"
    ]
    assert "".join(delta for _index, delta in text_deltas) == "Released"

    message_changes = [
        (index, data)
        for index, (event_type, data) in enumerate(records)
        if event_type == "thread.messages.changed"
    ]
    assert len(message_changes) == 2
    assert all(data["runId"] == run_id for _index, data in message_changes)
    assert message_changes[-1][0] > text_deltas[-1][0]

    terminal_type, terminal = records[-1]
    assert terminal_type == "thread.run.idle"
    assert terminal["runId"] == run_id
    assert "error" not in terminal
    assert message_changes[-1][0] < len(records) - 1
    assert "thread.run.completed" not in event_types


async def test_events_reconnect_after_failure_observes_regeneration(
    client, app
) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": "Event regeneration"})
    ).json()
    thread = await _create_chat_thread(client, project["id"])
    app.state.pdf_chat_agent = _FailingAgent()
    admitted = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs",
        json=_run_payload("Fail then regenerate"),
    )
    assert admitted.status_code == 202
    await _wait_for_run(app, thread["id"])
    failed_messages = await _messages(client, thread["id"])

    response, event_body = await _event_response(app, thread["id"])
    assert response.headers["content-type"].startswith("text/event-stream")
    initial_record = _sse_record(await anext(event_body))
    _install_test_pdf_chat_agent(app, model=_CountingStreamingChatModel())
    regenerated = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/messages/{failed_messages[0]['id']}/regenerate",
        json={},
    )
    assert regenerated.status_code == 202
    await _wait_for_run(app, thread["id"])
    records = [initial_record]
    while True:
        record = _sse_record(await asyncio.wait_for(anext(event_body), timeout=1))
        records.append(record)
        if record[0] == "thread.run.idle":
            break
    await event_body.aclose()
    initial = initial_record[1]
    assert initial["activity"] == "idle"
    assert initial["error"] == "The assistant response failed."
    assert initial["regeneration"] == {
        "availability": "eligible",
        "target": {"humanMessageId": failed_messages[0]["id"]},
    }
    assert records[-1][0] == "thread.run.idle"
    assert all(event_type != "thread.run.completed" for event_type, _ in records)
