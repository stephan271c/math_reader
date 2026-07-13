from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from uuid import UUID

import pytest
from langchain_core.messages import AIMessage, AIMessageChunk

from app.chat.agent.checkpoint_history import CanonicalCheckpointRef
from app.chat.agent.runtime_config import pdf_chat_agent_config
from app.chat.agent.input_types import PdfTurnAgentInput
from app.chat.enums import ChatMessageRole
from app.chat.models import ChatMessage
from app.chat.repository import ChatRepository
from app.chat.streaming.langchain_adapter import AGENT_RUNTIME_STEP_METADATA_KEY
from tests.app.chat_streaming_helpers import (
    _CountingStreamingChatModel,
    _EmptyAgent,
    _FailingAgent,
    _create_chat_thread,
    _install_test_pdf_chat_agent,
    _message_stream_part,
)


async def _wait_for_run(app, thread_id: str) -> None:
    lock = await app.state.thread_run_hub.acquire_mutation_lease(UUID(thread_id))
    await lock.release()


async def _messages(client, thread_id: str):
    return (await client.get(f"/api/v1/chat/threads/{thread_id}/messages")).json()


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


def _sse_records(body: str) -> list[tuple[str, dict]]:
    records: list[tuple[str, dict]] = []
    for block in body.strip().split("\n\n"):
        fields = dict(line.split(": ", 1) for line in block.splitlines())
        records.append((fields["event"], json.loads(fields["data"])))
    return records


async def _wait_for_event_subscriber(app, thread_id: str) -> None:
    for _ in range(100):
        state = app.state.thread_run_hub._states.get(UUID(thread_id))
        if state is not None and state.subscribers:
            return
        await asyncio.sleep(0.01)
    raise AssertionError("event endpoint did not subscribe")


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


async def test_start_command_returns_accepted_and_persists_in_background(
    client, app
) -> None:
    _install_test_pdf_chat_agent(app, model=_CountingStreamingChatModel())
    project = (await client.post("/api/v1/projects", json={"name": "Commands"})).json()
    thread = await _create_chat_thread(client, project["id"])

    response = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs",
        json={"message": "Detached"},
    )

    assert response.status_code == 202
    assert response.json() == {
        "threadId": thread["id"],
        "humanMessageId": response.json()["humanMessageId"],
        "status": "accepted",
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


async def test_workspace_mutation_after_admission_cannot_change_agent_snapshot(
    client, app, app_factory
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
    after_document_id = str(after_id)

    admitted = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs",
        json={
            "message": "Use the admitted document",
            "currentPdfName": "before.pdf",
            "currentPdfDocumentId": before_document_id,
        },
    )
    assert admitted.status_code == 202
    await asyncio.wait_for(agent.started.wait(), timeout=1)

    workspace_update = await client.patch(
        f"/api/v1/chat/threads/{thread['id']}/workspace-state",
        json={
            "openDocumentIds": [after_document_id],
            "activeDocumentId": after_document_id,
            "pageByDocumentId": {after_document_id: 9},
        },
    )
    assert workspace_update.status_code == 200
    agent.release.set()
    await _wait_for_run(app, thread["id"])

    assert agent.context_seen is not None
    assert agent.context_seen["currentPdfName"] == "before.pdf"
    assert agent.context_seen["currentPdfDocumentId"] == before_document_id
    assert agent.context_seen["currentPdfPage"] is None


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
            json={"message": "Must roll back"},
        )

    assert await _messages(client, thread["id"]) == []
    state = app.state.thread_run_hub._states[UUID(thread["id"])]
    assert state.status == "idle"
    assert state.regeneration_target is None
    assert state.authority is None


async def test_retained_run_persists_empty_citation_reasoning_and_tool_effects(
    client, app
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

    project = (await client.post("/api/v1/projects", json={"name": "Effects"})).json()
    _install_completed_checkpoint_history(app)

    empty_thread = await _create_chat_thread(client, project["id"])
    app.state.pdf_chat_agent = _EmptyAgent()
    assert (
        await client.post(
            f"/api/v1/chat/threads/{empty_thread['id']}/runs",
            json={"message": "Empty"},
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
            json={
                "message": "Rich",
                "currentPdfDocumentId": "doc-active",
            },
        )
    ).status_code == 202
    await _wait_for_run(app, rich_thread["id"])
    rich_messages = await _messages(client, rich_thread["id"])
    assistant = rich_messages[-1]
    assert assistant["content"] == "Public"
    assert "private" not in assistant["content"]
    assert assistant["metadata_json"]["citation_context"] == {
        "current_pdf_document_id": "doc-active"
    }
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
        json={"message": "Try once"},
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
        json={"message": "Try once"},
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
        json={"message": "First"},
    )
    await _wait_for_run(app, thread["id"])

    # This agent fails before writing any target-turn checkpoint. Regeneration
    # must fall back to the preceding canonical assistant checkpoint.
    app.state.pdf_chat_agent = _FailingAgent()
    await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs",
        json={"message": "Second"},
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
        json={"message": "Original"},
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
        json={"message": "Edited"},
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
        json={"message": "Original"},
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
        json={"message": "Next"},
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
            json={"message": prompt},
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
            json={"message": prompt},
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
            json={"message": prompt},
        )
        await _wait_for_run(app, thread["id"])
    before = await _messages(client, thread["id"])

    await client.post(
        f"/api/v1/chat/threads/{thread['id']}/messages/{before[-2]['id']}/edit",
        json={"message": "Edited second"},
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
        json={"message": "Original"},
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
            json={"message": "Edited"},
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
        json={"message": "Original"},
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
        json={"message": "Edited"},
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
        json={"message": "Original"},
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
        json={"message": "Edited"},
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
        json={"message": "Blocked"},
    )
    assert first.status_code == 202
    await asyncio.wait_for(blocking.started.wait(), timeout=1)
    conflict = await client.post(
        f"/api/v1/chat/threads/{blocked_thread['id']}/runs",
        json={"message": "Duplicate"},
    )
    assert conflict.status_code == 409
    assert conflict.json()["error"]["code"] == "chat_turn_conflict"

    _install_test_pdf_chat_agent(app, model=_CountingStreamingChatModel())
    independent = await client.post(
        f"/api/v1/chat/threads/{other_thread['id']}/runs",
        json={"message": "Independent"},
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
        json={"message": "Persist later"},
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
        json={"message": "Cancel me"},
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


async def test_thread_deletion_waits_for_run_and_fences_later_observation(
    client, app
) -> None:
    project = (await client.post("/api/v1/projects", json={"name": "Delete"})).json()
    thread = await _create_chat_thread(client, project["id"])
    blocking = _BlockingAgent()
    app.state.pdf_chat_agent = blocking
    await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs",
        json={"message": "Finish before delete"},
    )
    await asyncio.wait_for(blocking.started.wait(), timeout=1)

    deletion = asyncio.create_task(
        client.delete(f"/api/v1/projects/{project['id']}/chat/threads/{thread['id']}")
    )
    await asyncio.sleep(0)
    assert not deletion.done()
    blocking.release.set()
    assert (await asyncio.wait_for(deletion, timeout=2)).status_code == 204

    assert (
        await client.get(f"/api/v1/chat/threads/{thread['id']}/events")
    ).status_code == 404
    assert (
        await client.post(
            f"/api/v1/chat/threads/{thread['id']}/runs",
            json={"message": "Do not recreate"},
        )
    ).status_code == 404


async def test_command_request_validation_remains_strict(client, app) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": "Validation"})
    ).json()
    thread = await _create_chat_thread(client, project["id"])
    response = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs",
        json={"message": "No extras", "thread_id": thread["id"]},
    )
    assert response.status_code == 422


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
                json={"message": prompt},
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
        json={"message": "Wrong role"},
    )
    non_latest_edit = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/messages/{messages[0]['id']}/edit",
        json={"message": "Too old"},
    )

    assert non_latest_regeneration.status_code == 409
    assert stale_assistant_regeneration.status_code == 409
    assert wrong_answer_state_regeneration.status_code == 409
    assert wrong_role_edit.status_code == 409
    assert non_latest_edit.status_code == 409


async def test_events_endpoint_emits_real_retained_run_lifecycle(client, app) -> None:
    project = (await client.post("/api/v1/projects", json={"name": "Events"})).json()
    thread = await _create_chat_thread(client, project["id"])
    blocking = _BlockingAgent()
    app.state.pdf_chat_agent = blocking
    _install_completed_checkpoint_history(app)

    event_request = asyncio.create_task(
        client.get(f"/api/v1/chat/threads/{thread['id']}/events")
    )
    await _wait_for_event_subscriber(app, thread["id"])
    admitted = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs",
        json={"message": "Watch me"},
    )
    assert admitted.status_code == 202
    await asyncio.wait_for(blocking.started.wait(), timeout=1)
    await asyncio.sleep(0.03)
    blocking.release.set()
    await _wait_for_run(app, thread["id"])

    # ASGITransport buffers streaming responses. Eviction closes only this
    # test subscription after the real retained lifecycle has completed.
    await app.state.thread_run_hub.evict(UUID(thread["id"]))
    response = await asyncio.wait_for(event_request, timeout=1)

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["cache-control"] == "no-cache"
    records = _sse_records(response.text)
    event_types = [event_type for event_type, _data in records]
    # Subscription initialization deliberately rebases if admission wins the
    # snapshot barrier, so the first snapshot may already be running.
    assert records[0][1]["snapshot"]["status"] in {"idle", "running"}
    assert any(
        data["snapshot"]["status"] == "running"
        and data["snapshot"].get("assistant") is not None
        for _event_type, data in records
    )
    completed_index = event_types.index("thread.run.completed")
    assert event_types[completed_index - 1] == "thread.messages.changed"
    assert records[completed_index][1]["snapshot"]["status"] == "completed"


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
        json={"message": "Fail then regenerate"},
    )
    assert admitted.status_code == 202
    await _wait_for_run(app, thread["id"])
    failed_messages = await _messages(client, thread["id"])

    reconnect = asyncio.create_task(
        client.get(f"/api/v1/chat/threads/{thread['id']}/events")
    )
    await _wait_for_event_subscriber(app, thread["id"])
    _install_test_pdf_chat_agent(app, model=_CountingStreamingChatModel())
    regenerated = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/messages/{failed_messages[0]['id']}/regenerate",
        json={},
    )
    assert regenerated.status_code == 202
    await _wait_for_run(app, thread["id"])
    await app.state.thread_run_hub.evict(UUID(thread["id"]))
    response = await asyncio.wait_for(reconnect, timeout=1)

    records = _sse_records(response.text)
    initial = records[0][1]["snapshot"]
    assert initial["status"] == "failed"
    assert initial["regenerateResponseTarget"] == {
        "humanMessageId": failed_messages[0]["id"]
    }
    assert any(event_type == "thread.run.completed" for event_type, _ in records)
