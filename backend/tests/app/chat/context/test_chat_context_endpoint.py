from __future__ import annotations

from datetime import datetime, timezone
from uuid import uuid4

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from app.chat.context.snapshot import (
    ChatContextBreakdown,
    ChatContextCompactionFacts,
    ChatContextSnapshot,
)
from app.chat.checkpoints import CanonicalCheckpointRef
from app.chat.enums import ChatMessageRole
from app.chat.repository import ChatRepository


def _query(thread_id, revision: int) -> str:
    return (
        f"/api/v1/chat/threads/{thread_id}/context"
        f"?canonicalRevision={revision}"
        "&providerSlug=openai&remoteModelId=test-chat-model"
    )


async def test_empty_and_stale_context_reads_are_typed_not_false_zero(
    client,
    app_factory,
) -> None:
    _, thread_id = await app_factory.create_thread()

    empty = await client.get(_query(thread_id, 0))
    stale = await client.get(_query(thread_id, 1))

    assert empty.status_code == 200
    assert empty.json() == {
        "status": "unavailable",
        "thread_id": str(thread_id),
        "canonical_revision": 0,
        "provider_slug": "openai",
        "remote_model_id": "test-chat-model",
        "reason": "empty_thread",
    }
    assert stale.status_code == 200
    assert stale.json()["reason"] == "stale_revision"
    assert "used_tokens" not in stale.json()


async def test_first_canonical_human_is_accounting_unavailable_not_empty(
    client,
    app_factory,
    session_factory,
) -> None:
    _, thread_id = await app_factory.create_thread()
    await app_factory.seed_messages(
        thread_id,
        [(ChatMessageRole.human, "accepted question")],
    )
    async with session_factory() as session:
        assert await ChatRepository(session).advance_canonical_revision(thread_id) == 1
        await session.commit()

    response = await client.get(_query(thread_id, 1))

    assert response.status_code == 200
    assert response.json()["reason"] == "accounting_unavailable"


@pytest.mark.parametrize("unanswered_state", ["running", "failed", "cancelled"])
async def test_new_human_tail_cannot_relabel_preceding_assistant_checkpoint(
    client,
    app,
    app_factory,
    session_factory,
    monkeypatch,
    unanswered_state: str,
) -> None:
    _, thread_id = await app_factory.create_thread()
    await app_factory.seed_messages(
        thread_id,
        [
            (ChatMessageRole.human, "first question"),
            (ChatMessageRole.ai, "first answer"),
            (ChatMessageRole.human, "second accepted question"),
        ],
    )
    async with session_factory() as session:
        assert await ChatRepository(session).advance_canonical_revision(thread_id) == 1
        await session.commit()

    async def reject_checkpoint_resolution(**_kwargs):
        raise AssertionError("a human SQL tail must not resolve an older checkpoint")

    monkeypatch.setattr(
        app.state.pdf_chat_checkpoint_history,
        "resolve_canonical_head",
        reject_checkpoint_resolution,
    )

    response = await client.get(_query(thread_id, 1))

    assert response.status_code == 200
    assert response.json()["reason"] == "accounting_unavailable", unanswered_state


async def test_context_endpoint_reprojects_canonical_checkpoint_not_stored_snapshot(
    client,
    app,
    app_factory,
    session_factory,
    monkeypatch,
) -> None:
    configured = await client.patch(
        "/api/v1/llm/providers/openai/model-context/test-chat-model",
        json={"context_limit_tokens": 100_000},
    )
    assert configured.status_code == 200
    _, thread_id = await app_factory.create_thread()
    _, assistant_id = await app_factory.seed_messages(
        thread_id,
        [
            (ChatMessageRole.human, "question"),
            (ChatMessageRole.ai, "answer"),
        ],
    )
    snapshot = ChatContextSnapshot(
        thread_id=thread_id,
        canonical_revision=1,
        provider_slug="openai",
        remote_model_id="test-chat-model",
        context_limit_tokens=100_000,
        used_tokens=25,
        remaining_tokens=99_975,
        effective_compaction_threshold_tokens=90_000,
        compaction_threshold_source="default",
        breakdown=ChatContextBreakdown(
            input_tokens=20,
            reasoning_tokens=0,
            tool_call_tokens=0,
            output_tokens=5,
        ),
        accounting_provenance="authoritative",
        updated_at=datetime.now(timezone.utc),
        last_compaction=ChatContextCompactionFacts(
            before_tokens=80,
            after_tokens=25,
            updated_at=datetime.now(timezone.utc),
        ),
    )
    async with session_factory() as session:
        repository = ChatRepository(session)
        assistant = await repository.get_message(thread_id, assistant_id)
        assert assistant is not None
        assistant.metadata_json = {
            "ui_parts": [{"type": "text", "text": "answer", "state": "done"}],
            "checkpoint_id": "checkpoint",
            "context_snapshot": snapshot.model_dump(mode="json"),
        }
        assert await repository.advance_canonical_revision(thread_id) == 1
        await session.commit()

    checkpoint_ref = CanonicalCheckpointRef(
        checkpoint_id="canonical-checkpoint",
        turn_id=uuid4(),
        producer_assistant_run_id=assistant_id,
    )
    canonical_messages = (
        HumanMessage("canonical question " * 20),
        AIMessage("canonical answer " * 20),
    )

    async def resolve_canonical_head(**_kwargs):
        return checkpoint_ref

    async def messages_for_checkpoint(**_kwargs):
        return canonical_messages

    checkpoint_history = app.state.pdf_chat_checkpoint_history
    monkeypatch.setattr(
        checkpoint_history,
        "resolve_canonical_head",
        resolve_canonical_head,
    )
    monkeypatch.setattr(
        checkpoint_history,
        "messages_for_checkpoint",
        messages_for_checkpoint,
    )
    tool_description = "short schema"

    async def context_tools():
        return [
            {
                "name": "external_source_search",
                "description": tool_description,
                "input_schema": {"type": "object"},
            }
        ]

    monkeypatch.setattr(app.state.pdf_chat_agent, "context_tools", context_tools)

    response = await client.get(_query(thread_id, 1))

    assert response.status_code == 200
    projected = response.json()
    assert projected["accounting_provenance"] == "estimated"
    assert projected["used_tokens"] != snapshot.used_tokens
    assert "tool_contract_fingerprint" not in projected
    assert (
        projected["last_compaction"]
        == snapshot.model_dump(mode="json")["last_compaction"]
    )

    tool_description = "expanded schema " * 100
    changed_tools = await client.get(_query(thread_id, 1))

    assert changed_tools.status_code == 200
    changed_projection = changed_tools.json()
    assert changed_projection["canonical_revision"] == projected["canonical_revision"]
    assert changed_projection["used_tokens"] > projected["used_tokens"]

    updated_context = await client.patch(
        "/api/v1/llm/providers/openai/model-context/test-chat-model",
        json={"compaction_threshold_tokens_override": 80_000},
    )
    assert updated_context.status_code == 200

    refreshed = await client.get(_query(thread_id, 1))

    assert refreshed.status_code == 200
    refreshed_projection = refreshed.json()
    assert refreshed_projection["used_tokens"] == changed_projection["used_tokens"]
    assert refreshed_projection["effective_compaction_threshold_tokens"] == 80_000
    assert refreshed_projection["compaction_threshold_source"] == "override"
