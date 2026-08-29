from __future__ import annotations

from datetime import datetime, timezone

from app.chat.context.snapshot import (
    ChatContextBreakdown,
    ChatContextSnapshot,
    tool_contract_fingerprint,
)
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


async def test_matching_persisted_snapshot_is_the_context_endpoint_authority(
    client,
    app,
    app_factory,
    session_factory,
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
        tool_contract_fingerprint=tool_contract_fingerprint(
            await app.state.pdf_chat_agent.context_tools()
        ),
        updated_at=datetime.now(timezone.utc),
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

    response = await client.get(_query(thread_id, 1))

    assert response.status_code == 200
    assert response.json() == snapshot.model_dump(mode="json")

    updated_context = await client.patch(
        "/api/v1/llm/providers/openai/model-context/test-chat-model",
        json={"compaction_threshold_tokens_override": 80_000},
    )
    assert updated_context.status_code == 200

    refreshed = await client.get(_query(thread_id, 1))

    assert refreshed.status_code == 200
    assert refreshed.json() == {
        **snapshot.model_dump(mode="json"),
        "effective_compaction_threshold_tokens": 80_000,
        "compaction_threshold_source": "override",
    }
