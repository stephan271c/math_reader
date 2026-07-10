from __future__ import annotations

from uuid import uuid4

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.chat.agent.runtime_config import pdf_chat_agent_config
from app.chat.models import ChatMessage
from app.chat.runs.service import ChatRunService
from app.documents.models import DocumentChatAnchor
from tests.app.factories import AppTestFactory


async def test_direct_stream_validation_rejects_unknown_and_body_identity_fields(
    client,
    app,
    app_factory: AppTestFactory,
    monkeypatch: pytest.MonkeyPatch,
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    _, thread_id = await app_factory.create_thread()
    assistant_message_id = uuid4()
    human_message_id = uuid4()
    service_calls: list[str] = []
    checkpoint_config = pdf_chat_agent_config(str(thread_id))
    checkpointer = app.state.pdf_chat_checkpoint_history.checkpointer
    checkpoints_before = [
        checkpoint async for checkpoint in checkpointer.alist(checkpoint_config)
    ]

    async def fail_if_service_is_called(*args: object, **kwargs: object) -> None:
        del args, kwargs
        service_calls.append("called")
        raise AssertionError("request validation must run before chat preparation")

    for method_name in (
        "prepare_new_run_for_streaming",
        "prepare_rerun_for_streaming",
        "prepare_edit_for_streaming",
    ):
        monkeypatch.setattr(ChatRunService, method_name, fail_if_service_is_called)

    requests = [
        (
            f"/api/v1/chat/threads/{thread_id}/runs/stream",
            {"message": "new question", "operation": "rerun"},
            "operation",
        ),
        (
            f"/api/v1/chat/threads/{thread_id}/runs/stream",
            {"message": "new question", "thread_id": str(uuid4())},
            "thread_id",
        ),
        (
            f"/api/v1/chat/threads/{thread_id}/messages/"
            f"{assistant_message_id}/rerun/stream",
            {"operation": "rerun"},
            "operation",
        ),
        (
            f"/api/v1/chat/threads/{thread_id}/messages/"
            f"{assistant_message_id}/rerun/stream",
            {"assistant_message_id": str(uuid4())},
            "assistant_message_id",
        ),
        (
            f"/api/v1/chat/threads/{thread_id}/messages/"
            f"{assistant_message_id}/rerun/stream",
            {"message": "silently discarded edit"},
            "message",
        ),
        (
            f"/api/v1/chat/threads/{thread_id}/messages/{human_message_id}/edit/stream",
            {"message": "edited question", "operation": "edit"},
            "operation",
        ),
        (
            f"/api/v1/chat/threads/{thread_id}/messages/{human_message_id}/edit/stream",
            {"message": "edited question", "human_message_id": str(uuid4())},
            "human_message_id",
        ),
        (
            f"/api/v1/chat/threads/{thread_id}/messages/{human_message_id}/edit/stream",
            {"message": "edited question", "message_id": str(uuid4())},
            "message_id",
        ),
    ]

    for path, payload, invalid_field in requests:
        response = await client.post(path, json=payload)

        assert response.status_code == 422, (path, payload, response.text)
        error = response.json()["error"]
        assert error["code"] == "request_validation_failed"
        assert error["details"]["issues"] == [
            {
                "path": ["body", invalid_field],
                "message": "Extra inputs are not permitted",
                "type": "extra_forbidden",
            }
        ]

    assert service_calls == []
    assert (await client.get(f"/api/v1/chat/threads/{thread_id}/messages")).json() == []

    async with session_factory() as session:
        messages = list(
            (
                await session.scalars(
                    select(ChatMessage).where(ChatMessage.thread_id == thread_id)
                )
            ).all()
        )
        anchors = list(
            (
                await session.scalars(
                    select(DocumentChatAnchor).where(
                        DocumentChatAnchor.thread_id == thread_id
                    )
                )
            ).all()
        )

    assert messages == []
    assert anchors == []
    checkpoints_after = [
        checkpoint async for checkpoint in checkpointer.alist(checkpoint_config)
    ]
    assert checkpoints_after == checkpoints_before == []
