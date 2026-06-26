from __future__ import annotations

from typing import Any
from uuid import UUID, uuid4

import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.chat.enums import ChatMessageRole
from app.chat.repository import ChatRepository
from app.chat.runs.service import ChatRunService
from app.chat.schemas import ChatEditRequest, ChatRerunRequest
from app.chat.streaming.persistence import (
    _assistant_metadata,
    citation_context_from_chat_context,
    persist_assistant_message,
    stream_message_metadata,
)
from tests.app.chat_agent_helpers import _pdf_chat_context
from tests.app.chat_request_helpers import service_request
from tests.app.chat_streaming_helpers import (
    _CountingStreamingChatModel,
    _create_chat_thread,
    _install_test_pdf_chat_agent,
)


async def _fail_list_messages(self: ChatRepository, thread_id: UUID) -> list[Any]:
    del self, thread_id
    raise AssertionError("list_messages should not be used")


def test_assistant_metadata_includes_ui_parts_citations_and_empty_marker() -> None:
    ui_parts = [{"type": "step-start"}]

    assert _assistant_metadata(
        emitted_text="Answer",
        persisted_ui_parts=ui_parts,
        citation_context={"current_pdf_document_id": "doc-active"},
    ) == {
        "ui_parts": ui_parts,
        "citation_context": {"current_pdf_document_id": "doc-active"},
    }
    assert _assistant_metadata(emitted_text="", persisted_ui_parts=[]) == {
        "empty_response": True
    }
    assert _assistant_metadata(emitted_text="Answer", persisted_ui_parts=[]) is None


def test_citation_context_from_chat_context_uses_current_pdf_document_id() -> None:
    assert citation_context_from_chat_context(
        _pdf_chat_context(
            project_id=str(uuid4()),
            current_pdf_document_id="  doc-active  ",
        )
    ) == {"current_pdf_document_id": "doc-active"}
    assert (
        citation_context_from_chat_context(
            _pdf_chat_context(
                project_id=str(uuid4()),
                current_pdf_document_id="   ",
            )
        )
        is None
    )
    assert (
        citation_context_from_chat_context(_pdf_chat_context(project_id=str(uuid4())))
        is None
    )


def test_stream_message_metadata_includes_backend_id_and_optional_citation() -> None:
    assistant_message_id = uuid4()

    assert stream_message_metadata(
        assistant_message_id=assistant_message_id,
        citation_context=None,
    ) == {"backend_message_id": str(assistant_message_id)}
    assert stream_message_metadata(
        assistant_message_id=assistant_message_id,
        citation_context={"current_pdf_document_id": "doc-active"},
    ) == {
        "backend_message_id": str(assistant_message_id),
        "citation_context": {"current_pdf_document_id": "doc-active"},
    }


async def test_rerun_replacement_fails_if_thread_tail_changes(
    client,
    app,
    session_factory: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _CountingStreamingChatModel()
    _install_test_pdf_chat_agent(app, model=model)
    project = (
        await client.post("/api/v1/projects", json={"name": "Stale rerun"})
    ).json()
    thread = await _create_chat_thread(client, project["id"])
    await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs/stream",
        json={"message": "Original stale rerun"},
    )
    messages = (
        await client.get(f"/api/v1/chat/threads/{thread['id']}/messages")
    ).json()

    async with session_factory() as session:
        prepared = await ChatRunService(
            session, service_request(app)
        ).prepare_rerun_for_streaming(
            thread_id=UUID(thread["id"]),
            assistant_message_id=UUID(messages[-1]["id"]),
            payload=ChatRerunRequest(),
        )
    async with session_factory() as session:
        await ChatRepository(session).create_message(
            thread_id=UUID(thread["id"]),
            role=ChatMessageRole.human,
            content="Concurrent human",
        )
        await session.commit()

    monkeypatch.setattr(ChatRepository, "list_messages", _fail_list_messages)
    with pytest.raises(RuntimeError, match="thread messages changed"):
        await persist_assistant_message(
            thread_id=UUID(thread["id"]),
            assistant_message_id=uuid4(),
            turn_id=prepared.turn_id,
            emitted_text="Replacement",
            persisted_ui_parts=[],
            replacement_plan=prepared.replacement_plan,
        )
    monkeypatch.undo()

    messages = (
        await client.get(f"/api/v1/chat/threads/{thread['id']}/messages")
    ).json()
    assert [message["content"] for message in messages] == [
        "Original stale rerun",
        "Answer 1: Original stale rerun",
        "Concurrent human",
    ]


async def test_edit_replacement_fails_if_thread_tail_changes(
    client,
    app,
    session_factory: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _CountingStreamingChatModel()
    _install_test_pdf_chat_agent(app, model=model)
    project = (
        await client.post("/api/v1/projects", json={"name": "Stale edit"})
    ).json()
    thread = await _create_chat_thread(client, project["id"])
    await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs/stream",
        json={"message": "Original stale edit"},
    )
    messages = (
        await client.get(f"/api/v1/chat/threads/{thread['id']}/messages")
    ).json()

    async with session_factory() as session:
        prepared = await ChatRunService(
            session, service_request(app)
        ).prepare_edit_for_streaming(
            thread_id=UUID(thread["id"]),
            human_message_id=UUID(messages[0]["id"]),
            payload=ChatEditRequest(message="Edited stale"),
        )
    async with session_factory() as session:
        await ChatRepository(session).create_message(
            thread_id=UUID(thread["id"]),
            role=ChatMessageRole.ai,
            content="Concurrent answer",
        )
        await session.commit()

    monkeypatch.setattr(ChatRepository, "list_messages", _fail_list_messages)
    with pytest.raises(RuntimeError, match="thread messages changed"):
        await persist_assistant_message(
            thread_id=UUID(thread["id"]),
            assistant_message_id=uuid4(),
            turn_id=prepared.turn_id,
            emitted_text="Replacement",
            persisted_ui_parts=[],
            replacement_plan=prepared.replacement_plan,
        )
    monkeypatch.undo()

    messages = (
        await client.get(f"/api/v1/chat/threads/{thread['id']}/messages")
    ).json()
    assert [message["content"] for message in messages] == [
        "Original stale edit",
        "Answer 1: Original stale edit",
        "Concurrent answer",
    ]


@pytest.mark.parametrize("stored_turn_id", [None, uuid4()])
async def test_rerun_replacement_requires_existing_human_turn_id(
    client,
    app,
    session_factory: async_sessionmaker[AsyncSession],
    stored_turn_id: UUID | None,
) -> None:
    model = _CountingStreamingChatModel()
    _install_test_pdf_chat_agent(app, model=model)
    project = (
        await client.post("/api/v1/projects", json={"name": "Rerun turn id"})
    ).json()
    thread = await _create_chat_thread(client, project["id"])
    await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs/stream",
        json={"message": "Original rerun turn id"},
    )
    messages = (
        await client.get(f"/api/v1/chat/threads/{thread['id']}/messages")
    ).json()

    async with session_factory() as session:
        prepared = await ChatRunService(
            session, service_request(app)
        ).prepare_rerun_for_streaming(
            thread_id=UUID(thread["id"]),
            assistant_message_id=UUID(messages[-1]["id"]),
            payload=ChatRerunRequest(),
        )
    assert prepared.replacement_plan is not None
    assert stored_turn_id != prepared.turn_id

    async with session_factory() as session:
        repository = ChatRepository(session)
        human_message = await repository.get_message(
            thread_id=UUID(thread["id"]),
            message_id=prepared.human_message_id,
        )
        assert human_message is not None
        human_message.turn_id = stored_turn_id
        await session.commit()

    with pytest.raises(RuntimeError, match="has turn id"):
        await persist_assistant_message(
            thread_id=UUID(thread["id"]),
            assistant_message_id=uuid4(),
            turn_id=prepared.turn_id,
            emitted_text="Replacement",
            persisted_ui_parts=[],
            replacement_plan=prepared.replacement_plan,
        )

    messages = (
        await client.get(f"/api/v1/chat/threads/{thread['id']}/messages")
    ).json()
    assert [message["content"] for message in messages] == [
        "Original rerun turn id",
        "Answer 1: Original rerun turn id",
    ]
