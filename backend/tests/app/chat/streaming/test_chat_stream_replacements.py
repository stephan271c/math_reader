from __future__ import annotations

from uuid import UUID, uuid4

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.chat.agent.runtime_config import pdf_chat_agent_config
from app.chat.enums import ChatMessageRole
from app.chat.models import ChatMessage
from app.chat.repository import ChatRepository
from app.documents.enums import DocumentChatAnchorSource
from app.documents.models import DocumentChatAnchor

from tests.app.factories import AppTestFactory

from tests.app.chat_streaming_helpers import (
    assert_empty_success_chunks,
    _CountingStreamingChatModel,
    _create_chat_thread,
    _EmptyAgent,
    _FailingAgent,
    _install_test_pdf_chat_agent,
)


async def test_rerun_stream_error_keeps_existing_turn(client, app) -> None:
    model = _CountingStreamingChatModel()
    _install_test_pdf_chat_agent(app, model=model)
    project = (
        await client.post("/api/v1/projects", json={"name": "Rerun failure"})
    ).json()
    thread = await _create_chat_thread(client, project["id"])
    selection = {
        "document_id": str(uuid4()),
        "text": "selected theorem",
        "pages": [{"page_index": 0, "rects": [{"x0": 1, "y0": 2, "x1": 3, "y1": 4}]}],
    }

    await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs/stream",
        json={"message": "Original rerun text", "selection": selection},
    )
    original_messages = (
        await client.get(f"/api/v1/chat/threads/{thread['id']}/messages")
    ).json()

    app.state.pdf_chat_agent = _FailingAgent()
    with pytest.raises(RuntimeError, match="bad llm configuration"):
        await client.post(
            f"/api/v1/chat/threads/{thread['id']}/messages/{original_messages[-1]['id']}/rerun/stream",
            json={},
        )

    messages = (
        await client.get(f"/api/v1/chat/threads/{thread['id']}/messages")
    ).json()
    assert messages == original_messages
    assert messages[0]["metadata_json"] == {"selection": selection}


async def test_edit_stream_error_keeps_existing_turn(client, app) -> None:
    model = _CountingStreamingChatModel()
    _install_test_pdf_chat_agent(app, model=model)
    project = (
        await client.post("/api/v1/projects", json={"name": "Edit failure"})
    ).json()
    thread = await _create_chat_thread(client, project["id"])
    selection = {
        "document_id": str(uuid4()),
        "text": "selected lemma",
        "pages": [{"page_index": 0, "rects": [{"x0": 1, "y0": 2, "x1": 3, "y1": 4}]}],
    }

    await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs/stream",
        json={"message": "Original edit text", "selection": selection},
    )
    original_messages = (
        await client.get(f"/api/v1/chat/threads/{thread['id']}/messages")
    ).json()

    app.state.pdf_chat_agent = _FailingAgent()
    with pytest.raises(RuntimeError, match="bad llm configuration"):
        await client.post(
            f"/api/v1/chat/threads/{thread['id']}/messages/{original_messages[0]['id']}/edit/stream",
            json={"message": "Edited text", "selection": None},
        )

    messages = (
        await client.get(f"/api/v1/chat/threads/{thread['id']}/messages")
    ).json()
    assert messages == original_messages
    assert messages[0]["metadata_json"] == {"selection": selection}


async def test_successful_rerun_preserves_saved_selection_and_anchor(
    client,
    app,
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    model = _CountingStreamingChatModel()
    _install_test_pdf_chat_agent(app, model=model)
    project_id, document_id = await app_factory.create_project_with_document()
    _, thread_id = await app_factory.create_thread(project_id=project_id)
    selection = {
        "document_id": str(document_id),
        "text": "selected theorem",
        "pages": [
            {
                "page_index": 0,
                "rects": [{"x0": 1, "y0": 2, "x1": 3, "y1": 4}],
            }
        ],
    }

    initial = await client.post(
        f"/api/v1/chat/threads/{thread_id}/runs/stream",
        json={"message": "Original rerun text", "selection": selection},
    )
    assert initial.status_code == 200
    messages = (await client.get(f"/api/v1/chat/threads/{thread_id}/messages")).json()
    human_message_id = UUID(messages[0]["id"])
    async with session_factory() as session:
        original_anchor = await session.scalar(
            select(DocumentChatAnchor).where(
                DocumentChatAnchor.thread_id == thread_id,
                DocumentChatAnchor.message_id == human_message_id,
                DocumentChatAnchor.source
                == DocumentChatAnchorSource.submitted_selection,
            )
        )
        assert original_anchor is not None
        original_anchor_id = UUID(str(original_anchor.id))

    rerun = await client.post(
        f"/api/v1/chat/threads/{thread_id}/messages/{messages[-1]['id']}/rerun/stream",
        json={},
    )

    assert rerun.status_code == 200
    messages = (await client.get(f"/api/v1/chat/threads/{thread_id}/messages")).json()
    assert messages[0]["metadata_json"] == {"selection": selection}
    async with session_factory() as session:
        submitted_anchors = list(
            (
                await session.scalars(
                    select(DocumentChatAnchor).where(
                        DocumentChatAnchor.thread_id == thread_id,
                        DocumentChatAnchor.message_id == human_message_id,
                        DocumentChatAnchor.source
                        == DocumentChatAnchorSource.submitted_selection,
                    )
                )
            ).all()
        )
    assert [UUID(str(anchor.id)) for anchor in submitted_anchors] == [
        original_anchor_id
    ]


async def test_edit_persistence_failure_rolls_back_replacement_and_assistant(
    client,
    app,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _CountingStreamingChatModel()
    _install_test_pdf_chat_agent(app, model=model)
    project = (
        await client.post("/api/v1/projects", json={"name": "Edit rollback"})
    ).json()
    thread = await _create_chat_thread(client, project["id"])
    await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs/stream",
        json={"message": "Original rollback text"},
    )
    original_messages = (
        await client.get(f"/api/v1/chat/threads/{thread['id']}/messages")
    ).json()
    original_create_message = ChatRepository.create_message

    async def fail_assistant_creation(
        self: ChatRepository,
        **kwargs: object,
    ) -> ChatMessage:
        if kwargs.get("role") == ChatMessageRole.ai:
            raise RuntimeError("assistant persistence failed")
        return await original_create_message(self, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(ChatRepository, "create_message", fail_assistant_creation)

    with pytest.raises(RuntimeError, match="assistant persistence failed"):
        await client.post(
            f"/api/v1/chat/threads/{thread['id']}/messages/{original_messages[0]['id']}/edit/stream",
            json={"message": "Edited rollback text"},
        )

    messages = (
        await client.get(f"/api/v1/chat/threads/{thread['id']}/messages")
    ).json()
    assert messages == original_messages


async def test_linked_legacy_empty_rect_selection_completes_edit_and_keeps_anchor(
    client,
    app,
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    model = _CountingStreamingChatModel()
    _install_test_pdf_chat_agent(app, model=model)
    project_id, document_id = await app_factory.create_project_with_document()
    _, thread_id = await app_factory.create_thread(project_id=project_id)
    selection = {
        "document_id": str(document_id),
        "text": "selected lemma",
        "pages": [
            {
                "page_index": 0,
                "rects": [{"x0": 1, "y0": 2, "x1": 3, "y1": 4}],
            }
        ],
    }
    initial = await client.post(
        f"/api/v1/chat/threads/{thread_id}/runs/stream",
        json={"message": "Original edit text", "selection": selection},
    )
    assert initial.status_code == 200
    messages = (await client.get(f"/api/v1/chat/threads/{thread_id}/messages")).json()
    human_message_id = UUID(messages[0]["id"])
    legacy_selection = {
        **selection,
        "pages": [{"page_index": 0, "rects": []}],
    }

    async with session_factory() as session:
        human_message = await session.get(ChatMessage, human_message_id)
        assert human_message is not None
        human_message.metadata_json = {"selection": legacy_selection}
        anchor = await session.scalar(
            select(DocumentChatAnchor).where(
                DocumentChatAnchor.thread_id == thread_id,
                DocumentChatAnchor.message_id == human_message_id,
                DocumentChatAnchor.source
                == DocumentChatAnchorSource.submitted_selection,
            )
        )
        assert anchor is not None
        original_anchor_id = UUID(str(anchor.id))
        await session.commit()

    edited = await client.post(
        f"/api/v1/chat/threads/{thread_id}/messages/{human_message_id}/edit/stream",
        json={"message": "Edited text"},
    )

    assert edited.status_code == 200
    messages = (await client.get(f"/api/v1/chat/threads/{thread_id}/messages")).json()
    assert [message["content"] for message in messages] == [
        "Edited text",
        "Answer 2: Edited text",
    ]
    assert messages[0]["metadata_json"] == {"selection": legacy_selection}
    async with session_factory() as session:
        anchor = await session.get(DocumentChatAnchor, original_anchor_id)
    assert anchor is not None
    assert anchor.source == DocumentChatAnchorSource.submitted_selection


async def test_rerun_replaces_latest_assistant_response(client, app) -> None:
    model = _CountingStreamingChatModel()
    _install_test_pdf_chat_agent(app, model=model)
    project = (await client.post("/api/v1/projects", json={"name": "Rerun"})).json()
    thread = await _create_chat_thread(client, project["id"])

    await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs/stream",
        json={"message": "Explain reruns"},
    )
    messages = (
        await client.get(f"/api/v1/chat/threads/{thread['id']}/messages")
    ).json()
    assert [message["content"] for message in messages] == [
        "Explain reruns",
        "Answer 1: Explain reruns",
    ]

    response = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/messages/{messages[-1]['id']}/rerun/stream",
        json={},
    )

    assert response.status_code == 200
    assert "Answer 2: Explain reruns" in response.text
    messages = (
        await client.get(f"/api/v1/chat/threads/{thread['id']}/messages")
    ).json()
    assert [message["content"] for message in messages] == [
        "Explain reruns",
        "Answer 2: Explain reruns",
    ]

    state = await app.state.pdf_chat_agent.aget_state(
        pdf_chat_agent_config(thread["id"])
    )
    checkpoint_contents = [
        message.content
        for message in state.values["messages"]
        if getattr(message, "type", None) in {"human", "ai"}
    ]
    assert checkpoint_contents == ["Explain reruns", "Answer 2: Explain reruns"]


async def test_rerun_success_does_not_duplicate_generated_context(
    client,
    app,
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    model = _CountingStreamingChatModel()
    _install_test_pdf_chat_agent(app, model=model)
    project = (
        await client.post("/api/v1/projects", json={"name": "Rerun context"})
    ).json()
    thread = await _create_chat_thread(client, project["id"])
    selection = {
        "document_id": str(uuid4()),
        "text": "selected theorem",
        "pages": [{"page_index": 0, "rects": [{"x0": 1, "y0": 2, "x1": 3, "y1": 4}]}],
    }

    await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs/stream",
        json={"message": "Explain selected text", "selection": selection},
    )
    visible_messages = (
        await client.get(f"/api/v1/chat/threads/{thread['id']}/messages")
    ).json()

    response = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/messages/{visible_messages[-1]['id']}/rerun/stream",
        json={},
    )

    assert response.status_code == 200
    async with session_factory() as session:
        stored_messages = await ChatRepository(session).list_messages(
            UUID(thread["id"])
        )
    context_messages = [
        message
        for message in stored_messages
        if message.role == ChatMessageRole.context
    ]
    assert len(context_messages) == 1
    assert context_messages[0].context_event == "active_selection"
    assert (
        str(context_messages[0].context_human_message_id) == visible_messages[0]["id"]
    )
    assert "selected theorem" in context_messages[0].content


async def test_rerun_empty_success_replaces_latest_assistant_with_marker(
    client, app
) -> None:
    model = _CountingStreamingChatModel()
    _install_test_pdf_chat_agent(app, model=model)
    project = (
        await client.post("/api/v1/projects", json={"name": "Empty rerun"})
    ).json()
    thread = await _create_chat_thread(client, project["id"])

    await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs/stream",
        json={"message": "Explain empty reruns"},
    )
    messages = (
        await client.get(f"/api/v1/chat/threads/{thread['id']}/messages")
    ).json()

    app.state.pdf_chat_agent = _EmptyAgent()
    response = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/messages/{messages[-1]['id']}/rerun/stream",
        json={},
    )

    assert response.status_code == 200
    assert_empty_success_chunks(response.text)
    messages = (
        await client.get(f"/api/v1/chat/threads/{thread['id']}/messages")
    ).json()
    assert [message["content"] for message in messages] == [
        "Explain empty reruns",
        "",
    ]
    assert messages[-1]["metadata_json"] == {"empty_response": True}


async def test_edit_latest_user_message_rewrites_turn(client, app) -> None:
    model = _CountingStreamingChatModel()
    _install_test_pdf_chat_agent(app, model=model)
    project = (await client.post("/api/v1/projects", json={"name": "Edit"})).json()
    thread = await _create_chat_thread(client, project["id"])

    await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs/stream",
        json={"message": "Original text"},
    )
    messages = (
        await client.get(f"/api/v1/chat/threads/{thread['id']}/messages")
    ).json()

    response = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/messages/{messages[0]['id']}/edit/stream",
        json={"message": "Edited text"},
    )

    assert response.status_code == 200
    assert "Answer 2: Edited text" in response.text
    messages = (
        await client.get(f"/api/v1/chat/threads/{thread['id']}/messages")
    ).json()
    assert [message["content"] for message in messages] == [
        "Edited text",
        "Answer 2: Edited text",
    ]

    state = await app.state.pdf_chat_agent.aget_state(
        pdf_chat_agent_config(thread["id"])
    )
    checkpoint_contents = [
        message.content
        for message in state.values["messages"]
        if getattr(message, "type", None) in {"human", "ai"}
    ]
    assert checkpoint_contents == ["Edited text", "Answer 2: Edited text"]


async def test_edit_success_deletes_cleared_generated_context(
    client,
    app,
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    model = _CountingStreamingChatModel()
    _install_test_pdf_chat_agent(app, model=model)
    project = (
        await client.post("/api/v1/projects", json={"name": "Edit context"})
    ).json()
    thread = await _create_chat_thread(client, project["id"])
    selection = {
        "document_id": str(uuid4()),
        "text": "selected lemma",
        "pages": [{"page_index": 0, "rects": [{"x0": 1, "y0": 2, "x1": 3, "y1": 4}]}],
    }

    await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs/stream",
        json={"message": "Original text", "selection": selection},
    )
    visible_messages = (
        await client.get(f"/api/v1/chat/threads/{thread['id']}/messages")
    ).json()

    response = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/messages/{visible_messages[0]['id']}/edit/stream",
        json={"message": "Edited text", "selection": None},
    )

    assert response.status_code == 200
    async with session_factory() as session:
        stored_messages = await ChatRepository(session).list_messages(
            UUID(thread["id"])
        )
    assert [message.role for message in stored_messages] == [
        ChatMessageRole.human,
        ChatMessageRole.ai,
    ]
    assert stored_messages[0].metadata_json is None


async def test_edit_empty_success_rewrites_turn_with_empty_assistant_marker(
    client, app
) -> None:
    model = _CountingStreamingChatModel()
    _install_test_pdf_chat_agent(app, model=model)
    project = (
        await client.post("/api/v1/projects", json={"name": "Empty edit"})
    ).json()
    thread = await _create_chat_thread(client, project["id"])

    await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs/stream",
        json={"message": "Original empty edit"},
    )
    messages = (
        await client.get(f"/api/v1/chat/threads/{thread['id']}/messages")
    ).json()

    app.state.pdf_chat_agent = _EmptyAgent()
    response = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/messages/{messages[0]['id']}/edit/stream",
        json={"message": "Edited empty"},
    )

    assert response.status_code == 200
    assert_empty_success_chunks(response.text)
    messages = (
        await client.get(f"/api/v1/chat/threads/{thread['id']}/messages")
    ).json()
    assert [message["content"] for message in messages] == ["Edited empty", ""]
    assert messages[-1]["metadata_json"] == {"empty_response": True}


async def test_edit_latest_user_message_uses_client_provided_run_message_id(
    client, app
) -> None:
    model = _CountingStreamingChatModel()
    _install_test_pdf_chat_agent(app, model=model)
    project = (await client.post("/api/v1/projects", json={"name": "Client ID"})).json()
    thread = await _create_chat_thread(client, project["id"])
    client_message_id = uuid4()

    await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs/stream",
        json={
            "message": "Original client-id text",
            "message_id": str(client_message_id),
        },
    )
    messages = (
        await client.get(f"/api/v1/chat/threads/{thread['id']}/messages")
    ).json()
    assert messages[0]["id"] == str(client_message_id)

    response = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/messages/{client_message_id}/edit/stream",
        json={"message": "Edited client-id text"},
    )

    assert response.status_code == 200
    assert "Answer 2: Edited client-id text" in response.text
    messages = (
        await client.get(f"/api/v1/chat/threads/{thread['id']}/messages")
    ).json()
    assert [message["content"] for message in messages] == [
        "Edited client-id text",
        "Answer 2: Edited client-id text",
    ]


async def test_rerun_and_edit_reject_non_latest_or_wrong_role(client) -> None:
    project = (await client.post("/api/v1/projects", json={"name": "Conflicts"})).json()
    thread = await _create_chat_thread(client, project["id"])
    await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs/stream",
        json={"message": "First"},
    )
    await client.post(
        f"/api/v1/chat/threads/{thread['id']}/runs/stream",
        json={"message": "Second"},
    )
    messages = (
        await client.get(f"/api/v1/chat/threads/{thread['id']}/messages")
    ).json()

    rerun_response = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/messages/{messages[1]['id']}/rerun/stream",
        json={},
    )
    edit_response = await client.post(
        f"/api/v1/chat/threads/{thread['id']}/messages/{messages[1]['id']}/edit/stream",
        json={"message": "Wrong role"},
    )

    assert rerun_response.status_code == 409
    assert edit_response.status_code == 409
