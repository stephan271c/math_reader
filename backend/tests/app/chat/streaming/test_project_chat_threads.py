from __future__ import annotations

from uuid import UUID, uuid4

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.chat.enums import ChatMessageRole
from app.chat.models import ChatMessage
from app.documents.models import DocumentChatAnchor

from tests.app.chat_streaming_helpers import _create_chat_thread


async def test_chat_threads_are_listed_by_project(client) -> None:
    project = (await client.post("/api/v1/projects", json={"name": "Threads"})).json()
    created = (
        await client.post(
            f"/api/v1/projects/{project['id']}/chat/threads",
            json={"title": "  A   thread  "},
        )
    ).json()

    threads = (
        await client.get(f"/api/v1/projects/{project['id']}/chat/threads")
    ).json()

    assert len(threads) == 1
    assert threads[0]["id"] == created["id"]
    assert threads[0]["title"] == "A thread"
    assert threads[0]["preview"] == "A thread"


async def test_chat_thread_title_is_required_and_not_blank(client) -> None:
    project = (await client.post("/api/v1/projects", json={"name": "Threads"})).json()

    missing = await client.post(
        f"/api/v1/projects/{project['id']}/chat/threads",
        json={},
    )
    blank = await client.post(
        f"/api/v1/projects/{project['id']}/chat/threads",
        json={"title": "   "},
    )

    assert missing.status_code == 422
    assert blank.status_code == 422


async def test_project_chat_thread_delete_removes_thread_messages_and_anchors(
    client,
    session_factory: async_sessionmaker[AsyncSession],
    pdf_bytes: bytes,
) -> None:
    project = (await client.post("/api/v1/projects", json={"name": "Delete"})).json()
    upload = await client.post(
        f"/api/v1/projects/{project['id']}/documents/upload",
        files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
        data={"title": "paper.pdf"},
    )
    assert upload.status_code == 201
    document = upload.json()
    thread = await _create_chat_thread(
        client,
        project["id"],
        title="Delete me",
    )
    message_id = uuid4()
    async with session_factory() as session:
        session.add(
            ChatMessage(
                id=message_id,
                thread_id=UUID(thread["id"]),
                role=ChatMessageRole.human,
                content="Explain this selection",
            )
        )
        await session.commit()

    anchor_response = await client.post(
        f"/api/v1/documents/{document['id']}/chat-anchors",
        json={
            "thread_id": thread["id"],
            "message_id": str(message_id),
            "selected_text": "selected text",
            "pages": [
                {
                    "page_index": 0,
                    "rects": [{"x0": 1, "y0": 2, "x1": 3, "y1": 4}],
                }
            ],
            "source_offsets": {"start": 0, "end": 13},
            "sentence_indices": [0],
        },
    )
    assert anchor_response.status_code == 201
    anchor = anchor_response.json()

    delete_response = await client.delete(
        f"/api/v1/projects/{project['id']}/chat/threads/{thread['id']}"
    )
    assert delete_response.status_code == 204

    threads = (
        await client.get(f"/api/v1/projects/{project['id']}/chat/threads")
    ).json()
    assert threads == []
    messages_response = await client.get(
        f"/api/v1/chat/threads/{thread['id']}/messages"
    )
    assert messages_response.status_code == 404
    anchors_response = await client.get(
        f"/api/v1/documents/{document['id']}/chat-anchors"
    )
    assert anchors_response.json() == []
    async with session_factory() as session:
        assert await session.get(ChatMessage, message_id) is None
        assert await session.get(DocumentChatAnchor, UUID(anchor["id"])) is None


async def test_project_chat_thread_delete_requires_matching_project(client) -> None:
    first_project = (
        await client.post("/api/v1/projects", json={"name": "Delete P1"})
    ).json()
    second_project = (
        await client.post("/api/v1/projects", json={"name": "Delete P2"})
    ).json()
    thread = await _create_chat_thread(client, first_project["id"], title="Keep me")

    wrong_project_response = await client.delete(
        f"/api/v1/projects/{second_project['id']}/chat/threads/{thread['id']}"
    )
    assert wrong_project_response.status_code == 404

    threads = (
        await client.get(f"/api/v1/projects/{first_project['id']}/chat/threads")
    ).json()
    assert [item["id"] for item in threads] == [thread["id"]]
