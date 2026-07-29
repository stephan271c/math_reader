"""Document chat-anchor HTTP ownership tests."""

from uuid import uuid4

from sqlalchemy import func, select

from app.chat.enums import ChatMessageRole
from app.chat.models import ChatMessage
from app.documents.enums import DocumentStatus
from app.documents.models import DocumentChatAnchor


async def test_document_chat_anchor_create_list_delete_validates_scope(
    client,
    session_factory,
    app_factory,
) -> None:
    first_project_id, document_id = await app_factory.create_project_with_document()
    second_project_id = await app_factory.create_project(name="P2")
    _, thread_id = await app_factory.create_thread(
        project_id=first_project_id,
        title="First project chat",
    )
    _, other_thread_id = await app_factory.create_thread(
        project_id=second_project_id,
        title="Second project chat",
    )
    message_id = uuid4()
    async with session_factory() as session:
        session.add(
            ChatMessage(
                id=message_id,
                thread_id=thread_id,
                role=ChatMessageRole.human,
                content="Explain this",
            )
        )
        await session.commit()

    body = {
        "thread_id": str(thread_id),
        "message_id": str(message_id),
        "selected_text": "selected integral",
        "pages": [
            {
                "page_index": 0,
                "rects": [{"x0": 1, "y0": 2, "x1": 3, "y1": 4}],
            }
        ],
        "source_offsets": {"start": 10, "end": 20},
        "sentence_indices": [0, 2],
    }
    create = await client.post(
        f"/api/v1/documents/{document_id}/chat-anchors",
        json=body,
    )
    assert create.status_code == 201
    anchor = create.json()
    assert "project_id" not in anchor
    assert anchor["document_id"] == str(document_id)
    assert anchor["thread_id"] == str(thread_id)
    assert anchor["message_id"] == str(message_id)
    assert anchor["selection_index"] is None
    assert anchor["selected_text"] == "selected integral"
    assert anchor["pages"] == body["pages"]
    assert anchor["source_offsets"] == {"start": 10, "end": 20}
    assert anchor["sentence_indices"] == [0, 2]

    listed = await client.get(f"/api/v1/documents/{document_id}/chat-anchors")
    assert listed.status_code == 200
    assert [item["id"] for item in listed.json()] == [anchor["id"]]
    assert "project_id" not in listed.json()[0]

    link_response = await client.post(
        f"/api/v1/projects/{second_project_id}/documents/link-existing",
        json={"document_ids": [str(document_id)]},
    )
    assert link_response.status_code == 200

    listed_after_link = await client.get(
        f"/api/v1/documents/{document_id}/chat-anchors"
    )
    assert listed_after_link.status_code == 200
    assert [item["id"] for item in listed_after_link.json()] == [anchor["id"]]

    wrong_thread = await client.post(
        f"/api/v1/documents/{document_id}/chat-anchors",
        json={**body, "thread_id": str(uuid4()), "message_id": None},
    )
    assert wrong_thread.status_code == 422
    assert wrong_thread.json()["error"]["code"] == "chat_thread_not_found_for_anchor"

    wrong_message_thread = await client.post(
        f"/api/v1/documents/{document_id}/chat-anchors",
        json={**body, "thread_id": str(other_thread_id)},
    )
    assert wrong_message_thread.status_code == 422
    assert (
        wrong_message_thread.json()["error"]["code"]
        == "chat_message_thread_mismatch"
    )

    delete = await client.delete(
        f"/api/v1/documents/{document_id}/chat-anchors/{anchor['id']}"
    )
    assert delete.status_code == 204
    listed_after_delete = await client.get(
        f"/api/v1/documents/{document_id}/chat-anchors"
    )
    assert listed_after_delete.json() == []


async def test_document_chat_anchor_create_rejects_malformed_pages_before_persistence(
    client,
    session_factory,
    app_factory,
) -> None:
    project_id, document_id = await app_factory.create_project_with_document()
    _, thread_id = await app_factory.create_thread(project_id=project_id)

    response = await client.post(
        f"/api/v1/documents/{document_id}/chat-anchors",
        json={
            "thread_id": str(thread_id),
            "selected_text": "selected integral",
            "pages": [{"page_index": 0, "rects": []}],
        },
    )

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "request_validation_failed"
    async with session_factory() as session:
        anchor_count = await session.scalar(
            select(func.count())
            .select_from(DocumentChatAnchor)
            .where(DocumentChatAnchor.document_id == document_id)
        )
    assert anchor_count == 0


async def test_document_chat_anchor_create_accepts_null_sentence_indices(
    client,
    app_factory,
) -> None:
    project_id, document_id = await app_factory.create_project_with_document()
    _, thread_id = await app_factory.create_thread(project_id=project_id)

    response = await client.post(
        f"/api/v1/documents/{document_id}/chat-anchors",
        json={
            "thread_id": str(thread_id),
            "selected_text": "selected integral",
            "pages": [
                {
                    "page_index": 0,
                    "rects": [{"x0": 0, "y0": 0, "x1": 10, "y1": 5}],
                }
            ],
            "sentence_indices": None,
        },
    )

    assert response.status_code == 201
    assert response.json()["sentence_indices"] is None


async def test_document_chat_anchor_list_serializes_legacy_empty_pages_and_rects(
    client,
    session_factory,
    app_factory,
) -> None:
    project_id, document_id = await app_factory.create_project_with_document()
    _, thread_id = await app_factory.create_thread(project_id=project_id)

    async with session_factory() as session:
        session.add_all(
            [
                DocumentChatAnchor(
                    document_id=document_id,
                    thread_id=thread_id,
                    selected_text="legacy empty pages",
                    pages_json=[],
                ),
                DocumentChatAnchor(
                    document_id=document_id,
                    thread_id=thread_id,
                    selected_text="legacy empty rects",
                    pages_json=[{"page_index": 0, "rects": []}],
                ),
            ]
        )
        await session.commit()

    listed = await client.get(f"/api/v1/documents/{document_id}/chat-anchors")

    assert listed.status_code == 200
    anchors = {anchor["selected_text"]: anchor for anchor in listed.json()}
    assert anchors["legacy empty pages"]["pages"] == []
    assert anchors["legacy empty rects"]["pages"] == [
        {"page_index": 0, "rects": []}
    ]


async def test_document_chat_anchor_delete_requires_matching_document(
    client,
    app_factory,
) -> None:
    project_id, first_document_id = await app_factory.create_project_with_document()
    second_document_id = await app_factory.add_project_document(
        project_id,
        title="paper-b.pdf",
        status=DocumentStatus.uploaded,
        with_ocr=False,
    )
    _, thread_id = await app_factory.create_thread(project_id=project_id)

    body = {
        "thread_id": str(thread_id),
        "message_id": None,
        "selected_text": "selected text",
        "pages": [
            {
                "page_index": 0,
                "rects": [{"x0": 1, "y0": 2, "x1": 3, "y1": 4}],
            }
        ],
        "source_offsets": None,
        "sentence_indices": None,
    }
    create = await client.post(
        f"/api/v1/documents/{first_document_id}/chat-anchors",
        json=body,
    )
    assert create.status_code == 201
    anchor = create.json()

    wrong_document_delete = await client.delete(
        f"/api/v1/documents/{second_document_id}/chat-anchors/{anchor['id']}"
    )
    assert wrong_document_delete.status_code == 404

    listed_after_failed_delete = await client.get(
        f"/api/v1/documents/{first_document_id}/chat-anchors"
    )
    assert listed_after_failed_delete.status_code == 200
    assert [item["id"] for item in listed_after_failed_delete.json()] == [anchor["id"]]
