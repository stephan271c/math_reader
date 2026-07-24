from __future__ import annotations

from uuid import UUID, uuid4

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.chat.agent.checkpoint_history import CanonicalCheckpointRef
from app.chat.enums import ChatMessageRole
from app.chat.models import ChatThread
from app.chat.repository import ChatRepository
from app.chat.runs.service import ChatRunService
from app.chat.streaming.persistence import persist_assistant_message
from app.documents.enums import DocumentChatAnchorSource
from app.documents.models import DocumentChatAnchor
from tests.app.chat_streaming_helpers import (
    _CountingStreamingChatModel,
    _install_test_pdf_chat_agent,
)
from tests.app.factories import AppTestFactory
from tests.app.chat_request_helpers import (
    chat_submit_command,
    chat_workspace_input,
    selection_requests,
)


def _selection_payload(document_id: UUID) -> dict[str, object]:
    return {
        "document_id": str(document_id),
        "text": "Selected text",
        "pages": [
            {
                "page_index": 0,
                "rects": [{"x0": 1, "y0": 2, "x1": 3, "y1": 4}],
            }
        ],
        "source_offsets": {"start": 0, "end": 13},
        "sentence_indices": [0],
    }


def _named_selection_payload(
    document_id: UUID,
    *,
    text: str,
    page_index: int,
) -> dict[str, object]:
    return {
        "document_id": str(document_id),
        "text": text,
        "pages": [
            {
                "page_index": page_index,
                "rects": [
                    {
                        "x0": 10 + page_index,
                        "y0": 20 + page_index,
                        "x1": 30 + page_index,
                        "y1": 40 + page_index,
                    }
                ],
            }
        ],
        "source_offsets": {"start": 0, "end": len(text)},
        "sentence_indices": [page_index],
    }


async def test_create_thread_atomically_saves_workspace_without_messages(
    client,
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    project_id, document_id = await app_factory.create_project_with_document()
    thread_id = uuid4()
    response = await client.put(
        f"/api/v1/projects/{project_id}/chat/threads/{thread_id}",
        json={
            "title": "Explain this selection",
            "workspaceState": {
                "openDocumentIds": [str(document_id)],
                "activeDocumentId": str(document_id),
                "pageByDocumentId": {str(document_id): 4},
            },
        },
    )

    assert response.status_code == 200, response.text
    thread = response.json()
    assert thread["id"] == str(thread_id)
    assert thread["workspaceState"] == {
        "schemaVersion": 1,
        "openDocumentIds": [str(document_id)],
        "activeDocumentId": str(document_id),
        "pageByDocumentId": {str(document_id): 4},
    }

    messages_response = await client.get(
        f"/api/v1/chat/threads/{thread['id']}/messages"
    )
    assert messages_response.status_code == 200
    assert messages_response.json() == []


async def test_caller_addressed_thread_create_replays_canonical_mutable_state(
    client,
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    project_id, document_id = await app_factory.create_project_with_document()
    thread_id = uuid4()
    initial_body = {
        "title": "Initial title",
        "workspaceState": {
            "openDocumentIds": [str(document_id)],
            "activeDocumentId": str(document_id),
            "pageByDocumentId": {str(document_id): 3},
        },
    }

    created = await client.put(
        f"/api/v1/projects/{project_id}/chat/threads/{thread_id}",
        json=initial_body,
    )
    assert created.status_code == 200, created.text

    renamed = await client.patch(
        f"/api/v1/chat/threads/{thread_id}",
        json={"title": "Canonical title"},
    )
    assert renamed.status_code == 200, renamed.text
    async with session_factory() as session:
        workspace_state = await ChatRepository(session).update_thread_workspace_state(
            thread_id,
            open_document_ids=[],
            active_document_id=None,
            page_by_document_id={},
        )
        await session.commit()
    assert workspace_state.open_document_ids == ()

    replayed = await client.put(
        f"/api/v1/projects/{project_id}/chat/threads/{thread_id}",
        json=initial_body,
    )

    assert replayed.status_code == 200, replayed.text
    assert replayed.json()["id"] == str(thread_id)
    assert replayed.json()["title"] == "Canonical title"
    assert replayed.json()["workspaceState"] == {
        "schemaVersion": 1,
        "openDocumentIds": [],
        "activeDocumentId": None,
        "pageByDocumentId": {},
    }
    async with session_factory() as session:
        thread_count = await session.scalar(
            select(func.count()).select_from(ChatThread)
        )
    assert thread_count == 1


async def test_caller_thread_id_reuse_in_another_project_is_not_found(
    client,
    app_factory: AppTestFactory,
) -> None:
    first_project_id = await app_factory.create_project(name="First scope")
    second_project_id = await app_factory.create_project(name="Second scope")
    thread_id = uuid4()
    created = await client.put(
        f"/api/v1/projects/{first_project_id}/chat/threads/{thread_id}",
        json={"title": "First canonical thread"},
    )
    assert created.status_code == 200, created.text

    conflict = await client.put(
        f"/api/v1/projects/{second_project_id}/chat/threads/{thread_id}",
        json={"title": "Must not alias"},
    )

    assert conflict.status_code == 404
    assert conflict.json()["error"]["code"] == "chat_thread_not_found"
    canonical = await client.get(f"/api/v1/chat/threads/{thread_id}")
    assert canonical.json()["project_id"] == str(first_project_id)
    assert canonical.json()["title"] == "First canonical thread"


async def test_atomic_thread_create_enforces_255_character_title_limit(
    client,
    app_factory: AppTestFactory,
) -> None:
    project_id = await app_factory.create_project()
    title_at_limit = "T" * 255
    title_over_limit = "T" * 256

    accepted = await client.put(
        f"/api/v1/projects/{project_id}/chat/threads/{uuid4()}",
        json={"title": title_at_limit},
    )
    rejected = await client.put(
        f"/api/v1/projects/{project_id}/chat/threads/{uuid4()}",
        json={"title": title_over_limit},
    )

    assert accepted.status_code == 200, accepted.text
    assert accepted.json()["title"] == title_at_limit
    assert rejected.status_code == 422, rejected.text
    listed = await client.get(f"/api/v1/projects/{project_id}/chat/threads")
    assert listed.status_code == 200, listed.text
    assert [thread["title"] for thread in listed.json()] == [title_at_limit]


async def test_empty_created_thread_uses_ordinary_new_run_for_initial_turn(
    client,
    app,
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    project_id, document_id = await app_factory.create_project_with_document()
    message_id = uuid4()
    requested_thread_id = uuid4()
    create_response = await client.put(
        f"/api/v1/projects/{project_id}/chat/threads/{requested_thread_id}",
        json={
            "title": "First prompt",
            "workspaceState": {
                "openDocumentIds": [str(document_id)],
                "activeDocumentId": str(document_id),
                "pageByDocumentId": {str(document_id): 2},
            },
        },
    )
    assert create_response.status_code == 200, create_response.text
    thread_id = UUID(create_response.json()["id"])
    assert thread_id == requested_thread_id

    async with session_factory() as session:
        prepared = await ChatRunService(
            session,
            app.state.pdf_chat_checkpoint_history,
        ).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=chat_submit_command(
                message="Explain this selection",
                message_id=message_id,
                selections=selection_requests(_selection_payload(document_id)),
                workspace_state=chat_workspace_input(
                    open_document_ids=(document_id,),
                    active_document_id=document_id,
                    page_by_document_id={document_id: 2},
                ),
            ),
        )
        await session.commit()

    assert prepared.canonical_base.kind.value == "empty_thread"
    assert prepared.canonical_base.checkpoint_ref is None
    assert prepared.replacement_plan is None
    assert prepared.agent_input["messages"][-1].content == "Explain this selection"

    assistant_message_id = uuid4()
    await persist_assistant_message(
        thread_id=thread_id,
        assistant_message_id=assistant_message_id,
        turn_id=prepared.turn_id,
        emitted_text="Saved response",
        persisted_ui_parts=[],
        replacement_plan=None,
        canonical_checkpoint=CanonicalCheckpointRef(
            checkpoint_id="test-checkpoint",
            turn_id=prepared.turn_id,
            producer_assistant_run_id=assistant_message_id,
        ),
    )

    messages_response = await client.get(f"/api/v1/chat/threads/{thread_id}/messages")
    assert messages_response.status_code == 200
    assert [
        (message["id"], message["role"], message["content"])
        for message in messages_response.json()
    ] == [
        (str(message_id), "human", "Explain this selection"),
        (str(assistant_message_id), "ai", "Saved response"),
    ]

    async with session_factory() as session:
        thread = await ChatRepository(session).get_thread_basic(thread_id)
        all_messages = await ChatRepository(session).list_messages(thread_id)

    assert thread is not None
    assert thread.metadata_json is not None
    assert thread.metadata_json["context_baseline"]["schemaVersion"] == 3
    assert any(message.context_event == "active_selections" for message in all_messages)
    assert sum(message.role == ChatMessageRole.human for message in all_messages) == 1

    async with session_factory() as session:
        anchor = await session.scalar(
            select(DocumentChatAnchor).where(
                DocumentChatAnchor.message_id == message_id
            )
        )
    assert anchor is not None
    assert anchor.thread_id == thread_id
    assert anchor.document_id == document_id
    assert anchor.source == DocumentChatAnchorSource.submitted_selection


async def test_public_initial_run_persists_ordered_multi_document_selection_context(
    client,
    app,
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    _install_test_pdf_chat_agent(app, model=_CountingStreamingChatModel())
    project_id, document_a_id = await app_factory.create_project_with_document(
        title="Document A"
    )
    document_b_id = await app_factory.add_project_document(
        project_id,
        title="Document B",
    )
    thread_id = uuid4()
    created = await client.put(
        f"/api/v1/projects/{project_id}/chat/threads/{thread_id}",
        json={"title": "Compare selections"},
    )
    assert created.status_code == 200, created.text

    message_id = uuid4()
    selection_a = _named_selection_payload(
        document_a_id,
        text="Alpha document context",
        page_index=0,
    )
    selection_b = _named_selection_payload(
        document_b_id,
        text="Beta document context",
        page_index=1,
    )
    streamed = await client.post(
        f"/api/v1/chat/threads/{thread_id}/stream",
        json={
            "id": str(thread_id),
            "trigger": "submit-message",
            "message": {
                "id": str(message_id),
                "role": "user",
                "parts": [{"type": "text", "text": "Compare these two selections"}],
            },
            "selections": [selection_a, selection_b],
            "workspaceState": {
                "openDocumentIds": [str(document_a_id), str(document_b_id)],
                "activeDocumentId": str(document_b_id),
                "pageByDocumentId": {
                    str(document_a_id): 1,
                    str(document_b_id): 2,
                },
            },
        },
    )

    assert streamed.status_code == 200, streamed.text

    messages_response = await client.get(f"/api/v1/chat/threads/{thread_id}/messages")
    assert messages_response.status_code == 200, messages_response.text
    messages = messages_response.json()
    assert [(message["role"], message["content"]) for message in messages] == [
        ("human", "Compare these two selections"),
        ("ai", "Answer 1: Compare these two selections"),
    ]
    assert messages[0]["metadata_json"] == {
        "selections": [
            {
                "document_id": selection_a["document_id"],
                "document_title": "Document A",
                "pages": selection_a["pages"],
                "text": selection_a["text"],
            },
            {
                "document_id": selection_b["document_id"],
                "document_title": "Document B",
                "pages": selection_b["pages"],
                "text": selection_b["text"],
            },
        ]
    }

    anchors_by_document: list[list[dict[str, object]]] = []
    for document_id in (document_a_id, document_b_id):
        response = await client.get(f"/api/v1/documents/{document_id}/chat-anchors")
        assert response.status_code == 200, response.text
        anchors_by_document.append(response.json())

    assert [len(anchors) for anchors in anchors_by_document] == [1, 1]
    for selection_index, (document_id, selection, anchors) in enumerate(
        zip(
            (document_a_id, document_b_id),
            (selection_a, selection_b),
            anchors_by_document,
            strict=True,
        )
    ):
        assert anchors[0] | {"id": None, "created_at": None, "updated_at": None} == {
            "id": None,
            "document_id": str(document_id),
            "thread_id": str(thread_id),
            "message_id": str(message_id),
            "selection_index": selection_index,
            "selected_text": selection["text"],
            "pages": selection["pages"],
            "source_offsets": selection["source_offsets"],
            "sentence_indices": selection["sentence_indices"],
            "created_at": None,
            "updated_at": None,
        }

    async with session_factory() as session:
        stored_messages = await ChatRepository(session).list_messages(thread_id)

    selection_context = [
        message
        for message in stored_messages
        if message.context_event == "active_selections"
    ]
    assert len(selection_context) == 1
    context_message = selection_context[0]
    assert context_message.context_human_message_id == message_id
    assert context_message.metadata_json is None
    human_message = next(
        message for message in stored_messages if message.role is ChatMessageRole.human
    )
    assert human_message.metadata_json is not None
    stored_selections = human_message.metadata_json["selections"]
    assert [selection["document_id"] for selection in stored_selections] == [
        str(document_a_id),
        str(document_b_id),
    ]
    assert [selection["document_title"] for selection in stored_selections] == [
        "Document A",
        "Document B",
    ]
    assert [selection["text"] for selection in stored_selections] == [
        selection_a["text"],
        selection_b["text"],
    ]
    assert context_message.content.index("Alpha document context") < (
        context_message.content.index("Beta document context")
    )


async def test_public_run_rejects_client_document_title_before_persistence(
    client,
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    project_id, document_id = await app_factory.create_project_with_document(
        title="Backend title"
    )
    thread_id = uuid4()
    created = await client.put(
        f"/api/v1/projects/{project_id}/chat/threads/{thread_id}",
        json={"title": "Reject spoofed selection title"},
    )
    assert created.status_code == 200, created.text

    message_id = uuid4()
    response = await client.post(
        f"/api/v1/chat/threads/{thread_id}/stream",
        json={
            "id": str(thread_id),
            "trigger": "submit-message",
            "message": {
                "id": str(message_id),
                "role": "user",
                "parts": [{"type": "text", "text": "Explain this selection"}],
            },
            "selections": [
                {
                    **_selection_payload(document_id),
                    "document_title": "Spoofed title",
                }
            ],
            "workspaceState": {
                "openDocumentIds": [str(document_id)],
                "activeDocumentId": str(document_id),
                "pageByDocumentId": {},
            },
        },
    )

    assert response.status_code == 422, response.text
    error = response.json()["error"]
    assert error["code"] == "request_validation_failed"
    assert error["details"]["issues"] == [
        {
            "path": ["body", "submit-message", "selections", 0, "document_title"],
            "message": "Extra inputs are not permitted",
            "type": "extra_forbidden",
        }
    ]
    async with session_factory() as session:
        assert await ChatRepository(session).list_messages(thread_id) == []
        anchors = list(
            (
                await session.scalars(
                    select(DocumentChatAnchor).where(
                        DocumentChatAnchor.message_id == message_id
                    )
                )
            ).all()
        )
    assert anchors == []


async def test_invalid_initial_workspace_rolls_back_new_thread_and_message(
    client,
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    project_id = await app_factory.create_project()
    (
        _other_project_id,
        other_document_id,
    ) = await app_factory.create_project_with_document()
    response = await client.put(
        f"/api/v1/projects/{project_id}/chat/threads/{uuid4()}",
        json={
            "title": "Invalid workspace",
            "workspaceState": {
                "openDocumentIds": [str(other_document_id)],
                "activeDocumentId": str(other_document_id),
                "pageByDocumentId": {str(other_document_id): 1},
            },
        },
    )

    assert response.status_code == 422, response.text
    async with session_factory() as session:
        thread = await session.scalar(
            select(ChatThread).where(ChatThread.project_id == project_id)
        )

    assert thread is None
