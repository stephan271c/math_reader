from __future__ import annotations

import asyncio
from uuid import UUID, uuid4

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.chat.checkpoints import CanonicalCheckpointRef
from app.chat.context.assistant_metadata import AssistantTextPart
from app.chat.enums import ChatMessageRole
from app.chat.models import ChatThread, ChatThreadCreationRequest
from app.chat.repository import (
    CHAT_TITLE_SOURCE_FALLBACK,
    CHAT_TITLE_SOURCE_GENERATED,
    CHAT_TITLE_SOURCE_MANUAL,
    CHAT_TITLE_SOURCE_METADATA_KEY,
    ChatRepository,
)
from app.chat.runs.service import ChatRunService
from app.chat.streaming.persistence import persist_assistant_message
from app.documents.enums import DocumentChatAnchorSource
from app.documents.models import DocumentChatAnchor
from tests.app.chat_message_test_support import list_persisted_chat_messages
from tests.app.chat_streaming_helpers import (
    _CountingStreamingChatModel,
    _install_test_pdf_chat_agent,
)
from tests.app.factories import AppTestFactory
from tests.app.chat_request_helpers import (
    chat_run_settings,
    chat_submit_command,
    selection_requests,
    workspace_command_fields,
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
    }


async def _create_thread(
    client,
    project_id: UUID,
    body: dict[str, object],
    *,
    key: str | None = None,
):
    return await client.post(
        f"/api/v1/projects/{project_id}/chat/threads",
        headers={"Idempotency-Key": key or f"test-thread-create-{uuid4()}"},
        json=body,
    )


async def test_create_thread_atomically_saves_workspace_without_messages(
    client,
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    project_id, document_id = await app_factory.create_project_with_document()
    response = await _create_thread(
        client,
        project_id,
        {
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
    UUID(thread["id"])
    assert thread["workspaceState"] == {
        "openDocumentIds": [str(document_id)],
        "activeDocumentId": str(document_id),
        "pageByDocumentId": {str(document_id): 4},
    }

    messages_response = await client.get(
        f"/api/v1/chat/threads/{thread['id']}/messages"
    )
    assert messages_response.status_code == 200
    assert messages_response.json() == {
        "canonical_revision": 0,
        "messages": [],
        "has_more": False,
        "next_cursor": None,
    }
    async with session_factory() as session:
        persisted_thread = await session.get(ChatThread, UUID(thread["id"]))
    assert persisted_thread is not None
    assert persisted_thread.metadata_json is not None
    assert (
        persisted_thread.metadata_json[CHAT_TITLE_SOURCE_METADATA_KEY]
        == CHAT_TITLE_SOURCE_FALLBACK
    )


async def test_generated_title_is_conditional_and_manual_rename_wins(
    client,
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    project_id = await app_factory.create_project()
    created = await _create_thread(
        client,
        project_id,
        {"title": "Provisional title"},
    )
    thread_id = UUID(created.json()["id"])

    async with session_factory() as session:
        repository = ChatRepository(session)
        assert await repository.update_generated_title_if_fallback(
            thread_id,
            title="Generated title",
        )
        await session.commit()
        thread = await session.get(ChatThread, thread_id)
        assert thread is not None
        assert thread.title == "Generated title"
        assert thread.canonical_revision == 0
        assert thread.metadata_json is not None
        assert (
            thread.metadata_json[CHAT_TITLE_SOURCE_METADATA_KEY]
            == CHAT_TITLE_SOURCE_GENERATED
        )

    renamed = await client.patch(
        f"/api/v1/chat/threads/{thread_id}",
        json={"title": "Generated title"},
    )
    assert renamed.status_code == 200
    async with session_factory() as session:
        repository = ChatRepository(session)
        assert not await repository.update_generated_title_if_fallback(
            thread_id,
            title="Late generated title",
        )
        thread = await session.get(ChatThread, thread_id)
        assert thread is not None
        assert thread.title == "Generated title"
        assert thread.metadata_json is not None
        assert (
            thread.metadata_json[CHAT_TITLE_SOURCE_METADATA_KEY]
            == CHAT_TITLE_SOURCE_MANUAL
        )


async def test_idempotent_thread_create_replays_canonical_mutable_state(
    client,
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    project_id, document_id = await app_factory.create_project_with_document()
    key = "route-replay-canonical-state"
    initial_body = {
        "title": "Initial title",
        "workspaceState": {
            "openDocumentIds": [str(document_id)],
            "activeDocumentId": str(document_id),
            "pageByDocumentId": {str(document_id): 3},
        },
    }

    created = await _create_thread(client, project_id, initial_body, key=key)
    assert created.status_code == 200, created.text
    thread_id = UUID(created.json()["id"])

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

    replayed = await _create_thread(client, project_id, initial_body, key=key)

    assert replayed.status_code == 200, replayed.text
    assert replayed.json()["id"] == str(thread_id)
    assert replayed.json()["title"] == "Canonical title"
    assert replayed.json()["workspaceState"] == {
        "openDocumentIds": [],
        "activeDocumentId": None,
        "pageByDocumentId": {},
    }
    async with session_factory() as session:
        thread_count = await session.scalar(
            select(func.count()).select_from(ChatThread)
        )
    assert thread_count == 1


async def test_idempotency_key_is_scoped_to_project(
    client,
    app_factory: AppTestFactory,
) -> None:
    first_project_id = await app_factory.create_project(name="First scope")
    second_project_id = await app_factory.create_project(name="Second scope")
    key = "same-key-distinct-project-scope"
    created = await _create_thread(
        client,
        first_project_id,
        {"title": "First canonical thread"},
        key=key,
    )
    assert created.status_code == 200, created.text

    second = await _create_thread(
        client,
        second_project_id,
        {"title": "Second canonical thread"},
        key=key,
    )

    assert second.status_code == 200, second.text
    assert second.json()["id"] != created.json()["id"]
    assert second.json()["project_id"] == str(second_project_id)


async def test_idempotent_replay_rejects_receipt_thread_project_mismatch(
    client,
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    first_project_id = await app_factory.create_project(name="Receipt owner")
    second_project_id = await app_factory.create_project(name="Mismatched scope")
    key = "route-replay-project-mismatch"
    body = {"title": "Scoped canonical thread"}
    created = await _create_thread(client, first_project_id, body, key=key)
    assert created.status_code == 200, created.text

    async with session_factory() as session:
        request = await session.scalar(select(ChatThreadCreationRequest))
        assert request is not None
        request.project_id = second_project_id
        await session.commit()

    replayed = await _create_thread(client, second_project_id, body, key=key)

    assert replayed.status_code == 404, replayed.text
    assert replayed.json()["error"]["code"] == "chat_thread_not_found"


async def test_idempotent_thread_create_rejects_conflicting_payload(
    client,
    app_factory: AppTestFactory,
) -> None:
    project_id = await app_factory.create_project()
    key = "route-conflicting-payload-key"
    created = await _create_thread(client, project_id, {"title": "Original"}, key=key)
    conflict = await _create_thread(client, project_id, {"title": "Different"}, key=key)

    assert created.status_code == 200, created.text
    assert conflict.status_code == 409, conflict.text
    assert conflict.json()["error"]["code"] == "chat_thread_idempotency_conflict"


async def test_concurrent_http_replay_returns_one_server_generated_uuid(
    client,
    app_factory: AppTestFactory,
) -> None:
    project_id = await app_factory.create_project()
    key = "route-concurrent-replay-key"
    first, second = await asyncio.gather(
        _create_thread(client, project_id, {"title": "Concurrent"}, key=key),
        _create_thread(client, project_id, {"title": "Concurrent"}, key=key),
    )

    assert first.status_code == second.status_code == 200
    assert first.json()["id"] == second.json()["id"]
    UUID(first.json()["id"])


async def test_idempotency_key_validation_is_strictly_bounded(
    client,
    app_factory: AppTestFactory,
) -> None:
    project_id = await app_factory.create_project()
    url = f"/api/v1/projects/{project_id}/chat/threads"
    for key in (None, "short", "x" * 129, "contains space key"):
        headers = {} if key is None else {"Idempotency-Key": key}
        response = await client.post(
            url,
            headers=headers,
            json={"title": "Rejected"},
        )
        assert response.status_code == 422, response.text

    client_supplied_identity = await client.post(
        url,
        headers={"Idempotency-Key": "reject-client-supplied-body-id"},
        json={"id": str(uuid4()), "title": "Rejected"},
    )
    assert client_supplied_identity.status_code == 422, client_supplied_identity.text


async def test_consumed_key_does_not_resurrect_deleted_thread(
    client,
    app_factory: AppTestFactory,
) -> None:
    project_id = await app_factory.create_project()
    key = "route-deleted-thread-replay-key"
    created = await _create_thread(
        client, project_id, {"title": "Delete once"}, key=key
    )
    assert created.status_code == 200, created.text
    thread_id = created.json()["id"]
    deleted = await client.delete(
        f"/api/v1/projects/{project_id}/chat/threads/{thread_id}"
    )
    assert deleted.status_code == 204, deleted.text

    replayed = await _create_thread(
        client, project_id, {"title": "Delete once"}, key=key
    )
    assert replayed.status_code == 409, replayed.text
    assert replayed.json()["error"]["code"] == "chat_thread_creation_replay_unavailable"


async def test_atomic_thread_create_enforces_255_character_title_limit(
    client,
    app_factory: AppTestFactory,
) -> None:
    project_id = await app_factory.create_project()
    title_at_limit = "T" * 255
    title_over_limit = "T" * 256

    accepted = await _create_thread(client, project_id, {"title": title_at_limit})
    rejected = await _create_thread(client, project_id, {"title": title_over_limit})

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
    create_response = await _create_thread(
        client,
        project_id,
        {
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

    async with session_factory() as session:
        prepared = await ChatRunService(
            session,
            app.state.pdf_chat_checkpoint_history,
            settings=chat_run_settings(),
        ).prepare_new_run_for_streaming(
            thread_id=thread_id,
            payload=chat_submit_command(
                message="Explain this selection",
                selections=selection_requests(_selection_payload(document_id)),
                **workspace_command_fields(
                    open_document_ids=(document_id,),
                    active_document_id=document_id,
                    page_by_document_id={document_id: 2},
                ),
            ),
        )
        await session.commit()
    message_id = prepared.human_message_id

    assert prepared.canonical_base.kind.value == "empty_thread"
    assert prepared.canonical_base.checkpoint_ref is None
    assert prepared.replacement_plan is None
    assert prepared.agent_input["messages"][-1].content == "Explain this selection"

    assistant_message_id = uuid4()
    await persist_assistant_message(
        thread_id=thread_id,
        human_message_id=prepared.human_message_id,
        assistant_message_id=assistant_message_id,
        turn_id=prepared.turn_id,
        emitted_text="Saved response",
        persisted_ui_parts=[
            AssistantTextPart(type="text", text="Saved response", state="done")
        ],
        replacement_plan=None,
        canonical_checkpoint=CanonicalCheckpointRef(
            checkpoint_id="test-checkpoint",
            turn_id=prepared.turn_id,
            producer_assistant_run_id=assistant_message_id,
        ),
    )

    messages_response = await client.get(f"/api/v1/chat/threads/{thread_id}/messages")
    assert messages_response.status_code == 200
    assert messages_response.json()["messages"] == [
        {
            "id": str(message_id),
            "role": "human",
            "parts": [
                {
                    "id": f"part-{message_id}-0",
                    "type": "text",
                    "text": "Explain this selection",
                    "state": "done",
                }
            ],
            "selections": [
                {
                    "document_id": str(document_id),
                    "document_title": "Scoped document",
                    "pages": [
                        {
                            "page_index": 0,
                            "rects": [{"x0": 1.0, "y0": 2.0, "x1": 3.0, "y1": 4.0}],
                        }
                    ],
                    "text": "Selected text",
                    "selected_text": "Selected text",
                    "comment": None,
                }
            ],
        },
        {
            "id": str(assistant_message_id),
            "role": "ai",
            "parts": [
                {
                    "id": f"part-{assistant_message_id}-0",
                    "type": "text",
                    "text": "Saved response",
                    "state": "done",
                }
            ],
        },
    ]

    async with session_factory() as session:
        thread = await ChatRepository(session).get_thread_basic(thread_id)
        all_messages = await list_persisted_chat_messages(session, thread_id)

    assert thread is not None
    assert thread.metadata_json is not None
    assert "context_baseline" not in thread.metadata_json
    assert [message.role for message in all_messages] == [
        ChatMessageRole.human,
        ChatMessageRole.ai,
    ]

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
    created = await _create_thread(client, project_id, {"title": "Compare selections"})
    assert created.status_code == 200, created.text
    thread_id = UUID(created.json()["id"])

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
            "command": "submit",
            "text": "Compare these two selections",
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
    messages = messages_response.json()["messages"]
    assert messages[0]["role"] == "human"
    assert messages[0]["parts"] == [
        {
            "id": f"part-{messages[0]['id']}-0",
            "type": "text",
            "text": "Compare these two selections",
            "state": "done",
        }
    ]
    assert (
        "".join(part["text"] for part in messages[1]["parts"] if part["type"] == "text")
        == "Answer 1: Compare these two selections"
    )
    assert messages[0]["selections"] == [
        {
            "document_id": selection_a["document_id"],
            "document_title": "Document A",
            "pages": selection_a["pages"],
            "text": selection_a["text"],
            "selected_text": selection_a["text"],
            "comment": None,
        },
        {
            "document_id": selection_b["document_id"],
            "document_title": "Document B",
            "pages": selection_b["pages"],
            "text": selection_b["text"],
            "selected_text": selection_b["text"],
            "comment": None,
        },
    ]

    anchors_by_document: list[list[dict[str, object]]] = []
    for document_id, selection in zip(
        (document_a_id, document_b_id),
        (selection_a, selection_b),
        strict=True,
    ):
        page_indices = [page["page_index"] for page in selection["pages"]]
        response = await client.get(
            f"/api/v1/documents/{document_id}/chat-anchors",
            params={"page_start": min(page_indices), "page_end": max(page_indices)},
        )
        assert response.status_code == 200, response.text
        anchors_by_document.append(response.json()["items"])

    # The document overlay is the thread's one stable first-selection marker;
    # exact rectangles for every submitted selection use the selected-thread
    # highlight endpoint below.
    assert [len(anchors) for anchors in anchors_by_document] == [1, 0]
    assert anchors_by_document[0][0] | {"id": None} == {
        "id": None,
        "thread_id": str(thread_id),
        "preview": selection_a["text"][:80],
        "pages": [
            {"page_index": page["page_index"], "rect": page["rects"][0]}
            for page in selection_a["pages"]
        ],
    }

    for document_id, selection in zip(
        (document_a_id, document_b_id),
        (selection_a, selection_b),
        strict=True,
    ):
        page_indices = [page["page_index"] for page in selection["pages"]]
        response = await client.get(
            f"/api/v1/documents/{document_id}/chat-threads/{thread_id}/selection-highlights",
            params={"page_start": min(page_indices), "page_end": max(page_indices)},
        )
        assert response.status_code == 200, response.text
        assert response.json() == {
            "items": [
                {"page_index": page["page_index"], "rect": rect}
                for page in selection["pages"]
                for rect in page["rects"]
            ],
            "next_cursor": None,
        }

    async with session_factory() as session:
        stored_messages = await list_persisted_chat_messages(session, thread_id)

    assert [message.role for message in stored_messages] == [
        ChatMessageRole.human,
        ChatMessageRole.ai,
    ]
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
    assert [selection["selected_text"] for selection in stored_selections] == [
        selection_a["text"],
        selection_b["text"],
    ]


async def test_public_run_rejects_client_document_title_before_persistence(
    client,
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    project_id, document_id = await app_factory.create_project_with_document(
        title="Backend title"
    )
    created = await _create_thread(
        client, project_id, {"title": "Reject spoofed selection title"}
    )
    assert created.status_code == 200, created.text
    thread_id = UUID(created.json()["id"])

    response = await client.post(
        f"/api/v1/chat/threads/{thread_id}/stream",
        json={
            "command": "submit",
            "text": "Explain this selection",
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
            "path": ["body", "submit", "selections", 0, "document_title"],
            "message": "Extra inputs are not permitted",
            "type": "extra_forbidden",
        }
    ]
    async with session_factory() as session:
        assert await list_persisted_chat_messages(session, thread_id) == []
        anchors = list(
            (
                await session.scalars(
                    select(DocumentChatAnchor).where(
                        DocumentChatAnchor.thread_id == thread_id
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
    response = await _create_thread(
        client,
        project_id,
        {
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
        receipt = await session.scalar(
            select(ChatThreadCreationRequest).where(
                ChatThreadCreationRequest.project_id == project_id
            )
        )

    assert thread is None
    assert receipt is None
