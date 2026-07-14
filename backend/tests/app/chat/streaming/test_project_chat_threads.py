from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

import pytest
from fastapi import Request
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.chat.enums import ChatMessageRole
from app.chat.models import ChatMessage, ChatThread
from app.chat.repository import ChatRepository
from app.chat.routes import delete_project_chat_thread
from app.chat.runs.regeneration import IneligibleRegeneration
from app.documents.models import DocumentChatAnchor
from tests.app.factories import AppTestFactory

from tests.app.chat_streaming_helpers import (
    _cancel_unsettled_task,
    _create_chat_thread,
    _open_thread_event_stream,
    _read_initial_thread_status,
    _seed_failed_run_with_event_stream,
    _sse_record,
)


class _BlockingAgent:
    def __init__(self) -> None:
        self.started = asyncio.Event()

    async def astream(self, *args, **kwargs) -> AsyncIterator[object]:
        del args, kwargs
        self.started.set()
        await asyncio.Event().wait()
        if False:
            yield None


def _route_request(app) -> Request:
    return Request({"type": "http", "app": app, "headers": []})


async def test_chat_threads_are_listed_by_project(client) -> None:
    project = (await client.post("/api/v1/projects", json={"name": "Threads"})).json()
    thread_id = uuid4()
    created = (
        await client.put(
            f"/api/v1/projects/{project['id']}/chat/threads/{thread_id}",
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


async def test_create_chat_thread_rejects_unknown_fields(client) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": "Strict create"})
    ).json()

    for unexpected_field in ("firstRun", "unknownField"):
        response = await client.put(
            f"/api/v1/projects/{project['id']}/chat/threads/{uuid4()}",
            json={"title": "A thread", unexpected_field: {}},
        )

        assert response.status_code == 422, response.text


async def test_chat_thread_list_offset_skips_newer_threads(
    client,
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    project = (await client.post("/api/v1/projects", json={"name": "Offset"})).json()
    older, middle, newer = await _create_threads_with_updated_at_order(
        client,
        session_factory,
        project["id"],
        ("Older thread", "Middle thread", "Newer thread"),
    )

    threads = (
        await client.get(
            f"/api/v1/projects/{project['id']}/chat/threads",
            params={"offset": 1},
        )
    ).json()

    assert [thread["id"] for thread in threads] == [middle["id"], older["id"]]
    assert newer["id"] not in [thread["id"] for thread in threads]


async def test_chat_thread_list_limit_caps_returned_rows(
    client,
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    project = (await client.post("/api/v1/projects", json={"name": "Limit"})).json()
    _older, middle, newer = await _create_threads_with_updated_at_order(
        client,
        session_factory,
        project["id"],
        ("Older thread", "Middle thread", "Newer thread"),
    )

    threads = (
        await client.get(
            f"/api/v1/projects/{project['id']}/chat/threads",
            params={"limit": 2},
        )
    ).json()

    assert [thread["id"] for thread in threads] == [newer["id"], middle["id"]]


async def test_chat_thread_list_rejects_invalid_pagination_params(client) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": "Validation"})
    ).json()

    for params in (
        {"offset": -1},
        {"limit": 0},
        {"limit": 501},
    ):
        response = await client.get(
            f"/api/v1/projects/{project['id']}/chat/threads",
            params=params,
        )

        assert response.status_code == 422


async def test_chat_thread_workspace_state_persists_and_round_trips(
    client,
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    project_id, first_document_id = await app_factory.create_project_with_document(
        title="A.pdf"
    )
    second_document_id = await app_factory.add_project_document(
        project_id,
        title="B.pdf",
        with_ocr=False,
    )
    _, thread_id = await app_factory.create_thread(
        project_id=project_id,
        title="Workspace",
    )

    response = await client.patch(
        f"/api/v1/chat/threads/{thread_id}/workspace-state",
        json={
            "openDocumentIds": [str(first_document_id), str(second_document_id)],
            "activeDocumentId": str(first_document_id),
            "pageByDocumentId": {
                str(first_document_id): 3,
                str(second_document_id): 10,
            },
        },
    )

    assert response.status_code == 200, response.text
    expected_workspace_state = {
        "schemaVersion": 1,
        "openDocumentIds": [str(first_document_id), str(second_document_id)],
        "activeDocumentId": str(first_document_id),
        "pageByDocumentId": {
            str(first_document_id): 3,
            str(second_document_id): 10,
        },
    }
    assert response.json() == expected_workspace_state

    thread = (await client.get(f"/api/v1/chat/threads/{thread_id}")).json()
    assert thread["workspaceState"] == expected_workspace_state
    assert "workspace_state" not in thread

    threads = (await client.get(f"/api/v1/projects/{project_id}/chat/threads")).json()
    assert threads[0]["workspaceState"] == expected_workspace_state

    async with session_factory() as session:
        persisted = await session.get(ChatThread, thread_id)

    assert persisted is not None
    assert persisted.metadata_json is not None
    assert persisted.metadata_json["thread_workspace_state"] == {
        "schema_version": 1,
        "open_document_ids": [str(first_document_id), str(second_document_id)],
        "active_document_id": str(first_document_id),
        "page_by_document_id": {
            str(first_document_id): 3,
            str(second_document_id): 10,
        },
    }
    assert persisted.metadata_json["current_pdf_state"] == {
        "name": "A.pdf",
        "document_id": str(first_document_id),
        "page": {
            "document_id": str(first_document_id),
            "page_index": 2,
            "page_number": 3,
        },
    }


async def test_chat_thread_workspace_state_rejects_cross_project_documents(
    client,
    app_factory: AppTestFactory,
) -> None:
    project_id = await app_factory.create_project()
    (
        _other_project_id,
        other_document_id,
    ) = await app_factory.create_project_with_document()
    _, thread_id = await app_factory.create_thread(project_id=project_id)

    response = await client.patch(
        f"/api/v1/chat/threads/{thread_id}/workspace-state",
        json={
            "openDocumentIds": [str(other_document_id)],
            "activeDocumentId": str(other_document_id),
            "pageByDocumentId": {},
        },
    )

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "chat_workspace_state_invalid"


async def test_chat_thread_workspace_state_rejects_inconsistent_payloads(
    client,
    app_factory: AppTestFactory,
) -> None:
    project_id, first_document_id = await app_factory.create_project_with_document()
    second_document_id = await app_factory.add_project_document(project_id)
    _, thread_id = await app_factory.create_thread(project_id=project_id)

    invalid_payloads = [
        {
            "openDocumentIds": [str(first_document_id)],
            "activeDocumentId": str(second_document_id),
            "pageByDocumentId": {},
        },
        {
            "openDocumentIds": [str(first_document_id)],
            "activeDocumentId": str(first_document_id),
            "pageByDocumentId": {str(second_document_id): 4},
        },
        {
            "openDocumentIds": [str(first_document_id), str(first_document_id).upper()],
            "activeDocumentId": str(first_document_id),
            "pageByDocumentId": {},
        },
        {
            "openDocumentIds": [str(first_document_id)],
            "activeDocumentId": str(first_document_id),
            "pageByDocumentId": {str(first_document_id): 0},
        },
        {
            "openDocumentIds": [str(first_document_id)],
            "activeDocumentId": str(first_document_id),
            "pageByDocumentId": {},
            "extraField": True,
        },
    ]

    for payload in invalid_payloads:
        response = await client.patch(
            f"/api/v1/chat/threads/{thread_id}/workspace-state",
            json=payload,
        )

        assert response.status_code == 422, payload


async def test_chat_thread_workspace_state_preserves_metadata_and_matching_current_pdf(
    client,
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    project_id, document_id = await app_factory.create_project_with_document()
    _, thread_id = await app_factory.create_thread(project_id=project_id)
    current_pdf_state = {
        "name": "Preserved.pdf",
        "document_id": str(document_id),
        "page": {
            "document_id": str(document_id),
            "page_index": 4,
            "page_number": 5,
            "markdown_start_line": 10,
            "markdown_end_line": 20,
            "mapping_method": "alignment",
            "confidence": "high",
        },
    }
    async with session_factory() as session:
        thread = await session.get(ChatThread, thread_id)
        assert thread is not None
        thread.metadata_json = {
            "context_baseline": {"stable": True},
            "current_pdf_state": current_pdf_state,
            "retained": "metadata",
        }
        await session.commit()

    response = await client.patch(
        f"/api/v1/chat/threads/{thread_id}/workspace-state",
        json={
            "openDocumentIds": [str(document_id)],
            "activeDocumentId": str(document_id),
            "pageByDocumentId": {str(document_id): 5},
        },
    )

    assert response.status_code == 200, response.text
    async with session_factory() as session:
        persisted = await session.get(ChatThread, thread_id)

    assert persisted is not None
    assert persisted.metadata_json is not None
    assert persisted.metadata_json["context_baseline"] == {"stable": True}
    assert persisted.metadata_json["retained"] == "metadata"
    assert persisted.metadata_json["current_pdf_state"] == current_pdf_state


async def test_chat_thread_workspace_state_clears_documents_and_current_pdf(
    client,
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    project_id, document_id = await app_factory.create_project_with_document()
    _, thread_id = await app_factory.create_thread(project_id=project_id)
    async with session_factory() as session:
        thread = await session.get(ChatThread, thread_id)
        assert thread is not None
        thread.metadata_json = {
            "context_baseline": {"stable": True},
            "current_pdf_state": {
                "name": "Old.pdf",
                "document_id": str(document_id),
                "page": None,
            },
        }
        await session.commit()

    response = await client.patch(
        f"/api/v1/chat/threads/{thread_id}/workspace-state",
        json={
            "openDocumentIds": [],
            "activeDocumentId": None,
            "pageByDocumentId": {},
        },
    )

    assert response.status_code == 200, response.text
    assert response.json() == {
        "schemaVersion": 1,
        "openDocumentIds": [],
        "activeDocumentId": None,
        "pageByDocumentId": {},
    }
    async with session_factory() as session:
        persisted = await session.get(ChatThread, thread_id)

    assert persisted is not None
    assert persisted.metadata_json is not None
    assert persisted.metadata_json["context_baseline"] == {"stable": True}
    assert "current_pdf_state" not in persisted.metadata_json
    assert persisted.metadata_json["thread_workspace_state"] == {
        "schema_version": 1,
        "open_document_ids": [],
        "active_document_id": None,
        "page_by_document_id": {},
    }


async def test_chat_thread_list_normalizes_stale_workspace_without_writing_metadata(
    client,
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    project_id, document_id = await app_factory.create_project_with_document()
    _, thread_id = await app_factory.create_thread(project_id=project_id)
    stale_document_id = uuid4()
    async with session_factory() as session:
        thread = await session.get(ChatThread, thread_id)
        assert thread is not None
        original_metadata = {
            "context_baseline": {"stable": True},
            "current_pdf_state": {
                "name": "Stale.pdf",
                "document_id": str(stale_document_id),
                "page": None,
            },
            "thread_workspace_state": {
                "schema_version": 1,
                "open_document_ids": [str(document_id), str(stale_document_id)],
                "active_document_id": str(stale_document_id),
                "page_by_document_id": {
                    str(document_id): 2,
                    str(stale_document_id): 9,
                },
            },
        }
        thread.metadata_json = original_metadata
        await session.commit()

    threads = (await client.get(f"/api/v1/projects/{project_id}/chat/threads")).json()

    assert threads[0]["workspaceState"] == {
        "schemaVersion": 1,
        "openDocumentIds": [str(document_id)],
        "activeDocumentId": None,
        "pageByDocumentId": {str(document_id): 2},
    }
    async with session_factory() as session:
        persisted = await session.get(ChatThread, thread_id)

    assert persisted is not None
    assert persisted.metadata_json is not None
    assert persisted.metadata_json == original_metadata


async def test_get_chat_thread_normalizes_stale_workspace_without_writing_metadata(
    client,
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    project_id, document_id = await app_factory.create_project_with_document()
    _, thread_id = await app_factory.create_thread(project_id=project_id)
    stale_document_id = uuid4()
    async with session_factory() as session:
        thread = await session.get(ChatThread, thread_id)
        assert thread is not None
        original_metadata = {
            "context_baseline": {"stable": True},
            "current_pdf_state": {
                "name": "Stale.pdf",
                "document_id": str(stale_document_id),
                "page": None,
            },
            "thread_workspace_state": {
                "schema_version": 1,
                "open_document_ids": [str(document_id), str(stale_document_id)],
                "active_document_id": str(stale_document_id),
                "page_by_document_id": {
                    str(document_id): 4,
                    str(stale_document_id): 11,
                },
            },
        }
        thread.metadata_json = original_metadata
        await session.commit()

    response = await client.get(f"/api/v1/chat/threads/{thread_id}")

    assert response.status_code == 200, response.text
    assert response.json()["workspaceState"] == {
        "schemaVersion": 1,
        "openDocumentIds": [str(document_id)],
        "activeDocumentId": None,
        "pageByDocumentId": {str(document_id): 4},
    }
    async with session_factory() as session:
        persisted = await session.get(ChatThread, thread_id)

    assert persisted is not None
    assert persisted.metadata_json is not None
    assert persisted.metadata_json == original_metadata


async def test_chat_thread_title_is_required_and_not_blank(client) -> None:
    project = (await client.post("/api/v1/projects", json={"name": "Threads"})).json()

    missing = await client.put(
        f"/api/v1/projects/{project['id']}/chat/threads/{uuid4()}",
        json={},
    )
    blank = await client.put(
        f"/api/v1/projects/{project['id']}/chat/threads/{uuid4()}",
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


async def test_active_thread_delete_preserves_durable_and_runtime_state(
    client,
    app,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": "Active delete"})
    ).json()
    thread = await _create_chat_thread(client, project["id"], title="Stay active")
    thread_id = UUID(thread["id"])
    coordinator = app.state.thread_run_coordinator

    async def ineligible():
        return IneligibleRegeneration()

    subscription = await coordinator.subscribe(thread_id, ineligible)
    events = subscription.events()
    await anext(events)

    blocking = _BlockingAgent()
    app.state.pdf_chat_agent = blocking
    accepted = await client.post(
        f"/api/v1/chat/threads/{thread_id}/runs",
        json={"message": "Remain active", "message_id": str(uuid4())},
    )
    assert accepted.status_code == 202
    await blocking.started.wait()

    cleanup_calls: list[tuple[UUID, ...]] = []
    original_remove_threads_runtime = coordinator.remove_threads_runtime

    async def observed_remove_threads_runtime(thread_ids: tuple[UUID, ...]) -> None:
        cleanup_calls.append(thread_ids)
        await original_remove_threads_runtime(thread_ids)

    monkeypatch.setattr(
        coordinator,
        "remove_threads_runtime",
        observed_remove_threads_runtime,
    )

    rejected = await client.delete(
        f"/api/v1/projects/{project['id']}/chat/threads/{thread_id}"
    )
    assert rejected.status_code == 409
    assert rejected.json()["error"]["code"] == "chat_turn_conflict"
    assert cleanup_calls == []
    assert (await client.get(f"/api/v1/chat/threads/{thread_id}")).status_code == 200

    event_after_rejection = await asyncio.wait_for(anext(events), timeout=1)
    assert event_after_rejection.thread_id == thread_id
    assert (
        await client.delete(f"/api/v1/chat/threads/{thread_id}/runs/current")
    ).status_code == 204
    await events.aclose()


async def test_individual_and_project_delete_share_local_mutation_authority(
    client,
    app,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": "Serialized deletes"})
    ).json()
    thread = await _create_chat_thread(client, project["id"], title="Delete once")
    coordinator = app.state.thread_run_coordinator
    individual_at_delete = asyncio.Event()
    allow_individual_delete = asyncio.Event()
    project_attempted_guard = asyncio.Event()
    original_delete_thread = ChatRepository.delete_thread
    original_local_chat_mutation = coordinator.local_chat_mutation
    mutation_attempts = 0

    async def delayed_delete_thread(self, persisted_thread) -> None:
        individual_at_delete.set()
        await allow_individual_delete.wait()
        await original_delete_thread(self, persisted_thread)

    @asynccontextmanager
    async def observed_local_chat_mutation():
        nonlocal mutation_attempts
        mutation_attempts += 1
        if mutation_attempts == 2:
            project_attempted_guard.set()
        async with original_local_chat_mutation():
            yield

    monkeypatch.setattr(ChatRepository, "delete_thread", delayed_delete_thread)
    monkeypatch.setattr(
        coordinator,
        "local_chat_mutation",
        observed_local_chat_mutation,
    )

    individual = asyncio.create_task(
        client.delete(f"/api/v1/projects/{project['id']}/chat/threads/{thread['id']}")
    )
    await asyncio.wait_for(individual_at_delete.wait(), timeout=2)
    project_delete = asyncio.create_task(
        client.delete(f"/api/v1/projects/{project['id']}")
    )
    await asyncio.wait_for(project_attempted_guard.wait(), timeout=2)
    assert not project_delete.done()

    allow_individual_delete.set()
    individual_response, project_response = await asyncio.gather(
        individual,
        project_delete,
    )
    assert individual_response.status_code == 204
    assert project_response.status_code == 204


async def test_cancelled_short_delete_releases_local_authority_and_rolls_back(
    client,
    app,
    session_factory: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": "Cancel delete"})
    ).json()
    thread = await _create_chat_thread(client, project["id"], title="Remain")
    coordinator = app.state.thread_run_coordinator
    delete_started = asyncio.Event()
    release_delete = asyncio.Event()
    cleanup_calls: list[tuple[UUID, ...]] = []
    original_remove_threads_runtime = coordinator.remove_threads_runtime

    async def blocked_delete(_repository, _thread) -> None:
        delete_started.set()
        await release_delete.wait()

    async def observed_remove_threads_runtime(thread_ids: tuple[UUID, ...]) -> None:
        cleanup_calls.append(thread_ids)
        await original_remove_threads_runtime(thread_ids)

    monkeypatch.setattr(ChatRepository, "delete_thread", blocked_delete)
    monkeypatch.setattr(
        coordinator,
        "remove_threads_runtime",
        observed_remove_threads_runtime,
    )
    deletion: asyncio.Task[None] | None = None
    async with session_factory() as deletion_session:
        try:
            deletion = asyncio.create_task(
                delete_project_chat_thread(
                    project_id=UUID(project["id"]),
                    thread_id=UUID(thread["id"]),
                    request=_route_request(app),
                    session=deletion_session,
                )
            )
            await asyncio.wait_for(delete_started.wait(), timeout=2)
            assert cleanup_calls == []

            route_task = deletion
            route_task.cancel()
            release_delete.set()
            try:
                with pytest.raises(asyncio.CancelledError):
                    await route_task
            finally:
                if route_task.done():
                    deletion = None
            assert route_task.cancelled()
        finally:
            release_delete.set()
            await _cancel_unsettled_task(deletion)

    async with asyncio.timeout(1):
        async with coordinator.local_chat_mutation():
            pass
    assert (await client.get(f"/api/v1/chat/threads/{thread['id']}")).status_code == 200
    assert cleanup_calls == []


async def test_delete_cleans_runtime_before_commit_and_rollback_rebuilds_idle(
    client,
    app,
    session_factory: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": "Precommit cleanup"})
    ).json()
    thread = await _create_chat_thread(client, project["id"], title="Survive rollback")
    thread_id = UUID(thread["id"])
    coordinator = app.state.thread_run_coordinator
    _old_response, old_events = await _seed_failed_run_with_event_stream(
        client,
        app,
        thread_id,
    )

    cleanup_calls: list[tuple[UUID, ...]] = []
    original_remove_threads_runtime = coordinator.remove_threads_runtime

    async def observed_remove_threads_runtime(thread_ids: tuple[UUID, ...]) -> None:
        cleanup_calls.append(thread_ids)
        await original_remove_threads_runtime(thread_ids)

    monkeypatch.setattr(
        coordinator,
        "remove_threads_runtime",
        observed_remove_threads_runtime,
    )
    original_commit = AsyncSession.commit
    commit_started = asyncio.Event()
    release_commit = asyncio.Event()
    deletion: asyncio.Task[None] | None = None
    try:
        async with session_factory() as deletion_session:

            async def blocked_commit(session: AsyncSession) -> None:
                if session is not deletion_session:
                    await original_commit(session)
                    return
                assert cleanup_calls == [(thread_id,)]
                commit_started.set()
                await release_commit.wait()

            monkeypatch.setattr(AsyncSession, "commit", blocked_commit)
            try:
                deletion = asyncio.create_task(
                    delete_project_chat_thread(
                        project_id=UUID(project["id"]),
                        thread_id=thread_id,
                        request=_route_request(app),
                        session=deletion_session,
                    )
                )
                await asyncio.wait_for(commit_started.wait(), timeout=2)
                with pytest.raises(StopAsyncIteration):
                    await asyncio.wait_for(anext(old_events), timeout=1)

                route_task = deletion
                route_task.cancel()
                release_commit.set()
                try:
                    with pytest.raises(asyncio.CancelledError):
                        await route_task
                finally:
                    if route_task.done():
                        deletion = None
                assert route_task.cancelled()
            finally:
                release_commit.set()
                await _cancel_unsettled_task(deletion)

        assert (
            await client.get(f"/api/v1/chat/threads/{thread_id}")
        ).status_code == 200
        initial = await _read_initial_thread_status(app, thread_id)
        assert initial["activity"] == "idle"
        assert initial.get("activeRunId") is None
        assert initial.get("error") is None
        assert initial["regeneration"]["availability"] == "eligible"
    finally:
        await old_events.aclose()


async def test_delete_commit_failure_rolls_back_after_runtime_cleanup(
    client,
    app,
    session_factory: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": "Commit failure"})
    ).json()
    thread = await _create_chat_thread(client, project["id"], title="Keep on failure")
    thread_id = UUID(thread["id"])
    coordinator = app.state.thread_run_coordinator
    _old_response, old_events = await _seed_failed_run_with_event_stream(
        client,
        app,
        thread_id,
    )

    cleanup_calls: list[tuple[UUID, ...]] = []
    cleanup_finished = asyncio.Event()
    original_remove_threads_runtime = coordinator.remove_threads_runtime

    async def observed_remove_threads_runtime(thread_ids: tuple[UUID, ...]) -> None:
        cleanup_calls.append(thread_ids)
        await original_remove_threads_runtime(thread_ids)
        cleanup_finished.set()

    monkeypatch.setattr(
        coordinator,
        "remove_threads_runtime",
        observed_remove_threads_runtime,
    )
    original_commit = AsyncSession.commit
    deletion: asyncio.Task[None] | None = None
    try:
        async with session_factory() as deletion_session:

            async def failed_commit(session: AsyncSession) -> None:
                if session is not deletion_session:
                    await original_commit(session)
                    return
                assert cleanup_calls == [(thread_id,)]
                raise RuntimeError("deterministic deletion commit failure")

            monkeypatch.setattr(AsyncSession, "commit", failed_commit)
            try:
                deletion = asyncio.create_task(
                    delete_project_chat_thread(
                        project_id=UUID(project["id"]),
                        thread_id=thread_id,
                        request=_route_request(app),
                        session=deletion_session,
                    )
                )
                await asyncio.wait_for(cleanup_finished.wait(), timeout=2)
                with pytest.raises(StopAsyncIteration):
                    await asyncio.wait_for(anext(old_events), timeout=1)
                with pytest.raises(
                    RuntimeError,
                    match="deterministic deletion commit failure",
                ):
                    await deletion
                deletion = None
            finally:
                await _cancel_unsettled_task(deletion)

        assert (
            await client.get(f"/api/v1/chat/threads/{thread_id}")
        ).status_code == 200
        initial = await _read_initial_thread_status(app, thread_id)
        assert initial["activity"] == "idle"
        assert initial.get("activeRunId") is None
        assert initial.get("error") is None
        assert initial["regeneration"]["availability"] == "eligible"
    finally:
        await old_events.aclose()


async def test_delete_closes_runtime_and_same_caller_id_can_be_recreated(
    client,
    app,
) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": "Recreate thread"})
    ).json()
    thread_id = uuid4()
    created = await client.put(
        f"/api/v1/projects/{project['id']}/chat/threads/{thread_id}",
        json={"title": "First life"},
    )
    assert created.status_code == 200
    _old_response, events = await _seed_failed_run_with_event_stream(
        client,
        app,
        thread_id,
    )
    replacement_events = None
    try:
        deleted = await client.delete(
            f"/api/v1/projects/{project['id']}/chat/threads/{thread_id}"
        )
        assert deleted.status_code == 204
        with pytest.raises(StopAsyncIteration):
            await asyncio.wait_for(anext(events), timeout=1)

        recreated = await client.put(
            f"/api/v1/projects/{project['id']}/chat/threads/{thread_id}",
            json={"title": "Second life"},
        )
        assert recreated.status_code == 200
        assert recreated.json()["id"] == str(thread_id)
        assert recreated.json()["title"] == "Second life"

        _replacement_response, replacement_events = await _open_thread_event_stream(
            app,
            thread_id,
        )
        event_type, initial = _sse_record(await anext(replacement_events))
        assert event_type == "thread.run.status"
        assert initial["activity"] == "idle"
        assert initial.get("activeRunId") is None
        assert initial.get("error") is None
        assert initial["regeneration"]["availability"] == "ineligible"

        accepted = await client.post(
            f"/api/v1/chat/threads/{thread_id}/runs",
            json={
                "message": "Use the recreated thread",
                "message_id": str(uuid4()),
            },
        )
        assert accepted.status_code == 202
        while True:
            event_type, event = _sse_record(
                await asyncio.wait_for(anext(replacement_events), timeout=1)
            )
            if event_type == "thread.run.idle":
                assert event.get("error") is None
                break
    finally:
        await events.aclose()
        if replacement_events is not None:
            await replacement_events.aclose()


async def _create_threads_with_updated_at_order(
    client,
    session_factory: async_sessionmaker[AsyncSession],
    project_id: str,
    titles: tuple[str, ...],
) -> tuple[dict, ...]:
    created: list[dict] = []
    for title in titles:
        created.append(await _create_chat_thread(client, project_id, title=title))
    timestamp = datetime(2026, 1, 1, tzinfo=UTC)
    async with session_factory() as session:
        for index, thread in enumerate(created):
            persisted = await session.get(ChatThread, UUID(thread["id"]))
            assert persisted is not None
            persisted.updated_at = timestamp + timedelta(minutes=index)
        await session.commit()
    return tuple(created)
