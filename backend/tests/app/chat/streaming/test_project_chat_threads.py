from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from copy import deepcopy
from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

import pytest
from fastapi import Request
from langgraph.checkpoint.base import empty_checkpoint
from sqlalchemy import event
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

import app.chat.routes as chat_routes
import app.chat.repository as chat_repository_module
from app.chat.agent.runtime_config import pdf_chat_agent_config
from app.chat.context.generated_records import GeneratedContextRecord
from app.chat.enums import ChatMessageRole
from app.chat.exceptions import ChatRunQuiescenceError
from app.chat.models import ChatMessage, ChatThread
from app.chat.repository import ChatRepository
from app.chat.runs.service import PreparedChatRun
from app.chat.routes import delete_project_chat_thread
from app.chat.streaming.protocol import StartChunk
from app.documents.models import DocumentChatAnchor
from app.projects.models import Project
from app.projects.repository import ProjectsRepository
from tests.app.factories import AppTestFactory

from tests.app.chat_streaming_helpers import (
    _cancel_unsettled_task,
    _create_chat_thread,
    _start_test_retained_run,
)


def _route_request(app) -> Request:
    return Request({"type": "http", "app": app, "headers": []})


async def test_chat_threads_are_listed_by_project(client) -> None:
    project = (await client.post("/api/v1/projects", json={"name": "Threads"})).json()
    created = (
        await client.post(
            f"/api/v1/projects/{project['id']}/chat/threads",
            headers={"Idempotency-Key": f"list-create-{uuid4()}"},
            json={"title": "  A   thread  "},
        )
    ).json()

    threads = (
        await client.get(f"/api/v1/projects/{project['id']}/chat/threads")
    ).json()

    assert len(threads) == 1
    assert set(threads[0]) == {
        "id",
        "project_id",
        "title",
        "created_at",
        "updated_at",
    }
    assert threads[0]["id"] == created["id"]
    assert threads[0]["title"] == "A thread"
    assert "workspaceState" not in threads[0]


async def test_chat_thread_list_does_not_load_workspace_state(
    client,
    app_factory: AppTestFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project_id, _document_id = await app_factory.create_project_with_document()
    await app_factory.create_thread(project_id=project_id)

    async def fail_workspace_loading(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("thread list must not load workspace state")

    monkeypatch.setattr(
        ChatRepository,
        "thread_workspace_read",
        fail_workspace_loading,
    )
    monkeypatch.setattr(
        ProjectsRepository,
        "list_project_document_ids",
        fail_workspace_loading,
    )

    response = await client.get(f"/api/v1/projects/{project_id}/chat/threads")

    assert response.status_code == 200, response.text
    assert len(response.json()) == 1
    assert "workspaceState" not in response.json()[0]


async def test_chat_thread_list_sql_selects_only_summary_columns(
    client,
    app_factory: AppTestFactory,
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    project_id, _document_id = await app_factory.create_project_with_document()
    await app_factory.create_thread(project_id=project_id)
    statements: list[str] = []
    engine = session_factory.kw["bind"]

    def capture_sql(
        _connection: object,
        _cursor: object,
        statement: str,
        _parameters: object,
        _context: object,
        _executemany: object,
    ) -> None:
        if "FROM chat_threads" in statement:
            statements.append(" ".join(statement.split()))

    event.listen(engine.sync_engine, "before_cursor_execute", capture_sql)
    try:
        response = await client.get(f"/api/v1/projects/{project_id}/chat/threads")
    finally:
        event.remove(engine.sync_engine, "before_cursor_execute", capture_sql)

    assert response.status_code == 200, response.text
    assert len(statements) == 1
    selected_columns = statements[0].partition(" FROM chat_threads")[0]
    assert selected_columns == (
        "SELECT chat_threads.id, chat_threads.project_id, chat_threads.title, "
        "chat_threads.created_at, chat_threads.updated_at"
    )
    assert "metadata_json" not in statements[0]


async def test_public_history_queries_only_visible_rows_and_supports_a_tail(
    client,
    session_factory: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": "Visible history"})
    ).json()
    thread = await _create_chat_thread(
        client,
        project["id"],
        title="Visible history",
    )
    thread_id = UUID(thread["id"])
    base_time = datetime(2026, 1, 1, tzinfo=UTC)
    human_id = uuid4()
    assistant_id = uuid4()
    later_human_id = uuid4()
    async with session_factory() as session:
        session.add_all(
            [
                ChatMessage(
                    id=human_id,
                    thread_id=thread_id,
                    role=ChatMessageRole.human,
                    content="first human",
                    created_at=base_time,
                    updated_at=base_time,
                ),
                ChatMessage(
                    thread_id=thread_id,
                    role=ChatMessageRole.context,
                    content="hidden one",
                    created_at=base_time + timedelta(milliseconds=100),
                    updated_at=base_time + timedelta(milliseconds=100),
                ),
                ChatMessage(
                    thread_id=thread_id,
                    role=ChatMessageRole.context,
                    content="hidden two",
                    created_at=base_time + timedelta(milliseconds=200),
                    updated_at=base_time + timedelta(milliseconds=200),
                ),
                ChatMessage(
                    id=assistant_id,
                    thread_id=thread_id,
                    role=ChatMessageRole.ai,
                    content="assistant",
                    created_at=base_time + timedelta(seconds=1),
                    updated_at=base_time + timedelta(seconds=1),
                ),
                ChatMessage(
                    id=later_human_id,
                    thread_id=thread_id,
                    role=ChatMessageRole.human,
                    content="second human",
                    created_at=base_time + timedelta(seconds=2),
                    updated_at=base_time + timedelta(seconds=2),
                ),
            ]
        )
        await session.commit()

    def fail_context_hydration(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("public history must not hydrate generated context")

    monkeypatch.setattr(
        GeneratedContextRecord,
        "from_message",
        fail_context_hydration,
    )
    monkeypatch.setattr(
        chat_repository_module,
        "sort_persisted_chat_messages_with_generated_context",
        fail_context_hydration,
    )

    statements: list[str] = []
    engine = session_factory.kw["bind"]

    def capture_sql(
        _connection: object,
        _cursor: object,
        statement: str,
        _parameters: object,
        _context: object,
        _executemany: object,
    ) -> None:
        if "chat_messages" in statement or "chat_threads" in statement:
            statements.append(" ".join(statement.split()))

    event.listen(engine.sync_engine, "before_cursor_execute", capture_sql)
    try:
        history_response = await client.get(
            f"/api/v1/chat/threads/{thread_id}/messages"
        )
        tail_response = await client.get(
            f"/api/v1/chat/threads/{thread_id}/messages",
            params={"from_message_id": str(assistant_id)},
        )
    finally:
        event.remove(engine.sync_engine, "before_cursor_execute", capture_sql)

    assert history_response.status_code == 200
    assert [message["id"] for message in history_response.json()] == [
        str(human_id),
        str(assistant_id),
        str(later_human_id),
    ]
    assert tail_response.status_code == 200
    assert [message["id"] for message in tail_response.json()] == [
        str(assistant_id),
        str(later_human_id),
    ]
    assert len(statements) == 2
    assert all("chat_threads" not in statement for statement in statements)


async def test_create_chat_thread_rejects_unknown_fields(client) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": "Strict create"})
    ).json()

    for unexpected_field in ("firstRun", "unknownField"):
        response = await client.post(
            f"/api/v1/projects/{project['id']}/chat/threads",
            headers={"Idempotency-Key": f"strict-create-{uuid4()}"},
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


async def test_created_chat_thread_workspace_state_persists_and_round_trips(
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
    workspace_state = {
        "openDocumentIds": [str(first_document_id), str(second_document_id)],
        "activeDocumentId": str(first_document_id),
        "pageByDocumentId": {
            str(first_document_id): 3,
            str(second_document_id): 10,
        },
    }

    response = await client.post(
        f"/api/v1/projects/{project_id}/chat/threads",
        headers={"Idempotency-Key": f"workspace-create-{uuid4()}"},
        json={
            "title": "Workspace",
            "workspaceState": workspace_state,
        },
    )

    assert response.status_code == 200, response.text
    thread_id = UUID(response.json()["id"])
    expected_workspace_state = {
        "schemaVersion": 1,
        "openDocumentIds": [str(first_document_id), str(second_document_id)],
        "activeDocumentId": str(first_document_id),
        "pageByDocumentId": {
            str(first_document_id): 3,
            str(second_document_id): 10,
        },
    }
    assert response.json()["workspaceState"] == expected_workspace_state

    thread = (await client.get(f"/api/v1/chat/threads/{thread_id}")).json()
    assert thread["workspaceState"] == expected_workspace_state
    assert "workspace_state" not in thread

    threads = (await client.get(f"/api/v1/projects/{project_id}/chat/threads")).json()
    assert "workspaceState" not in threads[0]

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
    assert "current_pdf_state" not in persisted.metadata_json


async def test_chat_thread_creation_rejects_cross_project_workspace_documents(
    client,
    app_factory: AppTestFactory,
) -> None:
    project_id = await app_factory.create_project()
    (
        _other_project_id,
        other_document_id,
    ) = await app_factory.create_project_with_document()
    response = await client.post(
        f"/api/v1/projects/{project_id}/chat/threads",
        headers={"Idempotency-Key": f"invalid-workspace-{uuid4()}"},
        json={
            "title": "Invalid workspace",
            "workspaceState": {
                "openDocumentIds": [str(other_document_id)],
                "activeDocumentId": str(other_document_id),
                "pageByDocumentId": {},
            },
        },
    )

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "chat_workspace_state_invalid"


async def test_chat_thread_creation_rejects_inconsistent_workspace_payloads(
    client,
    app_factory: AppTestFactory,
) -> None:
    project_id, first_document_id = await app_factory.create_project_with_document()
    second_document_id = await app_factory.add_project_document(project_id)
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
        response = await client.post(
            f"/api/v1/projects/{project_id}/chat/threads",
            headers={"Idempotency-Key": f"invalid-workspace-{uuid4()}"},
            json={"title": "Invalid workspace", "workspaceState": payload},
        )

        assert response.status_code == 422, payload


async def test_get_chat_thread_reconciles_unlinked_workspace_without_writing_metadata(
    client,
    session_factory: async_sessionmaker[AsyncSession],
    app_factory: AppTestFactory,
) -> None:
    project_id, document_id = await app_factory.create_project_with_document()
    unlinked_document_id = await app_factory.add_project_document(
        project_id,
        title="Unlinked.pdf",
    )
    _, thread_id = await app_factory.create_thread(project_id=project_id)
    async with session_factory() as session:
        repository = ChatRepository(session)
        await repository.update_thread_workspace_state(
            thread_id,
            open_document_ids=[document_id, unlinked_document_id],
            active_document_id=unlinked_document_id,
            page_by_document_id={document_id: 4, unlinked_document_id: 11},
        )
        await session.commit()
        thread = await session.get(ChatThread, thread_id)
        assert thread is not None
        original_metadata = deepcopy(thread.metadata_json)

    async with session_factory() as session:
        await ProjectsRepository(session).remove_document(
            project_id,
            unlinked_document_id,
        )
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

    missing = await client.post(
        f"/api/v1/projects/{project['id']}/chat/threads",
        headers={"Idempotency-Key": f"missing-title-{uuid4()}"},
        json={},
    )
    blank = await client.post(
        f"/api/v1/projects/{project['id']}/chat/threads",
        headers={"Idempotency-Key": f"blank-title-{uuid4()}"},
        json={"title": "   "},
    )

    assert missing.status_code == 422
    assert blank.status_code == 422


async def test_project_chat_thread_delete_removes_thread_messages_and_anchors(
    client,
    app,
    session_factory: async_sessionmaker[AsyncSession],
    pdf_bytes: bytes,
    monkeypatch: pytest.MonkeyPatch,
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
    thread_id = UUID(thread["id"])
    await _seed_checkpoint(app, thread_id)
    history = app.state.pdf_chat_checkpoint_history
    original_delete_thread = history.delete_thread
    checkpoint_cleanup_calls: list[UUID] = []

    async def delete_checkpoint_after_sql_commit(deleted_thread_id: UUID) -> None:
        async with session_factory() as verification_session:
            assert await verification_session.get(ChatThread, deleted_thread_id) is None
        checkpoint_cleanup_calls.append(deleted_thread_id)
        await original_delete_thread(deleted_thread_id)

    monkeypatch.setattr(history, "delete_thread", delete_checkpoint_after_sql_commit)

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
    assert checkpoint_cleanup_calls == [thread_id]
    assert not await _checkpoint_exists(app, thread_id)


async def test_thread_delete_settles_retained_producer_before_sql_mutation(
    client,
    app,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": "Fenced thread"})
    ).json()
    thread = await _create_chat_thread(client, project["id"], title="Active")
    cancellation_seen = asyncio.Event()
    allow_settlement = asyncio.Event()
    producer_settled = asyncio.Event()

    async def blocked(_prepared: PreparedChatRun):
        yield StartChunk(messageId=str(uuid4()))
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            task = asyncio.current_task()
            assert task is not None
            task.uncancel()
            cancellation_seen.set()
            await allow_settlement.wait()
            producer_settled.set()
            raise

    admission = await _start_test_retained_run(
        app,
        project_id=UUID(project["id"]),
        thread_id=UUID(thread["id"]),
        stream_factory=blocked,
    )
    assert await anext(admission.reader)
    original_delete_thread = ChatRepository.delete_thread

    async def assert_settled_before_delete(self, persisted_thread) -> None:
        assert producer_settled.is_set()
        assert not await app.state.retained_chat_run_manager.is_thread_active(
            persisted_thread.id
        )
        await original_delete_thread(self, persisted_thread)

    monkeypatch.setattr(ChatRepository, "delete_thread", assert_settled_before_delete)
    deletion = asyncio.create_task(
        client.delete(f"/api/v1/projects/{project['id']}/chat/threads/{thread['id']}")
    )
    await asyncio.wait_for(cancellation_seen.wait(), timeout=2)
    assert not deletion.done()
    assert (await client.get(f"/api/v1/chat/threads/{thread['id']}")).status_code == 200

    allow_settlement.set()
    response = await deletion
    assert response.status_code == 204, response.text
    assert (await client.get(f"/api/v1/chat/threads/{thread['id']}")).status_code == 404
    await admission.reader.aclose()


async def test_thread_delete_quiescence_failure_preserves_sql_and_is_sanitized(
    client,
    app,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": "Unsafe stop"})
    ).json()
    thread = await _create_chat_thread(client, project["id"], title="Remain")

    async def reject_quiescence(_runs, **_scope) -> None:
        raise ChatRunQuiescenceError()

    monkeypatch.setattr(
        app.state.retained_chat_run_manager,
        "_await_quiescence",
        reject_quiescence,
    )
    response = await client.delete(
        f"/api/v1/projects/{project['id']}/chat/threads/{thread['id']}"
    )

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "chat_run_quiescence_unavailable"
    assert response.json()["error"]["message"] == (
        "Chat execution could not be stopped safely. Please try again."
    )
    assert (await client.get(f"/api/v1/chat/threads/{thread['id']}")).status_code == 200


async def test_project_chat_thread_delete_scope_failures_preserve_checkpoints(
    client,
    app,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first_project = (
        await client.post("/api/v1/projects", json={"name": "Delete P1"})
    ).json()
    second_project = (
        await client.post("/api/v1/projects", json={"name": "Delete P2"})
    ).json()
    thread = await _create_chat_thread(client, first_project["id"], title="Keep me")
    thread_id = UUID(thread["id"])
    missing_thread_id = uuid4()
    await _seed_checkpoint(app, thread_id)
    await _seed_checkpoint(app, missing_thread_id)
    cleanup_calls: list[UUID] = []

    async def record_checkpoint_cleanup(deleted_thread_id: UUID) -> None:
        cleanup_calls.append(deleted_thread_id)

    monkeypatch.setattr(
        app.state.pdf_chat_checkpoint_history,
        "delete_thread",
        record_checkpoint_cleanup,
    )

    wrong_project_response = await client.delete(
        f"/api/v1/projects/{second_project['id']}/chat/threads/{thread['id']}"
    )
    assert wrong_project_response.status_code == 404
    missing_thread_response = await client.delete(
        f"/api/v1/projects/{first_project['id']}/chat/threads/{missing_thread_id}"
    )
    assert missing_thread_response.status_code == 404
    missing_project_response = await client.delete(
        f"/api/v1/projects/{uuid4()}/chat/threads/{thread['id']}"
    )
    assert missing_project_response.status_code == 404

    threads = (
        await client.get(f"/api/v1/projects/{first_project['id']}/chat/threads")
    ).json()
    assert [item["id"] for item in threads] == [thread["id"]]
    assert cleanup_calls == []
    assert await _checkpoint_exists(app, thread_id)
    assert await _checkpoint_exists(app, missing_thread_id)


async def test_individual_thread_fence_settles_before_project_mutation_authority(
    client,
    app,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": "Serialized deletes"})
    ).json()
    thread = await _create_chat_thread(client, project["id"], title="Delete once")
    authority = app.state.chat_mutation_authority
    retained_manager = app.state.retained_chat_run_manager
    individual_at_delete = asyncio.Event()
    allow_individual_delete = asyncio.Event()
    project_attempted_fence = asyncio.Event()
    original_delete_thread = ChatRepository.delete_thread
    original_local_chat_mutation = authority.local_chat_mutation
    original_quiesce_project = retained_manager.quiesce_project
    mutation_attempts = 0

    async def delayed_delete_thread(self, persisted_thread) -> None:
        individual_at_delete.set()
        await allow_individual_delete.wait()
        await original_delete_thread(self, persisted_thread)

    @asynccontextmanager
    async def observed_local_chat_mutation():
        nonlocal mutation_attempts
        mutation_attempts += 1
        async with original_local_chat_mutation():
            yield

    @asynccontextmanager
    async def observed_quiesce_project(project_id):
        project_attempted_fence.set()
        async with original_quiesce_project(project_id):
            yield

    monkeypatch.setattr(ChatRepository, "delete_thread", delayed_delete_thread)
    monkeypatch.setattr(
        authority,
        "local_chat_mutation",
        observed_local_chat_mutation,
    )
    monkeypatch.setattr(
        retained_manager,
        "quiesce_project",
        observed_quiesce_project,
    )

    individual = asyncio.create_task(
        client.delete(f"/api/v1/projects/{project['id']}/chat/threads/{thread['id']}")
    )
    await asyncio.wait_for(individual_at_delete.wait(), timeout=2)
    project_delete = asyncio.create_task(
        client.delete(f"/api/v1/projects/{project['id']}")
    )
    await asyncio.wait_for(project_attempted_fence.wait(), timeout=2)
    assert not project_delete.done()
    assert mutation_attempts == 1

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
    authority = app.state.chat_mutation_authority
    delete_started = asyncio.Event()
    release_delete = asyncio.Event()

    async def blocked_delete(_repository, _thread) -> None:
        delete_started.set()
        await release_delete.wait()

    monkeypatch.setattr(ChatRepository, "delete_thread", blocked_delete)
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
        async with authority.local_chat_mutation():
            pass
    assert (await client.get(f"/api/v1/chat/threads/{thread['id']}")).status_code == 200

    async def followup_stream(_prepared: PreparedChatRun):
        yield StartChunk(messageId=str(uuid4()))

    followup = await _start_test_retained_run(
        app,
        project_id=UUID(project["id"]),
        thread_id=UUID(thread["id"]),
        stream_factory=followup_stream,
    )
    assert await anext(followup.reader)
    assert await anext(followup.reader)
    with pytest.raises(StopAsyncIteration):
        await anext(followup.reader)


async def test_delete_commit_failure_rolls_back_durable_state(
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
    await _seed_checkpoint(app, thread_id)
    checkpoint_cleanup_calls: list[UUID] = []

    async def record_checkpoint_cleanup(deleted_thread_id: UUID) -> None:
        checkpoint_cleanup_calls.append(deleted_thread_id)

    monkeypatch.setattr(
        app.state.pdf_chat_checkpoint_history,
        "delete_thread",
        record_checkpoint_cleanup,
    )
    original_delete_thread = ChatRepository.delete_thread
    async with session_factory() as deletion_session:

        async def introduce_commit_conflict(
            repository: ChatRepository,
            persisted_thread: ChatThread,
        ) -> None:
            await original_delete_thread(repository, persisted_thread)
            deletion_session.add(Project(name=project["name"]))

        monkeypatch.setattr(
            ChatRepository,
            "delete_thread",
            introduce_commit_conflict,
        )
        with pytest.raises(IntegrityError):
            await delete_project_chat_thread(
                project_id=UUID(project["id"]),
                thread_id=thread_id,
                request=_route_request(app),
                session=deletion_session,
            )
    assert (await client.get(f"/api/v1/chat/threads/{thread_id}")).status_code == 200
    assert checkpoint_cleanup_calls == []
    assert await _checkpoint_exists(app, thread_id)


async def test_thread_checkpoint_cleanup_failure_keeps_committed_sql_deletion(
    client,
    app,
    session_factory: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": "Cleanup failure"})
    ).json()
    thread = await _create_chat_thread(client, project["id"], title="Delete SQL")
    thread_id = UUID(thread["id"])
    await _seed_checkpoint(app, thread_id)
    cleanup_calls: list[UUID] = []
    warning_calls: list[tuple[str, tuple[object, ...], dict[str, object]]] = []

    async def fail_checkpoint_cleanup(deleted_thread_id: UUID) -> None:
        cleanup_calls.append(deleted_thread_id)
        raise RuntimeError("forced checkpoint cleanup failure")

    def record_warning(
        message: str,
        *args: object,
        **kwargs: object,
    ) -> None:
        warning_calls.append((message, args, kwargs))

    monkeypatch.setattr(
        app.state.pdf_chat_checkpoint_history,
        "delete_thread",
        fail_checkpoint_cleanup,
    )
    monkeypatch.setattr(chat_routes.logger, "warning", record_warning)

    response = await client.delete(
        f"/api/v1/projects/{project['id']}/chat/threads/{thread_id}"
    )

    assert response.status_code == 204
    assert cleanup_calls == [thread_id]
    async with session_factory() as session:
        assert await session.get(ChatThread, thread_id) is None
    assert await _checkpoint_exists(app, thread_id)
    assert len(warning_calls) == 1
    message, args, kwargs = warning_calls[0]
    assert "Failed to delete LangGraph checkpoint history" in message
    assert str(thread_id) in message % args
    assert kwargs == {"exc_info": True}


async def test_delete_retains_consumed_creation_key(
    client,
    app,
) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": "Recreate thread"})
    ).json()
    creation_key = "delete-retains-consumed-key"
    created = await client.post(
        f"/api/v1/projects/{project['id']}/chat/threads",
        headers={"Idempotency-Key": creation_key},
        json={"title": "First life"},
    )
    assert created.status_code == 200
    thread_id = UUID(created.json()["id"])
    await _seed_checkpoint(app, thread_id)
    deleted = await client.delete(
        f"/api/v1/projects/{project['id']}/chat/threads/{thread_id}"
    )
    assert deleted.status_code == 204
    assert not await _checkpoint_exists(app, thread_id)

    await app.state.pdf_chat_checkpoint_history.delete_thread(thread_id)
    assert not await _checkpoint_exists(app, thread_id)

    replayed = await client.post(
        f"/api/v1/projects/{project['id']}/chat/threads",
        headers={"Idempotency-Key": creation_key},
        json={"title": "First life"},
    )
    assert replayed.status_code == 409
    assert replayed.json()["error"]["code"] == (
        "chat_thread_creation_replay_unavailable"
    )


async def _seed_checkpoint(app, thread_id: UUID) -> None:
    checkpointer = app.state.pdf_chat_checkpoint_history.checkpointer
    await checkpointer.aput(
        pdf_chat_agent_config(str(thread_id)),
        empty_checkpoint(),
        {},
        {},
    )
    assert await _checkpoint_exists(app, thread_id)


async def _checkpoint_exists(app, thread_id: UUID) -> bool:
    checkpointer = app.state.pdf_chat_checkpoint_history.checkpointer
    checkpoint = await checkpointer.aget_tuple(pdf_chat_agent_config(str(thread_id)))
    return checkpoint is not None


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
