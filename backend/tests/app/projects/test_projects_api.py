from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

import pytest
from fastapi import Request
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError

from app.chat.enums import ChatMessageRole
from app.chat.models import ChatMessage, ChatThread
from app.chat.runs.regeneration import IneligibleRegeneration
from app.documents.enums import DocumentStatus
from app.documents.models import (
    Document,
    DocumentAlignmentPage,
    DocumentArtifact,
    DocumentChatAnchor,
    DocumentStatementExtractionPart,
)
from app.ingestion.models import ExtractionPipelineConfigRecord
from app.projects.models import Project, ProjectDocument
from app.projects.repository import ProjectsRepository
from app.projects.routes import delete_project
from app.rag.models import DocumentChunk
from app.statement_index.models import DocumentStatement, DocumentStatementLabel
from tests.app.chat_streaming_helpers import (
    _read_initial_thread_status,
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


async def test_create_list_and_update_projects(client) -> None:
    create_response = await client.post(
        "/api/v1/projects",
        json={"name": "Geometry"},
    )
    assert create_response.status_code == 201
    project = create_response.json()
    assert set(project) == {"id", "name"}
    assert project["name"] == "Geometry"

    list_response = await client.get("/api/v1/projects")
    assert list_response.status_code == 200
    assert len(list_response.json()) == 1

    update_response = await client.patch(
        f"/api/v1/projects/{project['id']}",
        json={"name": "Topology"},
    )
    assert update_response.status_code == 200
    assert update_response.json()["name"] == "Topology"


@pytest.mark.parametrize(
    ("method", "payload"),
    [
        ("post", {"name": "Geometry", "description": "Research notes"}),
        ("patch", {"description": "Research notes"}),
    ],
)
async def test_project_description_is_not_accepted(
    client,
    method: str,
    payload: dict[str, str],
) -> None:
    project_id = uuid4()
    response = await getattr(client, method)(
        "/api/v1/projects" if method == "post" else f"/api/v1/projects/{project_id}",
        json=payload,
    )
    assert response.status_code == 422


async def test_create_project_returns_409_for_duplicate_name(client) -> None:
    first_response = await client.post(
        "/api/v1/projects",
        json={"name": "Geometry"},
    )
    assert first_response.status_code == 201

    duplicate_response = await client.post(
        "/api/v1/projects",
        json={"name": "Geometry"},
    )

    assert duplicate_response.status_code == 409
    assert duplicate_response.json()["error"]["code"] == "project_name_conflict"


async def test_upload_project_document_returns_422_for_partial_extraction_config(
    client,
    session_factory,
) -> None:
    create_response = await client.post(
        "/api/v1/projects",
        json={"name": "Upload Validation"},
    )
    assert create_response.status_code == 201
    project_id = create_response.json()["id"]

    response = await client.post(
        f"/api/v1/projects/{project_id}/documents/upload",
        files={"file": ("sample.pdf", b"%PDF-1.4\n", "application/pdf")},
        data={"title": "Sample", "extraction_api_key": "request-key"},
    )

    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == "request_validation_failed"
    assert [issue["path"] for issue in error["details"]["issues"]] == [
        ["body", "extraction_model"],
        ["body", "extraction_base_url"],
    ]
    async with session_factory() as session:
        assert await _count(session, Document) == 0
        assert (
            await _count(
                session,
                ProjectDocument,
                ProjectDocument.project_id == UUID(project_id),
            )
            == 0
        )


async def test_update_project_returns_409_for_duplicate_name(client) -> None:
    first_response = await client.post(
        "/api/v1/projects",
        json={"name": "Geometry"},
    )
    assert first_response.status_code == 201
    second_response = await client.post(
        "/api/v1/projects",
        json={"name": "Topology"},
    )
    assert second_response.status_code == 201

    update_response = await client.patch(
        f"/api/v1/projects/{second_response.json()['id']}",
        json={"name": "Geometry"},
    )

    assert update_response.status_code == 409
    assert update_response.json()["error"]["code"] == "project_name_conflict"


@pytest.mark.parametrize(
    ("method", "json"),
    [
        ("get", None),
        ("patch", {"name": "Missing"}),
        ("delete", None),
    ],
)
async def test_project_routes_return_404_for_missing_project(
    client,
    method: str,
    json: dict[str, str] | None,
) -> None:
    response = await getattr(client, method)(
        f"/api/v1/projects/{uuid4()}",
        **({"json": json} if json is not None else {}),
    )

    assert response.status_code == 404
    assert response.json()["error"]["code"] == "project_not_found"


async def test_delete_project_removes_project_threads_and_orphaned_documents(
    client,
    session_factory,
) -> None:
    target_project_id = uuid4()
    other_project_id = uuid4()
    orphan_document_id = uuid4()
    shared_document_id = uuid4()
    target_thread_id = uuid4()
    other_thread_id = uuid4()

    async with session_factory() as session:
        session.add(Project(id=target_project_id, name="Delete Me"))
        session.add(Project(id=other_project_id, name="Keep Me"))
        await _add_document_with_metadata(session, orphan_document_id, "Orphan")
        await _add_document_with_metadata(session, shared_document_id, "Shared")
        session.add(
            ExtractionPipelineConfigRecord(
                document_id=orphan_document_id,
                source="request",
                api_key="request-key",
                model="request-model",
                provider="openrouter",
                base_url="https://request.test/v1",
                chunk_limit=10000,
                expires_at=datetime.now(UTC) + timedelta(hours=1),
            )
        )
        session.add_all(
            [
                ProjectDocument(
                    project_id=target_project_id,
                    document_id=orphan_document_id,
                ),
                ProjectDocument(
                    project_id=target_project_id,
                    document_id=shared_document_id,
                ),
                ProjectDocument(
                    project_id=other_project_id,
                    document_id=shared_document_id,
                ),
            ]
        )
        target_thread = ChatThread(
            id=target_thread_id,
            project_id=target_project_id,
            title="Target thread",
        )
        other_thread = ChatThread(
            id=other_thread_id,
            project_id=other_project_id,
            title="Other thread",
        )
        session.add_all([target_thread, other_thread])
        await session.flush()
        target_message = ChatMessage(
            thread_id=target_thread_id,
            role=ChatMessageRole.human,
            content="Delete this message",
        )
        session.add(target_message)
        await session.flush()
        session.add_all(
            [
                DocumentChatAnchor(
                    document_id=orphan_document_id,
                    thread_id=target_thread_id,
                    message_id=target_message.id,
                    selected_text="orphan anchor",
                    pages_json=[],
                ),
                DocumentChatAnchor(
                    document_id=shared_document_id,
                    thread_id=target_thread_id,
                    message_id=target_message.id,
                    selected_text="target anchor",
                    pages_json=[],
                ),
                DocumentChatAnchor(
                    document_id=shared_document_id,
                    thread_id=other_thread_id,
                    selected_text="surviving anchor",
                    pages_json=[],
                ),
            ]
        )
        await session.commit()

    response = await client.delete(f"/api/v1/projects/{target_project_id}")

    assert response.status_code == 204
    projects = (await client.get("/api/v1/projects")).json()
    assert [project["id"] for project in projects] == [str(other_project_id)]

    async with session_factory() as session:
        assert await session.get(Project, target_project_id) is None
        assert await session.get(Document, orphan_document_id) is None
        assert await session.get(Document, shared_document_id) is not None

        assert (
            await _count(
                session,
                ProjectDocument,
                ProjectDocument.project_id == target_project_id,
            )
            == 0
        )
        assert (
            await _count(
                session,
                ProjectDocument,
                ProjectDocument.project_id == other_project_id,
                ProjectDocument.document_id == shared_document_id,
            )
            == 1
        )
        assert (
            await _count(
                session,
                ChatThread,
                ChatThread.project_id == target_project_id,
            )
            == 0
        )
        assert (
            await _count(
                session,
                ChatMessage,
                ChatMessage.thread_id == target_thread_id,
            )
            == 0
        )
        assert (
            await _count(
                session,
                DocumentChatAnchor,
                DocumentChatAnchor.thread_id == target_thread_id,
            )
            == 0
        )

        await _assert_document_metadata_count(session, orphan_document_id, 0)
        assert (
            await _count(
                session,
                ExtractionPipelineConfigRecord,
                ExtractionPipelineConfigRecord.document_id == orphan_document_id,
            )
            == 0
        )
        await _assert_document_metadata_count(session, shared_document_id, 1)
        assert (
            await _count(
                session,
                DocumentChatAnchor,
                DocumentChatAnchor.document_id == shared_document_id,
            )
            == 1
        )


async def test_project_delete_rejects_any_active_child_then_stop_allows_retry(
    client,
    app,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = (await client.post("/api/v1/projects", json={"name": "Busy"})).json()
    thread = (
        await client.put(
            f"/api/v1/projects/{project['id']}/chat/threads/{uuid4()}",
            json={"title": "Busy thread"},
        )
    ).json()
    thread_id = UUID(thread["id"])
    coordinator = app.state.thread_run_coordinator

    async def ineligible():
        return IneligibleRegeneration()

    subscription = await coordinator.subscribe(thread_id, ineligible)
    events = subscription.events()
    initial = await anext(events)
    assert initial.activity == "idle"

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

    try:
        blocking = _BlockingAgent()
        app.state.pdf_chat_agent = blocking
        accepted = await client.post(
            f"/api/v1/chat/threads/{thread_id}/runs",
            json={
                "message": "Remain active",
                "message_id": str(uuid4()),
                "selections": [],
                "workspaceState": {
                    "openDocumentIds": [],
                    "activeDocumentId": None,
                    "pageByDocumentId": {},
                },
            },
        )
        assert accepted.status_code == 202
        await blocking.started.wait()

        rejected = await client.delete(f"/api/v1/projects/{project['id']}")
        assert rejected.status_code == 409
        assert rejected.json()["error"]["code"] == "chat_turn_conflict"
        assert cleanup_calls == []
        assert (
            await client.get(f"/api/v1/projects/{project['id']}")
        ).status_code == 200
        assert (
            await client.get(f"/api/v1/chat/threads/{thread_id}")
        ).status_code == 200

        stopped = await client.delete(f"/api/v1/chat/threads/{thread_id}/runs/current")
        assert stopped.status_code == 204
        while True:
            event = await asyncio.wait_for(anext(events), timeout=1)
            if event.type == "thread.run.idle":
                assert event.thread_id == thread_id
                assert event.error is None
                break

        retry = await client.delete(f"/api/v1/projects/{project['id']}")
        assert retry.status_code == 204
        assert cleanup_calls == [(thread_id,)]
        with pytest.raises(StopAsyncIteration):
            await asyncio.wait_for(anext(events), timeout=1)
    finally:
        await events.aclose()


async def test_project_delete_serializes_new_thread_and_fork_once(
    client,
    app,
    session_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = (
        await client.post(
            "/api/v1/projects",
            json={"name": "Membership deletion race"},
        )
    ).json()
    source = (
        await client.put(
            f"/api/v1/projects/{project['id']}/chat/threads/{uuid4()}",
            json={"title": "Source"},
        )
    ).json()
    assistant_message_id = uuid4()
    async with session_factory() as session:
        session.add(
            ChatMessage(
                id=assistant_message_id,
                thread_id=UUID(source["id"]),
                role=ChatMessageRole.ai,
                content="Persisted fork target",
                turn_id=uuid4(),
            )
        )
        await session.commit()

    coordinator = app.state.thread_run_coordinator
    delete_started = asyncio.Event()
    release_delete = asyncio.Event()
    all_mutations_attempted = asyncio.Event()
    mutation_attempts = 0
    original_delete = ProjectsRepository.delete
    original_local_chat_mutation = coordinator.local_chat_mutation

    async def delayed_delete(self, persisted_project) -> None:
        delete_started.set()
        await release_delete.wait()
        await original_delete(self, persisted_project)

    @asynccontextmanager
    async def observed_local_chat_mutation():
        nonlocal mutation_attempts
        mutation_attempts += 1
        if mutation_attempts == 3:
            all_mutations_attempted.set()
        async with original_local_chat_mutation():
            yield

    monkeypatch.setattr(ProjectsRepository, "delete", delayed_delete)
    monkeypatch.setattr(
        coordinator,
        "local_chat_mutation",
        observed_local_chat_mutation,
    )

    deletion = asyncio.create_task(client.delete(f"/api/v1/projects/{project['id']}"))
    await delete_started.wait()
    creation = asyncio.create_task(
        client.put(
            f"/api/v1/projects/{project['id']}/chat/threads/{uuid4()}",
            json={"title": "Must not escape"},
        )
    )
    fork = asyncio.create_task(
        client.post(
            f"/api/v1/chat/threads/{source['id']}/messages/{assistant_message_id}/fork",
            json={
                "workspaceState": {
                    "openDocumentIds": [],
                    "activeDocumentId": None,
                    "pageByDocumentId": {},
                }
            },
        )
    )
    await all_mutations_attempted.wait()
    assert not creation.done()
    assert not fork.done()

    release_delete.set()
    delete_response, create_response, fork_response = await asyncio.gather(
        deletion,
        creation,
        fork,
    )
    assert delete_response.status_code == 204
    assert create_response.status_code == 404
    assert fork_response.status_code == 404


async def test_project_delete_removes_all_quiescent_runtime_channels(
    client,
    app,
) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": "Runtime cleanup"})
    ).json()
    event_streams = []
    try:
        for title in ("First", "Second"):
            thread = (
                await client.put(
                    f"/api/v1/projects/{project['id']}/chat/threads/{uuid4()}",
                    json={"title": title},
                )
            ).json()

            async def ineligible():
                return IneligibleRegeneration()

            subscription = await app.state.thread_run_coordinator.subscribe(
                UUID(thread["id"]),
                ineligible,
            )
            events = subscription.events()
            event_streams.append(events)
            await anext(events)

        assert len(event_streams) >= 2
        deleted = await client.delete(f"/api/v1/projects/{project['id']}")
        assert deleted.status_code == 204
        for events in event_streams:
            with pytest.raises(StopAsyncIteration):
                await asyncio.wait_for(anext(events), timeout=1)
    finally:
        for events in event_streams:
            await events.aclose()


async def test_project_delete_commit_failure_restores_complete_durable_graph(
    app,
    session_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target_project_id = uuid4()
    other_project_id = uuid4()
    orphan_document_id = uuid4()
    shared_document_id = uuid4()
    target_thread_id = uuid4()
    target_message_id = uuid4()
    target_anchor_id = uuid4()
    other_project_name = "Rollback unaffected"

    async with session_factory() as session:
        session.add_all(
            [
                Project(id=target_project_id, name="Rollback target"),
                Project(id=other_project_id, name=other_project_name),
                Document(
                    id=orphan_document_id,
                    title="Project-only document",
                    original_filename="project-only.pdf",
                    file_size=15,
                    checksum_sha256="1" * 64,
                    status=DocumentStatus.indexed,
                ),
                Document(
                    id=shared_document_id,
                    title="Shared document",
                    original_filename="shared.pdf",
                    file_size=15,
                    checksum_sha256="2" * 64,
                    status=DocumentStatus.indexed,
                ),
                DocumentArtifact(
                    document_id=orphan_document_id,
                    source_pdf=b"%PDF-1.4 rollback",
                ),
                ProjectDocument(
                    project_id=target_project_id,
                    document_id=orphan_document_id,
                ),
                ProjectDocument(
                    project_id=target_project_id,
                    document_id=shared_document_id,
                ),
                ProjectDocument(
                    project_id=other_project_id,
                    document_id=shared_document_id,
                ),
                ChatThread(
                    id=target_thread_id,
                    project_id=target_project_id,
                    title="Rollback thread",
                ),
                ChatMessage(
                    id=target_message_id,
                    thread_id=target_thread_id,
                    role=ChatMessageRole.human,
                    content="This message must survive rollback",
                ),
                DocumentChatAnchor(
                    id=target_anchor_id,
                    document_id=orphan_document_id,
                    thread_id=target_thread_id,
                    message_id=target_message_id,
                    selected_text="rollback anchor",
                    pages_json=[],
                ),
            ]
        )
        await session.commit()

    coordinator = app.state.thread_run_coordinator
    cleanup_calls: list[tuple[UUID, ...]] = []
    original_remove_threads_runtime = coordinator.remove_threads_runtime
    async with session_factory() as deletion_session:

        async def fail_real_commit_after_runtime_cleanup(
            thread_ids: tuple[UUID, ...],
        ) -> None:
            cleanup_calls.append(thread_ids)
            await original_remove_threads_runtime(thread_ids)
            deletion_session.add(Project(name=other_project_name))

        monkeypatch.setattr(
            coordinator,
            "remove_threads_runtime",
            fail_real_commit_after_runtime_cleanup,
        )
        with pytest.raises(IntegrityError):
            await delete_project(
                project_id=target_project_id,
                request=_route_request(app),
                session=deletion_session,
            )

    assert cleanup_calls == [(target_thread_id,)]
    async with session_factory() as session:
        target_project = await session.get(Project, target_project_id)
        other_project = await session.get(Project, other_project_id)
        assert target_project is not None
        assert other_project is not None
        assert other_project.name == other_project_name
        assert await _count(session, Project) == 2
        assert await session.get(Document, orphan_document_id) is not None
        assert await session.get(Document, shared_document_id) is not None
        assert await session.get(DocumentArtifact, orphan_document_id) is not None
        assert await session.get(ChatThread, target_thread_id) is not None
        assert await session.get(ChatMessage, target_message_id) is not None
        assert await session.get(DocumentChatAnchor, target_anchor_id) is not None
        assert (
            await _count(
                session,
                ProjectDocument,
                ProjectDocument.project_id == target_project_id,
            )
            == 2
        )
        assert (
            await _count(
                session,
                ProjectDocument,
                ProjectDocument.project_id == other_project_id,
                ProjectDocument.document_id == shared_document_id,
            )
            == 1
        )

    initial = await _read_initial_thread_status(app, target_thread_id)
    assert initial["activity"] == "idle"
    assert initial.get("activeRunId") is None
    assert initial.get("error") is None


async def _add_document_with_metadata(session, document_id: UUID, title: str) -> None:
    document = Document(
        id=document_id,
        title=title,
        original_filename=f"{title.lower()}.pdf",
        file_size=15,
        checksum_sha256=str(document_id).replace("-", "")[:64].ljust(64, "0"),
        status=DocumentStatus.indexed,
        processing_progress_json={"phase": "done"},
    )
    session.add(document)
    session.add(
        DocumentArtifact(
            document_id=document_id,
            source_pdf=b"%PDF-1.4 source",
            annotated_pdf=b"%PDF-1.4 annotated",
            ocr_markdown="Theorem 1. Metadata survives.",
            ocr_blocks_json=[],
            rag_manifest_json={"chunk_count": 1},
        )
    )
    session.add(
        DocumentAlignmentPage(
            document_id=document_id,
            page_index=0,
            alignment_version=1,
            pdf_line_count=1,
            mapped_line_count=1,
            alignment_json={"lines": []},
        )
    )
    session.add(
        DocumentStatementExtractionPart(
            document_id=document_id,
            run_key="run",
            chunk_id="chunk",
            source_start=0,
            source_end=8,
            source_text_sha256="1" * 64,
            payload_json={"statements": []},
        )
    )
    statement = DocumentStatement(
        document_id=document_id,
        statement_index=0,
        statement_type="Theorem",
        author_label="1",
        system_number="1",
        statement_text="Theorem 1. Metadata survives.",
    )
    session.add(statement)
    await session.flush()
    session.add(
        DocumentStatementLabel(
            document_statement_id=statement.id,
            document_id=document_id,
            label_kind="latex",
            normalized_type="theorem",
            normalized_label="1",
        )
    )
    session.add(
        DocumentChunk(
            document_id=document_id,
            chunk_id="chunk-0",
            text="Theorem 1. Metadata survives.",
            search_text="theorem 1 metadata survives",
            statement_indices_json=[0],
        )
    )


async def _assert_document_metadata_count(
    session,
    document_id: UUID,
    expected_count: int,
) -> None:
    assert (
        await _count(
            session,
            DocumentArtifact,
            DocumentArtifact.document_id == document_id,
        )
        == expected_count
    )
    assert (
        await _count(
            session,
            DocumentAlignmentPage,
            DocumentAlignmentPage.document_id == document_id,
        )
        == expected_count
    )
    assert (
        await _count(
            session,
            DocumentStatementExtractionPart,
            DocumentStatementExtractionPart.document_id == document_id,
        )
        == expected_count
    )
    assert (
        await _count(
            session,
            DocumentStatement,
            DocumentStatement.document_id == document_id,
        )
        == expected_count
    )
    assert (
        await _count(
            session,
            DocumentStatementLabel,
            DocumentStatementLabel.document_id == document_id,
        )
        == expected_count
    )
    assert (
        await _count(
            session,
            DocumentChunk,
            DocumentChunk.document_id == document_id,
        )
        == expected_count
    )


async def _count(session, model, *criteria) -> int:
    count = await session.scalar(
        select(func.count()).select_from(model).where(*criteria)
    )
    return int(count or 0)
