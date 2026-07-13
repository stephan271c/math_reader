from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

import pytest
from sqlalchemy import func, select

from app.chat.enums import ChatMessageRole
from app.chat.exceptions import ThreadNotFoundError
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
from app.rag.models import DocumentChunk
from app.statement_index.models import DocumentStatement, DocumentStatementLabel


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


async def test_delete_project_waits_for_busy_thread_then_deletes(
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
    coordinator = app.state.thread_run_coordinator
    acquire = coordinator.acquire_mutation_lease
    turn_lock = await acquire(UUID(thread["id"]))
    waiting_acquire_started = asyncio.Event()

    async def observed_acquire(thread_id: UUID):
        waiting_acquire_started.set()
        return await acquire(thread_id)

    monkeypatch.setattr(
        coordinator,
        "acquire_mutation_lease",
        observed_acquire,
    )

    delete_task = asyncio.create_task(
        client.delete(f"/api/v1/projects/{project['id']}")
    )
    await asyncio.wait_for(waiting_acquire_started.wait(), timeout=2)
    assert not delete_task.done()

    await turn_lock.release()
    response = await asyncio.wait_for(delete_task, timeout=2)

    assert response.status_code == 204
    projects = (await client.get("/api/v1/projects")).json()
    assert projects == []
    thread_response = await client.get(f"/api/v1/chat/threads/{thread['id']}")
    assert thread_response.status_code == 404


async def test_project_delete_fences_new_threads_and_assistant_forks(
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
    source_thread_id = UUID(source["id"])
    assistant_message_id = uuid4()
    async with session_factory() as session:
        session.add(
            ChatMessage(
                id=assistant_message_id,
                thread_id=source_thread_id,
                role=ChatMessageRole.ai,
                content="Persisted fork target",
                turn_id=uuid4(),
            )
        )
        await session.commit()

    coordinator = app.state.thread_run_coordinator
    acquire_mutation_lease = coordinator.acquire_mutation_lease
    source_lease = await acquire_mutation_lease(source_thread_id)
    deletion_waiting = asyncio.Event()

    async def observed_acquire(thread_id: UUID):
        if thread_id == source_thread_id:
            deletion_waiting.set()
        return await acquire_mutation_lease(thread_id)

    monkeypatch.setattr(coordinator, "acquire_mutation_lease", observed_acquire)
    deletion = asyncio.create_task(client.delete(f"/api/v1/projects/{project['id']}"))
    await asyncio.wait_for(deletion_waiting.wait(), timeout=2)

    creation = asyncio.create_task(
        client.put(
            f"/api/v1/projects/{project['id']}/chat/threads/{uuid4()}",
            json={"title": "Must not escape"},
        )
    )
    fork = asyncio.create_task(
        client.post(
            f"/api/v1/chat/threads/{source['id']}/messages/{assistant_message_id}/fork"
        )
    )
    await asyncio.sleep(0.05)
    assert not creation.done()
    assert not fork.done()

    await source_lease.release()
    delete_response, create_response, fork_response = await asyncio.gather(
        deletion,
        creation,
        fork,
    )

    assert delete_response.status_code == 204
    assert create_response.status_code == 404
    assert fork_response.status_code == 404
    assert (await client.get("/api/v1/projects")).json() == []
    assert (await client.get(f"/api/v1/chat/threads/{source['id']}")).status_code == 404
    async with session_factory() as session:
        thread_count = await session.scalar(
            select(func.count()).select_from(ChatThread)
        )
    assert thread_count == 0


async def test_delete_project_acquires_thread_locks_in_deterministic_order(
    client,
    app,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": "Ordered delete"})
    ).json()
    thread_ids: list[UUID] = []
    for title in ("First", "Second", "Third"):
        thread = (
            await client.put(
                f"/api/v1/projects/{project['id']}/chat/threads/{uuid4()}",
                json={"title": title},
            )
        ).json()
        thread_ids.append(UUID(thread["id"]))
    coordinator = app.state.thread_run_coordinator
    acquire = coordinator.acquire_mutation_lease
    acquired_thread_ids: list[UUID] = []

    async def observed_acquire(thread_id: UUID):
        acquired_thread_ids.append(thread_id)
        return await acquire(thread_id)

    monkeypatch.setattr(
        coordinator,
        "acquire_mutation_lease",
        observed_acquire,
    )

    response = await client.delete(f"/api/v1/projects/{project['id']}")

    assert response.status_code == 204
    assert acquired_thread_ids == sorted(thread_ids, key=str)


async def test_project_delete_cancellation_after_commit_evicts_every_thread(
    client,
    app,
    session_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = (
        await client.post(
            "/api/v1/projects",
            json={"name": "Cancel multi-thread delete"},
        )
    ).json()
    thread_ids: list[UUID] = []
    event_streams = []
    coordinator = app.state.thread_run_coordinator

    async def ineligible():
        return IneligibleRegeneration()

    for title in ("First", "Second"):
        thread = (
            await client.put(
                f"/api/v1/projects/{project['id']}/chat/threads/{uuid4()}",
                json={"title": title},
            )
        ).json()
        thread_id = UUID(thread["id"])
        thread_ids.append(thread_id)
        subscription = await coordinator.subscribe(thread_id, ineligible)
        events = subscription.events()
        await anext(events)
        event_streams.append(events)

    eviction_started = asyncio.Event()
    allow_eviction = asyncio.Event()
    evict_all = coordinator.evict_all

    async def delayed_evict_all(leases):
        eviction_started.set()
        await allow_eviction.wait()
        await evict_all(leases)

    monkeypatch.setattr(coordinator, "evict_all", delayed_evict_all)
    deletion = asyncio.create_task(client.delete(f"/api/v1/projects/{project['id']}"))
    await asyncio.wait_for(eviction_started.wait(), timeout=2)

    async with session_factory() as session:
        assert await session.get(Project, UUID(project["id"])) is None
        for thread_id in thread_ids:
            assert await session.get(ChatThread, thread_id) is None

    deletion.cancel()
    await asyncio.sleep(0)
    assert not deletion.done()
    allow_eviction.set()
    with pytest.raises(asyncio.CancelledError):
        await deletion

    for thread_id, events in zip(thread_ids, event_streams, strict=True):
        with pytest.raises(ThreadNotFoundError):
            await coordinator.acquire_mutation_lease(thread_id)
        with pytest.raises(StopAsyncIteration):
            await asyncio.wait_for(anext(events), timeout=1)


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
