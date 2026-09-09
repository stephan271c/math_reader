from __future__ import annotations

import asyncio
from collections.abc import Sequence
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

import pytest
from langgraph.checkpoint.base import empty_checkpoint
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError

import app.projects.lifecycle as project_lifecycle
from app.chat.agent.runtime_config import pdf_chat_agent_config
from app.chat.enums import ChatMessageRole
from app.chat.models import ChatMessage, ChatThread
from app.chat.runs.service import PreparedChatRun
from app.chat.streaming.protocol import StartChunk
from app.documents.exceptions import DocumentNotFoundError
from app.documents.enums import DocumentStatus
from app.documents.models import (
    Document,
    DocumentAlignmentPage,
    DocumentArtifact,
    DocumentChatAnchor,
    DocumentStatementExtractionCheckpoint,
)
from app.documents.repositories.documents import DocumentsRepository
from app.projects.exceptions import ProjectNotFoundError
from app.projects.models import Project, ProjectDocument
from app.projects.repository import ProjectsRepository
from app.projects.lifecycle import ProjectLifecycleService
from app.rag.models import DocumentChunk
from app.statement_index.models import DocumentStatement, DocumentStatementLabel
from tests.app.chat_streaming_helpers import (
    _create_chat_thread,
    _start_test_retained_run,
)
from tests.app.chat_message_test_support import synthetic_chat_message_storage_fields
from tests.app.documents.alignment.factories import current_alignment_page


async def _create_project_chat_thread_id(
    client,
    project_id: str,
    *,
    title: str,
) -> UUID:
    thread = await _create_chat_thread(client, project_id, title=title)
    return UUID(thread["id"])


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


async def test_document_snapshots_use_membership_owned_stable_order(
    session_factory,
) -> None:
    membership_time = datetime(2026, 2, 3, tzinfo=UTC)
    async with session_factory() as session:
        project = Project(name=f"Snapshot order {uuid4()}")
        lower_id = Document(
            id=UUID(int=1),
            title="Lower ID",
            original_filename="lower.pdf",
            status=DocumentStatus.uploaded,
        )
        higher_id = Document(
            id=UUID(int=2),
            title="Higher ID",
            original_filename="higher.pdf",
            status=DocumentStatus.uploaded,
        )
        session.add_all([project, lower_id, higher_id])
        await session.flush()
        session.add_all(
            [
                ProjectDocument(
                    project_id=project.id,
                    original_filename=lower_id.original_filename,
                    document_id=lower_id.id,
                    created_at=membership_time,
                ),
                ProjectDocument(
                    project_id=project.id,
                    original_filename=higher_id.original_filename,
                    document_id=higher_id.id,
                    created_at=membership_time,
                ),
            ]
        )
        await session.flush()

        snapshots = await ProjectsRepository(session).list_document_snapshots(
            project.id
        )

    assert [snapshot.id for snapshot in snapshots] == [
        str(higher_id.id),
        str(lower_id.id),
    ]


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
        data={"extraction_api_key": "request-key"},
    )

    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == "request_validation_failed"
    assert [issue["path"] for issue in error["details"]["issues"]] == [
        ["body", "extraction_api_key"],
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


async def test_remove_project_document_preserves_shared_document(
    client,
    session_factory,
) -> None:
    target_project_id = uuid4()
    other_project_id = uuid4()
    document_id = uuid4()
    async with session_factory() as session:
        session.add_all(
            [
                Project(id=target_project_id, name="Remove membership"),
                Project(id=other_project_id, name="Keep membership"),
            ]
        )
        await _add_document_with_metadata(session, document_id, "Shared")
        session.add_all(
            [
                ProjectDocument(
                    project_id=target_project_id,
                    original_filename=select(Document.original_filename)
                    .where(Document.id == document_id)
                    .scalar_subquery(),
                    document_id=document_id,
                ),
                ProjectDocument(
                    project_id=other_project_id,
                    original_filename=select(Document.original_filename)
                    .where(Document.id == document_id)
                    .scalar_subquery(),
                    document_id=document_id,
                ),
            ]
        )
        await session.commit()

    response = await client.delete(
        f"/api/v1/projects/{target_project_id}/documents/{document_id}"
    )

    assert response.status_code == 204
    async with session_factory() as session:
        assert await session.get(Document, document_id) is not None
        assert (
            await session.get(
                ProjectDocument,
                (target_project_id, document_id),
            )
            is None
        )
        assert (
            await session.get(
                ProjectDocument,
                (other_project_id, document_id),
            )
            is not None
        )
        await _assert_document_metadata_count(session, document_id, 1)


async def test_remove_project_document_deletes_orphaned_document_metadata(
    client,
    session_factory,
) -> None:
    project_id = uuid4()
    document_id = uuid4()
    thread_id = uuid4()
    message_id = uuid4()
    anchor_id = uuid4()
    async with session_factory() as session:
        session.add(Project(id=project_id, name="Delete orphan"))
        await _add_document_with_metadata(session, document_id, "Exclusive")
        session.add_all(
            [
                ProjectDocument(
                    project_id=project_id,
                    original_filename=select(Document.original_filename)
                    .where(Document.id == document_id)
                    .scalar_subquery(),
                    document_id=document_id,
                ),
                ChatThread(
                    id=thread_id,
                    project_id=project_id,
                    title="Keep chat history",
                ),
                ChatMessage(
                    id=message_id,
                    thread_id=thread_id,
                    role=ChatMessageRole.human,
                    **synthetic_chat_message_storage_fields(
                        message_id=message_id,
                        role=ChatMessageRole.human,
                        content="Discuss the exclusive document",
                    ),
                ),
                DocumentChatAnchor(
                    id=anchor_id,
                    document_id=document_id,
                    thread_id=thread_id,
                    message_id=message_id,
                    selected_text="related document asset",
                    pages_json=[],
                ),
            ]
        )
        await session.commit()

    response = await client.delete(
        f"/api/v1/projects/{project_id}/documents/{document_id}"
    )

    assert response.status_code == 204
    async with session_factory() as session:
        assert await session.get(Document, document_id) is None
        assert await session.get(DocumentChatAnchor, anchor_id) is None
        assert await session.get(ChatThread, thread_id) is not None
        assert await session.get(ChatMessage, message_id) is not None
        await _assert_document_metadata_count(session, document_id, 0)


async def test_remove_project_document_requires_current_membership(
    client,
    session_factory,
) -> None:
    project_id = uuid4()
    document_id = uuid4()
    async with session_factory() as session:
        session.add(Project(id=project_id, name="Unrelated project"))
        await _add_document_with_metadata(session, document_id, "Unrelated")
        await session.commit()

    response = await client.delete(
        f"/api/v1/projects/{project_id}/documents/{document_id}"
    )

    assert response.status_code == 404
    assert response.json()["error"]["code"] == "document_not_found"
    async with session_factory() as session:
        assert await session.get(Document, document_id) is not None
        await _assert_document_metadata_count(session, document_id, 1)


@pytest.mark.parametrize("operation", ["delete_project", "remove_document"])
async def test_lifecycle_cancellation_rolls_back_mutated_document_graph(
    app, session_factory, monkeypatch: pytest.MonkeyPatch, operation: str
) -> None:
    project_id, document_id = uuid4(), uuid4()
    async with session_factory() as session:
        session.add(Project(id=project_id, name="Cancelled lifecycle"))
        await _add_document_with_metadata(session, document_id, "Cancelled document")
        session.add(
            ProjectDocument(
                project_id=project_id,
                document_id=document_id,
                original_filename="cancelled document.pdf",
            )
        )
        await session.commit()

    deleted = asyncio.Event()
    original_delete = DocumentsRepository.delete_orphaned_documents

    async def pause_after_deletion(repository, document_ids):
        result = await original_delete(repository, document_ids)
        assert result == [document_id]
        deleted.set()
        await asyncio.Event().wait()
        return result

    monkeypatch.setattr(
        DocumentsRepository, "delete_orphaned_documents", pause_after_deletion
    )
    async with session_factory() as session:
        service = ProjectLifecycleService(
            session,
            app.state.chat_mutation_authority,
            app.state.retained_chat_run_manager,
        )
        task = asyncio.create_task(
            service.delete_project(
                project_id, checkpoint_history=app.state.pdf_chat_checkpoint_history
            )
            if operation == "delete_project"
            else service.remove_project_document(project_id, document_id)
        )
        try:
            await asyncio.wait_for(deleted.wait(), timeout=5)
        finally:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        assert not session.in_transaction()

    async with session_factory() as session:
        assert await session.get(Project, project_id) is not None
        assert await session.get(ProjectDocument, (project_id, document_id)) is not None
        assert await session.get(Document, document_id) is not None
        await _assert_document_metadata_count(session, document_id, 1)


@pytest.mark.postgres_concurrency
@pytest.mark.parametrize("removed", ["project", "membership"])
async def test_membership_removal_revalidates_after_acquiring_mutation_authority(
    app, session_factory, monkeypatch: pytest.MonkeyPatch, removed: str
) -> None:
    project_id, document_id = uuid4(), uuid4()
    async with session_factory() as session:
        session.add(Project(id=project_id, name="Revalidated lifecycle"))
        await _add_document_with_metadata(session, document_id, "Revalidated document")
        session.add(
            ProjectDocument(
                project_id=project_id,
                document_id=document_id,
                original_filename="revalidated document.pdf",
            )
        )
        await session.commit()

    authority = app.state.chat_mutation_authority
    original_mutation = authority.local_chat_mutation
    waiting_for_authority = asyncio.Event()

    @asynccontextmanager
    async def observed_mutation():
        waiting_for_authority.set()
        async with original_mutation():
            yield

    monkeypatch.setattr(authority, "local_chat_mutation", observed_mutation)
    async with session_factory() as session:
        service = ProjectLifecycleService(
            session, authority, app.state.retained_chat_run_manager
        )
        async with original_mutation():
            task = asyncio.create_task(
                service.remove_project_document(project_id, document_id)
            )
            try:
                await asyncio.wait_for(waiting_for_authority.wait(), timeout=5)
                async with session_factory() as competing_session:
                    projects = ProjectsRepository(competing_session)
                    if removed == "project":
                        await projects.delete(await projects.get(project_id))
                    else:
                        await projects.remove_document(project_id, document_id)
                    await competing_session.commit()
            except BaseException:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
                raise
        expected = (
            ProjectNotFoundError if removed == "project" else DocumentNotFoundError
        )
        with pytest.raises(expected):
            await asyncio.wait_for(task, timeout=5)
        assert not session.in_transaction()

    async with session_factory() as session:
        assert await session.get(Document, document_id) is not None
        await _assert_document_metadata_count(session, document_id, 1)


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
        session.add_all(
            [
                ProjectDocument(
                    project_id=target_project_id,
                    original_filename=select(Document.original_filename)
                    .where(Document.id == orphan_document_id)
                    .scalar_subquery(),
                    document_id=orphan_document_id,
                ),
                ProjectDocument(
                    project_id=target_project_id,
                    original_filename=select(Document.original_filename)
                    .where(Document.id == shared_document_id)
                    .scalar_subquery(),
                    document_id=shared_document_id,
                ),
                ProjectDocument(
                    project_id=other_project_id,
                    original_filename=select(Document.original_filename)
                    .where(Document.id == shared_document_id)
                    .scalar_subquery(),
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
        target_message_id = uuid4()
        target_message = ChatMessage(
            id=target_message_id,
            thread_id=target_thread_id,
            role=ChatMessageRole.human,
            **synthetic_chat_message_storage_fields(
                message_id=target_message_id,
                role=ChatMessageRole.human,
                content="Delete this message",
            ),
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
        await _assert_document_metadata_count(session, shared_document_id, 1)
        assert (
            await _count(
                session,
                DocumentChatAnchor,
                DocumentChatAnchor.document_id == shared_document_id,
            )
            == 1
        )


@pytest.mark.parametrize("operation", ["delete_project", "remove_document"])
async def test_project_lifecycle_settles_all_owned_runs_before_sql_and_spares_other(
    client,
    app,
    session_factory,
    monkeypatch: pytest.MonkeyPatch,
    operation: str,
) -> None:
    target_project = (
        await client.post("/api/v1/projects", json={"name": "Active target"})
    ).json()
    other_project = (
        await client.post("/api/v1/projects", json={"name": "Active survivor"})
    ).json()
    target_thread_ids = [
        await _create_project_chat_thread_id(
            client,
            target_project["id"],
            title="Delete active",
        )
        for _ in range(2)
    ]
    other_thread_id = await _create_project_chat_thread_id(
        client,
        other_project["id"],
        title="Keep active",
    )

    document_id = uuid4()
    async with session_factory() as session:
        await _add_document_with_metadata(session, document_id, "Active membership")
        session.add(
            ProjectDocument(
                project_id=UUID(target_project["id"]),
                document_id=document_id,
                original_filename="active membership.pdf",
            )
        )
        await session.commit()

    settled: set[UUID] = set()
    release_other = asyncio.Event()

    async def blocked(prepared: PreparedChatRun):
        yield StartChunk(messageId=str(uuid4()))
        try:
            if prepared.thread_id == other_thread_id:
                await release_other.wait()
            else:
                await asyncio.Event().wait()
        finally:
            if prepared.thread_id in target_thread_ids:
                settled.add(prepared.thread_id)

    admissions = [
        await _start_test_retained_run(
            app,
            project_id=UUID(target_project["id"]),
            thread_id=thread_id,
            stream_factory=blocked,
        )
        for thread_id in target_thread_ids
    ]
    other_admission = await _start_test_retained_run(
        app,
        project_id=UUID(other_project["id"]),
        thread_id=other_thread_id,
        stream_factory=blocked,
    )
    for admission in (*admissions, other_admission):
        assert await anext(admission.reader)

    mutation_method = "delete" if operation == "delete_project" else "remove_document"
    original_mutation = getattr(ProjectsRepository, mutation_method)

    async def assert_quiescent_before_mutation(self, *args):
        assert settled == set(target_thread_ids)
        assert await app.state.retained_chat_run_manager.is_thread_active(
            other_thread_id
        )
        return await original_mutation(self, *args)

    monkeypatch.setattr(
        ProjectsRepository, mutation_method, assert_quiescent_before_mutation
    )
    url = f"/api/v1/projects/{target_project['id']}"
    if operation == "remove_document":
        url += f"/documents/{document_id}"
    response = await client.delete(url)
    assert response.status_code == 204, response.text
    assert await app.state.retained_chat_run_manager.is_thread_active(other_thread_id)

    for admission in admissions:
        await admission.reader.aclose()
    release_other.set()
    async for _chunk in other_admission.reader:
        pass


async def test_delete_project_cleans_all_owned_checkpoint_histories_after_commit(
    client,
    app,
    session_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target_project = (
        await client.post("/api/v1/projects", json={"name": "Checkpoint target"})
    ).json()
    other_project = (
        await client.post("/api/v1/projects", json={"name": "Checkpoint survivor"})
    ).json()
    target_thread_ids = [
        await _create_project_chat_thread_id(
            client,
            target_project["id"],
            title=f"Delete checkpoint {index}",
        )
        for index in range(2)
    ]
    other_thread_id = await _create_project_chat_thread_id(
        client,
        other_project["id"],
        title="Keep checkpoint",
    )
    for thread_id in [*target_thread_ids, other_thread_id]:
        await _seed_checkpoint(app, thread_id)

    history = app.state.pdf_chat_checkpoint_history
    original_delete_thread = history.delete_thread
    cleanup_calls: list[UUID] = []

    async def delete_checkpoint_after_sql_commit(thread_id: UUID) -> None:
        async with session_factory() as verification_session:
            assert await verification_session.get(ChatThread, thread_id) is None
        cleanup_calls.append(thread_id)
        await original_delete_thread(thread_id)

    monkeypatch.setattr(history, "delete_thread", delete_checkpoint_after_sql_commit)

    response = await client.delete(f"/api/v1/projects/{target_project['id']}")

    assert response.status_code == 204
    assert len(cleanup_calls) == len(target_thread_ids)
    assert set(cleanup_calls) == set(target_thread_ids)
    for thread_id in target_thread_ids:
        assert not await _checkpoint_exists(app, thread_id)
    assert await _checkpoint_exists(app, other_thread_id)


async def test_project_checkpoint_cleanup_failure_isolated_per_thread(
    client,
    app,
    session_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": "Partial cleanup"})
    ).json()
    thread_ids = [
        await _create_project_chat_thread_id(
            client,
            project["id"],
            title=f"Thread {index}",
        )
        for index in range(3)
    ]
    for thread_id in thread_ids:
        await _seed_checkpoint(app, thread_id)

    failed_thread_id = thread_ids[1]
    history = app.state.pdf_chat_checkpoint_history
    original_delete_thread = history.delete_thread
    cleanup_calls: list[UUID] = []
    warning_calls: list[tuple[str, tuple[object, ...], dict[str, object]]] = []

    async def fail_one_checkpoint_cleanup(thread_id: UUID) -> None:
        cleanup_calls.append(thread_id)
        if thread_id == failed_thread_id:
            raise RuntimeError("forced project checkpoint cleanup failure")
        await original_delete_thread(thread_id)

    def record_warning(
        message: str,
        *args: object,
        **kwargs: object,
    ) -> None:
        warning_calls.append((message, args, kwargs))

    monkeypatch.setattr(history, "delete_thread", fail_one_checkpoint_cleanup)
    monkeypatch.setattr(project_lifecycle.logger, "warning", record_warning)

    response = await client.delete(f"/api/v1/projects/{project['id']}")

    assert response.status_code == 204
    assert len(cleanup_calls) == len(thread_ids)
    assert set(cleanup_calls) == set(thread_ids)
    async with session_factory() as session:
        assert await session.get(Project, UUID(project["id"])) is None
        for thread_id in thread_ids:
            assert await session.get(ChatThread, thread_id) is None
    assert await _checkpoint_exists(app, failed_thread_id)
    for thread_id in set(thread_ids) - {failed_thread_id}:
        assert not await _checkpoint_exists(app, thread_id)
    assert len(warning_calls) == 1
    message, args, kwargs = warning_calls[0]
    assert "Failed to delete LangGraph checkpoint history" in message
    assert str(failed_thread_id) in message % args
    assert kwargs == {}


async def test_delete_project_without_threads_skips_checkpoint_cleanup(
    client,
    app,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": "No chat threads"})
    ).json()
    cleanup_calls: list[UUID] = []

    async def record_checkpoint_cleanup(thread_id: UUID) -> None:
        cleanup_calls.append(thread_id)

    monkeypatch.setattr(
        app.state.pdf_chat_checkpoint_history,
        "delete_thread",
        record_checkpoint_cleanup,
    )

    response = await client.delete(f"/api/v1/projects/{project['id']}")

    assert response.status_code == 204
    assert cleanup_calls == []


async def test_delete_missing_project_does_not_cleanup_checkpoint_namespaces(
    client,
    app,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    unrelated_thread_id = uuid4()
    await _seed_checkpoint(app, unrelated_thread_id)
    cleanup_calls: list[UUID] = []

    async def record_checkpoint_cleanup(thread_id: UUID) -> None:
        cleanup_calls.append(thread_id)

    monkeypatch.setattr(
        app.state.pdf_chat_checkpoint_history,
        "delete_thread",
        record_checkpoint_cleanup,
    )

    response = await client.delete(f"/api/v1/projects/{uuid4()}")

    assert response.status_code == 404
    assert cleanup_calls == []
    assert await _checkpoint_exists(app, unrelated_thread_id)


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
    source = await _create_chat_thread(
        client,
        project["id"],
        title="Source",
    )
    assistant_message_id = uuid4()
    async with session_factory() as session:
        session.add(
            ChatMessage(
                id=assistant_message_id,
                thread_id=UUID(source["id"]),
                role=ChatMessageRole.ai,
                **synthetic_chat_message_storage_fields(
                    message_id=assistant_message_id,
                    role=ChatMessageRole.ai,
                    content="Persisted fork target",
                ),
                turn_id=uuid4(),
            )
        )
        await session.commit()

    authority = app.state.chat_mutation_authority
    delete_started = asyncio.Event()
    release_delete = asyncio.Event()
    creation_attempted_mutation = asyncio.Event()
    mutation_attempts = 0
    original_delete = ProjectsRepository.delete
    original_local_chat_mutation = authority.local_chat_mutation

    async def delayed_delete(self, persisted_project) -> None:
        delete_started.set()
        await release_delete.wait()
        await original_delete(self, persisted_project)

    @asynccontextmanager
    async def observed_local_chat_mutation():
        nonlocal mutation_attempts
        mutation_attempts += 1
        if mutation_attempts == 2:
            creation_attempted_mutation.set()
        async with original_local_chat_mutation():
            yield

    monkeypatch.setattr(ProjectsRepository, "delete", delayed_delete)
    monkeypatch.setattr(
        authority,
        "local_chat_mutation",
        observed_local_chat_mutation,
    )

    deletion = asyncio.create_task(client.delete(f"/api/v1/projects/{project['id']}"))
    await delete_started.wait()
    creation = asyncio.create_task(
        client.post(
            f"/api/v1/projects/{project['id']}/chat/threads",
            headers={"Idempotency-Key": f"delete-race-{uuid4()}"},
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
    await creation_attempted_mutation.wait()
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
                    status=DocumentStatus.indexed,
                ),
                Document(
                    id=shared_document_id,
                    title="Shared document",
                    original_filename="shared.pdf",
                    status=DocumentStatus.indexed,
                ),
                DocumentArtifact(
                    document_id=orphan_document_id,
                    source_pdf=b"%PDF-1.4 rollback",
                ),
                ProjectDocument(
                    project_id=target_project_id,
                    original_filename=select(Document.original_filename)
                    .where(Document.id == orphan_document_id)
                    .scalar_subquery(),
                    document_id=orphan_document_id,
                ),
                ProjectDocument(
                    project_id=target_project_id,
                    original_filename=select(Document.original_filename)
                    .where(Document.id == shared_document_id)
                    .scalar_subquery(),
                    document_id=shared_document_id,
                ),
                ProjectDocument(
                    project_id=other_project_id,
                    original_filename=select(Document.original_filename)
                    .where(Document.id == shared_document_id)
                    .scalar_subquery(),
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
                    **synthetic_chat_message_storage_fields(
                        message_id=target_message_id,
                        role=ChatMessageRole.human,
                        content="This message must survive rollback",
                    ),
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

    await _seed_checkpoint(app, target_thread_id)
    checkpoint_cleanup_calls: list[UUID] = []

    async def record_checkpoint_cleanup(thread_id: UUID) -> None:
        checkpoint_cleanup_calls.append(thread_id)

    monkeypatch.setattr(
        app.state.pdf_chat_checkpoint_history,
        "delete_thread",
        record_checkpoint_cleanup,
    )

    original_delete_orphaned_documents = DocumentsRepository.delete_orphaned_documents
    async with session_factory() as deletion_session:

        async def introduce_commit_conflict(
            repository: DocumentsRepository,
            document_ids: Sequence[UUID],
        ) -> list[UUID]:
            deleted_ids = await original_delete_orphaned_documents(
                repository,
                document_ids,
            )
            deletion_session.add(Project(name=other_project_name))
            return deleted_ids

        monkeypatch.setattr(
            DocumentsRepository,
            "delete_orphaned_documents",
            introduce_commit_conflict,
        )
        with pytest.raises(IntegrityError):
            await ProjectLifecycleService(
                deletion_session,
                app.state.chat_mutation_authority,
                app.state.retained_chat_run_manager,
            ).delete_project(
                target_project_id,
                checkpoint_history=app.state.pdf_chat_checkpoint_history,
            )
    assert checkpoint_cleanup_calls == []
    assert await _checkpoint_exists(app, target_thread_id)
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


async def _add_document_with_metadata(session, document_id: UUID, title: str) -> None:
    pipeline_generation_id = uuid4()
    document = Document(
        id=document_id,
        pipeline_generation_id=pipeline_generation_id,
        title=title,
        original_filename=f"{title.lower()}.pdf",
        status=DocumentStatus.indexed,
        processing_progress_json={"phase": "done"},
    )
    session.add(document)
    session.add(
        DocumentArtifact(
            document_id=document_id,
            source_pdf=b"%PDF-1.4 source",
            annotations_json={
                "version": 1,
                "annotations": [],
                "deleted_annotation_ids": ["source-note"],
            },
            ocr_markdown="Theorem 1. Metadata survives.",
            ocr_blocks_json=[],
        )
    )
    session.add(
        current_alignment_page(
            document_id=document_id,
            pipeline_generation_id=pipeline_generation_id,
        )
    )
    session.add(
        DocumentStatementExtractionCheckpoint(
            document_id=document_id,
            pipeline_generation_id=pipeline_generation_id,
            chunk_id="chunk",
            input_fingerprint="f" * 64,
            normalized_result_json={"response": []},
            expires_at=datetime.now(UTC) + timedelta(hours=1),
        )
    )
    statement = DocumentStatement(
        document_id=document_id,
        statement_index=0,
        statement_type="Theorem",
        author_label="1",
        system_number="1",
        statement_text="Theorem 1. Metadata survives.",
        markdown_start_offset=0,
        markdown_end_offset=1,
    )
    session.add(statement)
    await session.flush()
    session.add(
        DocumentStatementLabel(
            document_statement_id=statement.id,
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
            markdown_start_offset=0,
            markdown_end_offset=1,
            statement_part_memberships_json=[
                {"statement_index": 0, "parts": ["statement"]}
            ],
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
            DocumentStatementExtractionCheckpoint,
            DocumentStatementExtractionCheckpoint.document_id == document_id,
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
        await session.scalar(
            select(func.count())
            .select_from(DocumentStatementLabel)
            .join(
                DocumentStatement,
                DocumentStatement.id == DocumentStatementLabel.document_statement_id,
            )
            .where(DocumentStatement.document_id == document_id)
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


async def _count(session, model, *criteria) -> int:
    count = await session.scalar(
        select(func.count()).select_from(model).where(*criteria)
    )
    return int(count or 0)
