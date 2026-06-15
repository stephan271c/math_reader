from __future__ import annotations

from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

import pytest
from fastapi.exceptions import RequestValidationError
from sqlalchemy import func, select

from app.chat.enums import ChatMessageRole
from app.chat.models import ChatMessage, ChatThread
from app.core.config import get_settings
from app.chat.runs.turn_locks import ThreadTurnLockManager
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
from app.projects.routes import _extraction_config_from_form, _resolve_extraction_config
from app.rag.models import DocumentChunk
from app.statement_index.models import DocumentStatement, DocumentStatementLabel


def test_upload_form_extraction_config_blank_values_are_absent() -> None:
    assert (
        _extraction_config_from_form(
            api_key=" ",
            model="",
            provider="\t",
            base_url=" ",
            chunk_limit=None,
            reasoning_effort="",
        )
        is None
    )


def test_upload_form_extraction_config_omits_blank_provider() -> None:
    config = _extraction_config_from_form(
        api_key="test-key",
        model="test-model",
        provider=" ",
        base_url="https://llm.test/v1",
        chunk_limit=10000,
    )

    assert config is not None
    assert config.provider is None
    assert config.api_key == "test-key"
    assert config.model == "test-model"
    assert config.base_url == "https://llm.test/v1"
    assert config.chunk_limit == 10000


def test_upload_form_partial_request_config_raises_request_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("APP_EXTRACTION_LLM_API_KEY", raising=False)
    monkeypatch.delenv("APP_EXTRACTION_LLM_MODEL", raising=False)
    monkeypatch.delenv("APP_EXTRACTION_LLM_PROVIDER", raising=False)
    monkeypatch.delenv("APP_EXTRACTION_LLM_BASE_URL", raising=False)
    get_settings.cache_clear()
    config = _extraction_config_from_form(
        api_key="test-key",
        model="test-model",
        provider=None,
        base_url="",
        chunk_limit=10000,
    )

    try:
        with pytest.raises(RequestValidationError) as exc_info:
            _resolve_extraction_config(config)
    finally:
        get_settings.cache_clear()

    assert "base_url" in str(exc_info.value)


async def test_create_list_and_update_projects(client) -> None:
    create_response = await client.post(
        "/api/v1/projects",
        json={"name": "Geometry"},
    )
    assert create_response.status_code == 201
    project = create_response.json()
    assert project["name"] == "Geometry"
    assert "description" not in project

    list_response = await client.get("/api/v1/projects")
    assert list_response.status_code == 200
    assert len(list_response.json()) == 1
    assert "description" not in list_response.json()[0]

    update_response = await client.patch(
        f"/api/v1/projects/{project['id']}",
        json={"name": "Topology"},
    )
    assert update_response.status_code == 200
    assert update_response.json()["name"] == "Topology"
    assert "description" not in update_response.json()


async def test_project_description_is_not_accepted(client) -> None:
    create_response = await client.post(
        "/api/v1/projects",
        json={"name": "Geometry", "description": "Research notes"},
    )
    assert create_response.status_code == 422


async def test_get_project_returns_404_for_missing_project(client) -> None:
    response = await client.get(f"/api/v1/projects/{uuid4()}")

    assert response.status_code == 404
    assert response.json()["error"]["code"] == "project_not_found"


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


async def test_delete_project_returns_404_for_missing_project(client) -> None:
    response = await client.delete(f"/api/v1/projects/{uuid4()}")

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


async def test_delete_project_returns_conflict_for_busy_thread_without_deleting(
    client,
    app,
) -> None:
    project = (await client.post("/api/v1/projects", json={"name": "Busy"})).json()
    thread = (
        await client.post(
            f"/api/v1/projects/{project['id']}/chat/threads",
            json={"title": "Busy thread"},
        )
    ).json()
    manager = ThreadTurnLockManager()
    app.state.thread_turn_lock_manager = manager
    turn_lock = await manager.acquire(UUID(thread["id"]))

    try:
        response = await client.delete(f"/api/v1/projects/{project['id']}")
    finally:
        await turn_lock.release()

    assert response.status_code == 409
    assert response.json()["error"]["code"] == "chat_turn_conflict"
    projects = (await client.get("/api/v1/projects")).json()
    assert [item["id"] for item in projects] == [project["id"]]
    threads = (
        await client.get(f"/api/v1/projects/{project['id']}/chat/threads")
    ).json()
    assert [item["id"] for item in threads] == [thread["id"]]


async def _add_document_with_metadata(session, document_id: UUID, title: str) -> None:
    document = Document(
        id=document_id,
        title=title,
        original_filename=f"{title.lower()}.pdf",
        content_type="application/pdf",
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
