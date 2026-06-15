"""Document API integration tests.

Scenario map:
- stale shard rebuild/fallback;
- source hash validation gates current page-shard reuse;
- missing shard fallback/raw resolution.
"""

from __future__ import annotations

import hashlib
import threading
from uuid import UUID, uuid4

import pytest
from pydantic import ValidationError
from sqlalchemy import inspect, select

from app.chat.enums import ChatMessageRole
from app.chat.models import ChatMessage
from app.core.config import get_settings
from app.core.request_id import REQUEST_ID_HEADER
from app.documents.alignment import AlignmentIndexService
from app.documents.artifact_repository import set_artifact_source_hashes
from app.documents.enums import DocumentStatus
from app.documents.models import (
    Document,
    DocumentAlignmentPage,
    DocumentArtifact,
    DocumentChatAnchor,
)
from app.documents.serialization import _anchor_pages_from_persisted_json
from app.documents.schemas import SelectionResolveRequest
from app.selection.geometry import StrictSelectionRect
from app.ingestion.models import ExtractionPipelineConfigRecord
from app.projects.models import Project, ProjectDocument
from app.projects.repository import ProjectsRepository
from app.statement_index.models import DocumentStatement, DocumentStatementLabel
from doc_processing.selection.alignment import (
    SELECTION_ALIGNMENT_SHARD_VERSION,
    SELECTION_ALIGNMENT_VERSION,
)
from tests.ocr_fixtures import canonical_ocr_payload


@pytest.mark.parametrize(
    "rect",
    [
        {"x0": 1, "y0": 0, "x1": 1, "y1": 10},
        {"x0": 0, "y0": 5, "x1": 10, "y1": 5},
        {"x0": True, "y0": 0, "x1": 10, "y1": 5},
    ],
)
async def test_selection_resolve_rejects_invalid_rectangles_at_request_boundary(
    client,
    rect: dict[str, object],
) -> None:
    response = await client.post(
        f"/api/v1/documents/{uuid4()}/selection/resolve",
        json={
            "pages": [{"page_index": 0, "rects": [rect]}],
            "text": "Selected text.",
        },
    )

    assert response.status_code == 422


@pytest.mark.parametrize(
    "page",
    [
        {"page_index": "0", "rects": [{"x0": 0, "y0": 0, "x1": 10, "y1": 5}]},
        {"page_index": 0.0, "rects": [{"x0": 0, "y0": 0, "x1": 10, "y1": 5}]},
        {"page_index": True, "rects": [{"x0": 0, "y0": 0, "x1": 10, "y1": 5}]},
        {"page_index": 0, "rects": [{"x0": "0", "y0": 0, "x1": 10, "y1": 5}]},
    ],
)
async def test_selection_resolve_rejects_coerced_numeric_values_at_request_boundary(
    client,
    page: dict[str, object],
) -> None:
    response = await client.post(
        f"/api/v1/documents/{uuid4()}/selection/resolve",
        json={"pages": [page], "text": "Selected text."},
    )

    assert response.status_code == 422


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_selection_resolve_schema_rejects_non_finite_rectangles(value: float) -> None:
    with pytest.raises(ValidationError):
        SelectionResolveRequest(
            pages=[
                {
                    "page_index": 0,
                    "rects": [{"x0": value, "y0": 0, "x1": 10, "y1": 5}],
                }
            ],
            text="Selected text.",
        )


def test_selection_resolve_schema_accepts_and_normalizes_reversed_rectangles() -> None:
    rect = StrictSelectionRect(x0=10, y0=5, x1=0, y1=1)

    assert rect.model_dump() == {"x0": 0.0, "y0": 1.0, "x1": 10.0, "y1": 5.0}


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_chat_anchor_persisted_read_drops_non_finite_rectangles(value: float) -> None:
    pages = _anchor_pages_from_persisted_json(
        [{"page_index": 0, "rects": [{"x0": value, "y0": 0, "x1": 10, "y1": 5}]}]
    )

    assert [page.model_dump() for page in pages] == [{"page_index": 0, "rects": []}]


def test_chat_anchor_persisted_read_drops_overflowing_rectangles() -> None:
    pages = _anchor_pages_from_persisted_json(
        [
            {
                "page_index": 0,
                "rects": [
                    {"x0": 10**400, "y0": 0, "x1": 10, "y1": 5},
                    {"x0": 2, "y0": 3, "x1": 4, "y1": 5},
                ],
            }
        ]
    )

    assert [page.model_dump() for page in pages] == [
        {
            "page_index": 0,
            "rects": [{"x0": 2.0, "y0": 3.0, "x1": 4.0, "y1": 5.0}],
        }
    ]


async def test_upload_persists_document_and_artifact(
    client,
    session_factory,
    pdf_bytes: bytes,
    captured_document_tasks,
) -> None:
    project = (await client.post("/api/v1/projects", json={"name": "Project A"})).json()

    response = await client.post(
        f"/api/v1/projects/{project['id']}/documents/upload",
        headers={REQUEST_ID_HEADER: "req_upload_parent"},
        files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
        data={
            "title": "Paper Title",
            "extraction_api_key": "test-key",
            "extraction_model": "openrouter/owl-alpha",
            "extraction_provider": "openrouter",
            "extraction_base_url": "https://openrouter.ai/api/v1",
            "extraction_chunk_limit": "10000",
        },
    )
    assert response.status_code == 201
    document = response.json()
    assert document["title"] == "Paper Title"
    assert document["status"] == "ocr_pending"
    assert project["id"] in document["project_ids"]
    assert len(captured_document_tasks.ocr_calls) == 1
    config_id = captured_document_tasks.ocr_calls[0].extraction_config_id
    assert captured_document_tasks.ocr_calls[0].parent_request_id == "req_upload_parent"
    assert captured_document_tasks.ocr_payloads() == [(document["id"], config_id)]
    await _assert_extraction_config_record(
        session_factory,
        config_id,
        document_id=document["id"],
        source="request",
        api_key="test-key",
        model="openrouter/owl-alpha",
        provider="openrouter",
        base_url="https://openrouter.ai/api/v1",
        chunk_limit=10000,
    )

    async with session_factory() as session:
        artifact = await session.scalar(
            select(DocumentArtifact).where(
                DocumentArtifact.document_id == UUID(document["id"])
            )
        )
        assert artifact is not None
        assert artifact.source_pdf == pdf_bytes
        assert artifact.annotated_pdf is None
        assert artifact.annotated_pdf_sha256 is None
        assert artifact.annotation_revision == 0


async def test_upload_uses_backend_extraction_env_when_frontend_settings_absent(
    client,
    session_factory,
    pdf_bytes: bytes,
    monkeypatch,
    captured_document_tasks,
) -> None:
    monkeypatch.setenv("APP_EXTRACTION_LLM_API_KEY", "env-key")
    monkeypatch.setenv("APP_EXTRACTION_LLM_MODEL", "env-model")
    monkeypatch.setenv("APP_EXTRACTION_LLM_PROVIDER", "openrouter")
    monkeypatch.setenv("APP_EXTRACTION_LLM_BASE_URL", "https://env.test/v1")
    get_settings.cache_clear()
    project = (await client.post("/api/v1/projects", json={"name": "Project A"})).json()

    try:
        response = await client.post(
            f"/api/v1/projects/{project['id']}/documents/upload",
            files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
        )
        assert response.status_code == 201
        document = response.json()
        assert len(captured_document_tasks.ocr_calls) == 1
        assert captured_document_tasks.ocr_calls[0].extraction_config_reference == {
            "kind": "environment"
        }
        async with session_factory() as session:
            record = await session.scalar(
                select(ExtractionPipelineConfigRecord).where(
                    ExtractionPipelineConfigRecord.document_id == UUID(document["id"])
                )
            )
        assert record is None
    finally:
        get_settings.cache_clear()


async def test_upload_with_env_backed_override_stores_no_api_key(
    client,
    session_factory,
    pdf_bytes: bytes,
    monkeypatch,
    captured_document_tasks,
) -> None:
    monkeypatch.setenv("APP_EXTRACTION_LLM_API_KEY", "env-key")
    monkeypatch.setenv("APP_EXTRACTION_LLM_MODEL", "env-model")
    monkeypatch.setenv("APP_EXTRACTION_LLM_PROVIDER", "openrouter")
    monkeypatch.setenv("APP_EXTRACTION_LLM_BASE_URL", "https://env.test/v1")
    get_settings.cache_clear()
    project = (await client.post("/api/v1/projects", json={"name": "Project A"})).json()

    try:
        response = await client.post(
            f"/api/v1/projects/{project['id']}/documents/upload",
            files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
            data={"extraction_chunk_limit": "12000"},
        )
        assert response.status_code == 201
        document = response.json()
        assert len(captured_document_tasks.ocr_calls) == 1
        config_id = captured_document_tasks.ocr_calls[0].extraction_config_id
        assert captured_document_tasks.ocr_payloads() == [(document["id"], config_id)]
        await _assert_extraction_config_record(
            session_factory,
            config_id,
            document_id=document["id"],
            source="environment",
            api_key=None,
            model="env-model",
            provider="openrouter",
            base_url="https://env.test/v1",
            chunk_limit=12000,
        )
    finally:
        get_settings.cache_clear()


async def test_project_document_listing_does_not_load_large_artifact_fields(
    session_factory,
) -> None:
    async with session_factory() as session:
        project = Project(name=f"Project {uuid4()}")
        document = Document(
            title="Large Artifact",
            original_filename="large.pdf",
            content_type="application/pdf",
            file_size=8,
            checksum_sha256="a" * 64,
            status=DocumentStatus.ocr_ready,
        )
        session.add_all([project, document])
        await session.flush()
        artifact = DocumentArtifact(
            document_id=document.id,
            source_pdf=b"%PDF-large",
            ocr_markdown="line 1\nline 2",
            ocr_blocks_json=canonical_ocr_payload("line 1"),
        )
        set_artifact_source_hashes(artifact)
        session.add_all(
            [
                artifact,
                ProjectDocument(project_id=project.id, document_id=document.id),
            ]
        )
        await session.commit()
        project_id = project.id

    async with session_factory() as session:
        documents = await ProjectsRepository(session).list_documents(project_id)

    assert len(documents) == 1
    artifact = documents[0].artifact
    assert artifact is not None
    unloaded = inspect(artifact).unloaded
    assert "ocr_markdown_sha256" not in unloaded
    assert {
        "source_pdf",
        "annotated_pdf",
        "ocr_markdown",
        "ocr_blocks_json",
    }.issubset(unloaded)


async def test_upload_without_extraction_settings_enqueues_ocr_only(
    client, pdf_bytes: bytes, captured_document_tasks
) -> None:
    project = (await client.post("/api/v1/projects", json={"name": "Project A"})).json()

    response = await client.post(
        f"/api/v1/projects/{project['id']}/documents/upload",
        files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
        data={
            "title": "Paper Title",
            "extraction_api_key": " ",
            "extraction_model": "",
            "extraction_base_url": "",
        },
    )
    assert response.status_code == 201
    document = response.json()
    assert document["status"] == "ocr_pending"
    assert captured_document_tasks.ocr_payloads() == [(document["id"], None)]


async def test_upload_extraction_settings_without_provider_defaults_openai(
    client,
    session_factory,
    pdf_bytes: bytes,
    captured_document_tasks,
) -> None:
    project = (await client.post("/api/v1/projects", json={"name": "Project A"})).json()

    response = await client.post(
        f"/api/v1/projects/{project['id']}/documents/upload",
        files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
        data={
            "extraction_api_key": "test-key",
            "extraction_model": "openrouter/owl-alpha",
            "extraction_base_url": "https://openrouter.ai/api/v1",
        },
    )

    assert response.status_code == 201
    document = response.json()
    assert len(captured_document_tasks.ocr_calls) == 1
    config_id = captured_document_tasks.ocr_calls[0].extraction_config_id
    assert captured_document_tasks.ocr_payloads() == [(document["id"], config_id)]
    await _assert_extraction_config_record(
        session_factory,
        config_id,
        document_id=document["id"],
        source="request",
        api_key="test-key",
        model="openrouter/owl-alpha",
        provider="openai",
        base_url="https://openrouter.ai/api/v1",
        chunk_limit=30000,
    )


async def test_upload_extraction_settings_with_blank_provider_defaults_openai(
    client,
    session_factory,
    pdf_bytes: bytes,
    captured_document_tasks,
) -> None:
    project = (await client.post("/api/v1/projects", json={"name": "Project A"})).json()

    response = await client.post(
        f"/api/v1/projects/{project['id']}/documents/upload",
        files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
        data={
            "extraction_api_key": "test-key",
            "extraction_model": "openrouter/owl-alpha",
            "extraction_provider": "",
            "extraction_base_url": "https://openrouter.ai/api/v1",
        },
    )

    assert response.status_code == 201
    document = response.json()
    assert len(captured_document_tasks.ocr_calls) == 1
    config_id = captured_document_tasks.ocr_calls[0].extraction_config_id
    assert captured_document_tasks.ocr_payloads() == [(document["id"], config_id)]
    await _assert_extraction_config_record(
        session_factory,
        config_id,
        document_id=document["id"],
        source="request",
        api_key="test-key",
        model="openrouter/owl-alpha",
        provider="openai",
        base_url="https://openrouter.ai/api/v1",
        chunk_limit=30000,
    )


async def test_upload_with_partial_extraction_settings_returns_422(
    client, pdf_bytes: bytes, captured_document_tasks
) -> None:
    project = (await client.post("/api/v1/projects", json={"name": "Project A"})).json()

    response = await client.post(
        f"/api/v1/projects/{project['id']}/documents/upload",
        files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
        data={
            "extraction_api_key": "test-key",
            "extraction_model": "test-model",
            "extraction_base_url": "",
            "extraction_chunk_limit": "10000",
        },
    )
    assert response.status_code == 422
    assert "base_url" in response.text
    assert captured_document_tasks.ocr_calls == []


async def test_upload_reports_enqueue_failure_after_saving_document(
    client,
    session_factory,
    pdf_bytes: bytes,
    captured_document_tasks,
) -> None:
    captured_document_tasks.fail_ocr_with(ConnectionError("Redis is unavailable."))
    project = (await client.post("/api/v1/projects", json={"name": "Project A"})).json()

    response = await client.post(
        f"/api/v1/projects/{project['id']}/documents/upload",
        files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
    )
    assert response.status_code == 201
    uploaded_document = response.json()
    assert uploaded_document["status"] == "failed"
    assert project["id"] in uploaded_document["project_ids"]

    async with session_factory() as session:
        document = await session.scalar(
            select(Document).where(Document.original_filename == "paper.pdf")
        )
        assert document is not None
        assert document.status == DocumentStatus.failed
        artifact = await session.scalar(
            select(DocumentArtifact).where(DocumentArtifact.document_id == document.id)
        )
        assert artifact is not None
        assert artifact.source_pdf == pdf_bytes


async def test_upload_ocr_enqueue_failure_deletes_new_extraction_config(
    client,
    session_factory,
    pdf_bytes: bytes,
    captured_document_tasks,
) -> None:
    captured_document_tasks.fail_ocr_with(ConnectionError("Redis is unavailable."))
    project = (await client.post("/api/v1/projects", json={"name": "Project A"})).json()

    response = await client.post(
        f"/api/v1/projects/{project['id']}/documents/upload",
        files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
        data={
            "extraction_api_key": "test-key",
            "extraction_model": "openrouter/owl-alpha",
            "extraction_provider": "openrouter",
            "extraction_base_url": "https://openrouter.ai/api/v1",
        },
    )

    assert response.status_code == 201
    document = response.json()
    assert document["status"] == "failed"
    async with session_factory() as session:
        record = await session.scalar(
            select(ExtractionPipelineConfigRecord).where(
                ExtractionPipelineConfigRecord.document_id == UUID(document["id"])
            )
        )
    assert record is None


async def test_retry_document_ocr_reports_enqueue_failure(
    client,
    session_factory,
    pdf_bytes: bytes,
    captured_document_tasks,
) -> None:
    project = (await client.post("/api/v1/projects", json={"name": "Project A"})).json()

    upload = await client.post(
        f"/api/v1/projects/{project['id']}/documents/upload",
        files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
    )
    assert upload.status_code == 201
    document = upload.json()
    captured_document_tasks.clear()
    captured_document_tasks.fail_ocr_with(ConnectionError("Redis is unavailable."))

    response = await client.post(f"/api/v1/documents/{document['id']}/ocr/retry")
    assert response.status_code == 503
    error = response.json()["error"]
    assert error["code"] == "ocr_enqueue_unavailable"
    assert error["message"] == "OCR could not be queued. Try again later."
    assert error["details"] == {"document_id": document["id"]}
    assert "Redis" not in response.text

    async with session_factory() as session:
        stored = await session.get(Document, UUID(document["id"]))
        assert stored is not None
        assert stored.status == DocumentStatus.failed


async def test_retry_document_ocr_requeues_failed_document(
    client,
    session_factory,
    pdf_bytes: bytes,
    captured_document_tasks,
) -> None:
    project = (await client.post("/api/v1/projects", json={"name": "Project A"})).json()

    upload = await client.post(
        f"/api/v1/projects/{project['id']}/documents/upload",
        files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
    )
    assert upload.status_code == 201
    document = upload.json()
    captured_document_tasks.clear()

    async with session_factory() as session:
        stored = await session.get(Document, UUID(document["id"]))
        assert stored is not None
        stored.status = DocumentStatus.failed
        await session.commit()

    extraction_config = {
        "api_key": "retry-key",
        "model": "openrouter/owl-alpha",
        "provider": "openrouter",
        "base_url": "https://openrouter.ai/api/v1",
        "chunk_limit": 10000,
    }
    response = await client.post(
        f"/api/v1/documents/{document['id']}/ocr/retry",
        headers={REQUEST_ID_HEADER: "req_retry_parent"},
        json=extraction_config,
    )
    assert response.status_code == 200
    assert response.json()["status"] == "ocr_pending"
    assert len(captured_document_tasks.ocr_calls) == 1
    config_id = captured_document_tasks.ocr_calls[0].extraction_config_id
    assert captured_document_tasks.ocr_calls[0].parent_request_id == "req_retry_parent"
    assert captured_document_tasks.ocr_payloads() == [(document["id"], config_id)]
    await _assert_extraction_config_record(
        session_factory,
        config_id,
        document_id=document["id"],
        source="request",
        api_key="retry-key",
        model=extraction_config["model"],
        provider=extraction_config["provider"],
        base_url=extraction_config["base_url"],
        chunk_limit=extraction_config["chunk_limit"],
    )


async def test_resume_document_statements_enqueues_without_ocr(
    client,
    session_factory,
    pdf_bytes: bytes,
    captured_document_tasks,
) -> None:
    project = (await client.post("/api/v1/projects", json={"name": "Project A"})).json()

    upload = await client.post(
        f"/api/v1/projects/{project['id']}/documents/upload",
        files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
    )
    assert upload.status_code == 201
    document = upload.json()
    captured_document_tasks.clear()

    async with session_factory() as session:
        stored = await session.get(Document, UUID(document["id"]))
        assert stored is not None
        artifact = await session.get(DocumentArtifact, UUID(document["id"]))
        assert artifact is not None
        stored.status = DocumentStatus.statement_failed
        artifact.ocr_markdown = "# OCR\n\nStatement text."
        artifact.ocr_blocks_json = canonical_ocr_payload("Statement text.", index=1)
        await session.commit()

    extraction_config = {
        "api_key": "resume-key",
        "model": "openrouter/owl-alpha",
        "provider": "openrouter",
        "base_url": "https://openrouter.ai/api/v1",
        "chunk_limit": 10000,
    }
    response = await client.post(
        f"/api/v1/documents/{document['id']}/statements/resume",
        headers={REQUEST_ID_HEADER: "req_statement_parent"},
        json=extraction_config,
    )

    assert response.status_code == 200
    assert response.json()["status"] == "statements_pending"
    assert captured_document_tasks.ocr_calls == []
    assert len(captured_document_tasks.statement_calls) == 1
    config_id = captured_document_tasks.statement_calls[0].extraction_config_id
    assert (
        captured_document_tasks.statement_calls[0].parent_request_id
        == "req_statement_parent"
    )
    assert captured_document_tasks.statement_payloads() == [
        (document["id"], config_id, False)
    ]
    await _assert_extraction_config_record(
        session_factory,
        config_id,
        document_id=document["id"],
        source="request",
        api_key="resume-key",
        model=extraction_config["model"],
        provider=extraction_config["provider"],
        base_url=extraction_config["base_url"],
        chunk_limit=extraction_config["chunk_limit"],
    )


async def test_resume_document_statements_rejects_whitespace_only_ocr_markdown(
    client,
    session_factory,
    pdf_bytes: bytes,
    captured_document_tasks,
) -> None:
    project = (await client.post("/api/v1/projects", json={"name": "Project A"})).json()

    upload = await client.post(
        f"/api/v1/projects/{project['id']}/documents/upload",
        files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
    )
    assert upload.status_code == 201
    document = upload.json()
    captured_document_tasks.clear()

    async with session_factory() as session:
        stored = await session.get(Document, UUID(document["id"]))
        assert stored is not None
        artifact = await session.get(DocumentArtifact, UUID(document["id"]))
        assert artifact is not None
        stored.status = DocumentStatus.statement_failed
        artifact.ocr_markdown = " \n\t"
        artifact.ocr_blocks_json = []
        await session.commit()

    response = await client.post(
        f"/api/v1/documents/{document['id']}/statements/resume",
        json={
            "api_key": "resume-key",
            "model": "openrouter/owl-alpha",
            "provider": "openrouter",
            "base_url": "https://openrouter.ai/api/v1",
            "chunk_limit": 10000,
        },
    )

    assert response.status_code == 409
    assert response.json()["error"]["code"] == "document_ocr_not_ready"
    assert captured_document_tasks.statement_calls == []
    async with session_factory() as session:
        stored = await session.get(Document, UUID(document["id"]))
        assert stored is not None
        assert stored.status == DocumentStatus.statement_failed


async def test_resume_document_statements_reports_enqueue_failure(
    client,
    session_factory,
    pdf_bytes: bytes,
    captured_document_tasks,
) -> None:
    project = (await client.post("/api/v1/projects", json={"name": "Project A"})).json()

    upload = await client.post(
        f"/api/v1/projects/{project['id']}/documents/upload",
        files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
    )
    assert upload.status_code == 201
    document = upload.json()
    captured_document_tasks.clear()

    async with session_factory() as session:
        stored = await session.get(Document, UUID(document["id"]))
        assert stored is not None
        artifact = await session.get(DocumentArtifact, UUID(document["id"]))
        assert artifact is not None
        stored.status = DocumentStatus.statement_failed
        artifact.ocr_markdown = "# OCR\n\nStatement text."
        artifact.ocr_blocks_json = canonical_ocr_payload("Statement text.", index=1)
        await session.commit()

    captured_document_tasks.fail_statements_with(
        ConnectionError("Redis is unavailable.")
    )

    response = await client.post(
        f"/api/v1/documents/{document['id']}/statements/resume",
        json={
            "api_key": "resume-key",
            "model": "openrouter/owl-alpha",
            "provider": "openrouter",
            "base_url": "https://openrouter.ai/api/v1",
            "chunk_limit": 10000,
        },
    )

    assert response.status_code == 503
    error = response.json()["error"]
    assert error["code"] == "statement_extraction_enqueue_unavailable"
    assert error["details"] == {"document_id": document["id"]}
    async with session_factory() as session:
        stored = await session.get(Document, UUID(document["id"]))
        assert stored is not None
        assert stored.status == DocumentStatus.statement_failed
        record = await session.scalar(
            select(ExtractionPipelineConfigRecord).where(
                ExtractionPipelineConfigRecord.document_id == UUID(document["id"])
            )
        )
        assert record is None


async def test_resume_document_statements_is_idempotent_when_already_pending(
    client,
    session_factory,
    pdf_bytes: bytes,
    captured_document_tasks,
) -> None:
    project = (await client.post("/api/v1/projects", json={"name": "Project A"})).json()

    upload = await client.post(
        f"/api/v1/projects/{project['id']}/documents/upload",
        files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
    )
    assert upload.status_code == 201
    document = upload.json()
    captured_document_tasks.clear()

    async with session_factory() as session:
        stored = await session.get(Document, UUID(document["id"]))
        assert stored is not None
        artifact = await session.get(DocumentArtifact, UUID(document["id"]))
        assert artifact is not None
        stored.status = DocumentStatus.statements_pending
        artifact.ocr_markdown = "# OCR\n\nStatement text."
        artifact.ocr_blocks_json = canonical_ocr_payload("Statement text.", index=1)
        await session.commit()

    response = await client.post(
        f"/api/v1/documents/{document['id']}/statements/resume",
        json={
            "api_key": "resume-key",
            "model": "openrouter/owl-alpha",
            "provider": "openrouter",
            "base_url": "https://openrouter.ai/api/v1",
            "chunk_limit": 10000,
        },
    )

    assert response.status_code == 200
    assert response.json()["status"] == "statements_pending"
    assert captured_document_tasks.statement_calls == []


async def test_resume_document_statements_rejects_non_resumable_status(
    client,
    session_factory,
    pdf_bytes: bytes,
    captured_document_tasks,
) -> None:
    project = (await client.post("/api/v1/projects", json={"name": "Project A"})).json()

    upload = await client.post(
        f"/api/v1/projects/{project['id']}/documents/upload",
        files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
    )
    assert upload.status_code == 201
    document = upload.json()
    captured_document_tasks.clear()

    async with session_factory() as session:
        stored = await session.get(Document, UUID(document["id"]))
        assert stored is not None
        artifact = await session.get(DocumentArtifact, UUID(document["id"]))
        assert artifact is not None
        stored.status = DocumentStatus.indexed
        artifact.ocr_markdown = "# OCR\n\nStatement text."
        artifact.ocr_blocks_json = canonical_ocr_payload("Statement text.", index=1)
        await session.commit()

    response = await client.post(
        f"/api/v1/documents/{document['id']}/statements/resume",
        json={
            "api_key": "resume-key",
            "model": "openrouter/owl-alpha",
            "provider": "openrouter",
            "base_url": "https://openrouter.ai/api/v1",
            "chunk_limit": 10000,
        },
    )

    assert response.status_code == 409
    assert response.json()["error"]["code"] == (
        "document_statement_extraction_not_resumable"
    )
    assert captured_document_tasks.statement_calls == []


async def test_resume_document_statements_passes_force_refresh(
    client,
    session_factory,
    pdf_bytes: bytes,
    captured_document_tasks,
) -> None:
    project = (await client.post("/api/v1/projects", json={"name": "Project A"})).json()

    upload = await client.post(
        f"/api/v1/projects/{project['id']}/documents/upload",
        files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
    )
    assert upload.status_code == 201
    document = upload.json()
    captured_document_tasks.clear()

    async with session_factory() as session:
        stored = await session.get(Document, UUID(document["id"]))
        assert stored is not None
        artifact = await session.get(DocumentArtifact, UUID(document["id"]))
        assert artifact is not None
        stored.status = DocumentStatus.statement_failed
        artifact.ocr_markdown = "# OCR\n\nStatement text."
        artifact.ocr_blocks_json = canonical_ocr_payload("Statement text.", index=1)
        await session.commit()

    extraction_config = {
        "api_key": "resume-key",
        "model": "openrouter/owl-alpha",
        "provider": "openrouter",
        "base_url": "https://openrouter.ai/api/v1",
        "chunk_limit": 10000,
    }
    response = await client.post(
        f"/api/v1/documents/{document['id']}/statements/resume",
        params={"force_refresh": "true"},
        json=extraction_config,
    )

    assert response.status_code == 200
    assert len(captured_document_tasks.statement_calls) == 1
    config_id = captured_document_tasks.statement_calls[0].extraction_config_id
    assert captured_document_tasks.statement_payloads() == [
        (document["id"], config_id, True)
    ]
    await _assert_extraction_config_record(
        session_factory,
        config_id,
        document_id=document["id"],
        source="request",
        api_key="resume-key",
        model=extraction_config["model"],
        provider=extraction_config["provider"],
        base_url=extraction_config["base_url"],
        chunk_limit=extraction_config["chunk_limit"],
    )


async def test_retry_document_ocr_uses_backend_extraction_env_when_body_absent(
    client,
    session_factory,
    pdf_bytes: bytes,
    monkeypatch,
    captured_document_tasks,
) -> None:
    monkeypatch.setenv("APP_EXTRACTION_LLM_API_KEY", "env-key")
    monkeypatch.setenv("APP_EXTRACTION_LLM_MODEL", "env-model")
    monkeypatch.setenv("APP_EXTRACTION_LLM_PROVIDER", "openrouter")
    monkeypatch.setenv("APP_EXTRACTION_LLM_BASE_URL", "https://env.test/v1")
    get_settings.cache_clear()
    project = (await client.post("/api/v1/projects", json={"name": "Project A"})).json()

    try:
        upload = await client.post(
            f"/api/v1/projects/{project['id']}/documents/upload",
            files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
        )
        assert upload.status_code == 201
        document = upload.json()
        captured_document_tasks.clear()

        async with session_factory() as session:
            stored = await session.get(Document, UUID(document["id"]))
            assert stored is not None
            stored.status = DocumentStatus.failed
            await session.commit()

        response = await client.post(f"/api/v1/documents/{document['id']}/ocr/retry")

        assert response.status_code == 200
        assert len(captured_document_tasks.ocr_calls) == 1
        assert captured_document_tasks.ocr_calls[0].extraction_config_reference == {
            "kind": "environment"
        }
        async with session_factory() as session:
            record = await session.scalar(
                select(ExtractionPipelineConfigRecord).where(
                    ExtractionPipelineConfigRecord.document_id == UUID(document["id"])
                )
            )
        assert record is None
    finally:
        get_settings.cache_clear()


async def test_retry_document_ocr_with_partial_extraction_settings_returns_422(
    client,
    session_factory,
    pdf_bytes: bytes,
    captured_document_tasks,
) -> None:
    project = (await client.post("/api/v1/projects", json={"name": "Project A"})).json()

    upload = await client.post(
        f"/api/v1/projects/{project['id']}/documents/upload",
        files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
    )
    assert upload.status_code == 201
    document = upload.json()
    captured_document_tasks.clear()

    async with session_factory() as session:
        stored = await session.get(Document, UUID(document["id"]))
        assert stored is not None
        stored.status = DocumentStatus.failed
        await session.commit()

    response = await client.post(
        f"/api/v1/documents/{document['id']}/ocr/retry",
        json={
            "api_key": "retry-key",
            "model": "openrouter/owl-alpha",
        },
    )
    assert response.status_code == 422
    assert "base_url" in response.text
    assert captured_document_tasks.ocr_calls == []


async def test_retry_document_ocr_enqueues_off_event_loop_thread(
    client,
    session_factory,
    pdf_bytes: bytes,
    captured_document_tasks,
) -> None:
    event_loop_thread_id = threading.get_ident()
    project = (await client.post("/api/v1/projects", json={"name": "Project A"})).json()

    upload = await client.post(
        f"/api/v1/projects/{project['id']}/documents/upload",
        files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
    )
    assert upload.status_code == 201
    document = upload.json()
    captured_document_tasks.clear()

    async with session_factory() as session:
        stored = await session.get(Document, UUID(document["id"]))
        assert stored is not None
        stored.status = DocumentStatus.failed
        await session.commit()

    response = await client.post(f"/api/v1/documents/{document['id']}/ocr/retry")
    assert response.status_code == 200
    assert response.json()["status"] == "ocr_pending"
    assert [call.document_id for call in captured_document_tasks.ocr_calls] == [
        document["id"]
    ]
    assert all(
        call.thread_id != event_loop_thread_id
        for call in captured_document_tasks.ocr_calls
    )


async def test_retry_document_ocr_returns_404_when_pdf_is_missing(
    client,
    session_factory,
) -> None:
    async with session_factory() as session:
        document = Document(
            title="Broken Document",
            original_filename="broken.pdf",
            content_type="application/pdf",
            file_size=0,
            checksum_sha256="0" * 64,
            status=DocumentStatus.failed,
        )
        session.add(document)
        await session.commit()
        await session.refresh(document)
        document_id = document.id

    response = await client.post(f"/api/v1/documents/{document_id}/ocr/retry")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "document_pdf_not_found"


async def test_retry_document_ocr_returns_404_when_document_is_missing(client) -> None:
    response = await client.post(f"/api/v1/documents/{uuid4()}/ocr/retry")

    assert response.status_code == 404
    assert response.json()["error"]["code"] == "document_not_found"


async def test_list_document_statement_catalog_returns_lightweight_items(
    client,
    session_factory,
) -> None:
    async with session_factory() as session:
        document = Document(
            title="Statement Document",
            original_filename="statements.pdf",
            content_type="application/pdf",
            file_size=8,
            checksum_sha256="1" * 64,
            status=DocumentStatus.statements_ready,
        )
        session.add(document)
        await session.flush()
        statement = DocumentStatement(
            document_id=document.id,
            statement_index=4,
            statement_type="Theorem",
            author_label="4.5",
            system_number="T4.5",
            statement_text="Theorem 4.5. A useful result.",
            markdown_start_line=12,
            markdown_end_line=14,
            page_indices_json=[2],
            pdf_regions_json=[
                {
                    "page_index": 2,
                    "page_number": 3,
                    "bbox_2d": [1, 2, 3, 4],
                    "source": "statement_highlight",
                }
            ],
            line_regions_json=[
                {
                    "page_index": 2,
                    "page_number": 3,
                    "bbox_2d": [2, 3, 4, 5],
                    "source": "alignment",
                }
            ],
        )
        session.add(statement)
        await session.flush()
        session.add(
            DocumentStatementLabel(
                document_statement_id=statement.id,
                document_id=document.id,
                label_kind="latex",
                normalized_type="theorem",
                normalized_label="thm:main",
            )
        )
        await session.commit()
        document_id = document.id

    response = await client.get(f"/api/v1/documents/{document_id}/statement-catalog")

    assert response.status_code == 200
    payload = response.json()
    assert payload == [
        {
            "document_id": str(document_id),
            "document_title": "Statement Document",
            "statement_index": 4,
            "name": "Theorem 4.5",
            "statement_type": "Theorem",
            "author_label": "4.5",
            "system_number": "T4.5",
            "aliases": ["Theorem 4.5", "4.5", "T4.5", "thm:main"],
        }
    ]
    assert {
        "statement_text",
        "proof_text",
        "references",
        "used_by",
        "page_indices",
        "markdown_start_line",
        "markdown_end_line",
        "snippet",
        "line_regions",
        "pdf_regions",
    }.isdisjoint(payload[0])


async def test_list_document_statement_catalog_returns_empty_list_without_index(
    client,
    session_factory,
) -> None:
    async with session_factory() as session:
        document = Document(
            title="No Statements",
            original_filename="empty.pdf",
            content_type="application/pdf",
            file_size=8,
            checksum_sha256="2" * 64,
            status=DocumentStatus.ocr_ready,
        )
        session.add(document)
        await session.commit()
        document_id = document.id

    response = await client.get(f"/api/v1/documents/{document_id}/statement-catalog")

    assert response.status_code == 200
    assert response.json() == []


async def test_list_document_statement_catalog_returns_404_for_missing_document(
    client,
) -> None:
    missing_document_id = uuid4()

    response = await client.get(
        f"/api/v1/documents/{missing_document_id}/statement-catalog"
    )

    assert response.status_code == 404
    assert response.json()["error"]["code"] == "document_not_found"


async def test_get_document_statement_detail_returns_rich_context(
    client,
    session_factory,
) -> None:
    async with session_factory() as session:
        document = Document(
            title="Statement Detail",
            original_filename="detail.pdf",
            content_type="application/pdf",
            file_size=8,
            checksum_sha256="4" * 64,
            status=DocumentStatus.statements_ready,
        )
        session.add(document)
        await session.flush()
        session.add_all(
            [
                DocumentStatement(
                    document_id=document.id,
                    statement_index=3,
                    statement_type="Lemma",
                    author_label="4.4",
                    statement_text="Lemma 4.4. Supporting result.",
                ),
                DocumentStatement(
                    document_id=document.id,
                    statement_index=4,
                    statement_type="Theorem",
                    author_label="4.5",
                    system_number="T4.5",
                    statement_text="Theorem 4.5. A useful result.",
                    proof_text="Proof of Theorem 4.5.",
                    markdown_start_line=12,
                    markdown_end_line=14,
                    page_indices_json=[2],
                    pdf_regions_json=[
                        {
                            "page_index": 2,
                            "page_number": 3,
                            "bbox_2d": [1, 2, 3, 4],
                            "source": "statement_highlight",
                        }
                    ],
                    line_regions_json=[
                        {
                            "page_index": 2,
                            "page_number": 3,
                            "bbox_2d": [2, 3, 4, 5],
                            "source": "alignment",
                        }
                    ],
                    proof_markdown_start_line=15,
                    proof_markdown_end_line=18,
                    proof_page_indices_json=[3],
                    proof_pdf_regions_json=[
                        {
                            "page_index": 3,
                            "page_number": 4,
                            "bbox_2d": [5, 6, 7, 8],
                            "source": "statement_highlight",
                        }
                    ],
                    proof_line_regions_json=[
                        {
                            "page_index": 3,
                            "page_number": 4,
                            "bbox_2d": [6, 7, 8, 9],
                            "source": "alignment",
                        }
                    ],
                    references=[3],
                    used_by=[5],
                ),
                DocumentStatement(
                    document_id=document.id,
                    statement_index=5,
                    statement_type="Corollary",
                    author_label="4.6",
                    statement_text="Corollary 4.6. Uses theorem.",
                ),
            ]
        )
        await session.commit()
        document_id = document.id

    response = await client.get(f"/api/v1/documents/{document_id}/statements/4")

    assert response.status_code == 200
    payload = response.json()
    assert payload["document_id"] == str(document_id)
    assert payload["document_title"] == "Statement Detail"
    assert payload["statement_index"] == 4
    assert payload["name"] == "Theorem 4.5"
    assert payload["aliases"] == ["Theorem 4.5", "4.5", "T4.5"]
    assert payload["statement_text"] == "Theorem 4.5. A useful result."
    assert payload["proof_text"] == "Proof of Theorem 4.5."
    assert payload["references"] == [3]
    assert payload["used_by"] == [5]
    assert payload["page_indices"] == [2]
    assert payload["pdf_regions"] == [
        {"page_index": 2, "bbox_2d": [1.0, 2.0, 3.0, 4.0]}
    ]
    assert payload["line_regions"] == [
        {"page_index": 2, "bbox_2d": [2.0, 3.0, 4.0, 5.0]}
    ]
    assert payload["markdown_start_line"] == 12
    assert payload["markdown_end_line"] == 14
    assert payload["proof_page_indices"] == [3]
    assert payload["proof_pdf_regions"] == [
        {"page_index": 3, "bbox_2d": [5.0, 6.0, 7.0, 8.0]}
    ]
    assert payload["proof_line_regions"] == [
        {"page_index": 3, "bbox_2d": [6.0, 7.0, 8.0, 9.0]}
    ]
    assert payload["proof_markdown_start_line"] == 15
    assert payload["proof_markdown_end_line"] == 18


async def test_get_document_statement_detail_returns_404_for_missing_statement(
    client,
    session_factory,
) -> None:
    async with session_factory() as session:
        document = Document(
            title="No Detail",
            original_filename="missing-detail.pdf",
            content_type="application/pdf",
            file_size=8,
            checksum_sha256="5" * 64,
            status=DocumentStatus.statements_ready,
        )
        session.add(document)
        await session.commit()
        document_id = document.id

    response = await client.get(f"/api/v1/documents/{document_id}/statements/99")

    assert response.status_code == 404
    assert response.json()["error"]["code"] == "document_statement_not_found"


async def test_link_existing_document_into_new_project(
    client, pdf_bytes: bytes
) -> None:
    first_project = (await client.post("/api/v1/projects", json={"name": "P1"})).json()
    second_project = (await client.post("/api/v1/projects", json={"name": "P2"})).json()

    upload = await client.post(
        f"/api/v1/projects/{first_project['id']}/documents/upload",
        files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
    )
    document = upload.json()

    link_response = await client.post(
        f"/api/v1/projects/{second_project['id']}/documents/link-existing",
        json={"document_ids": [document["id"]]},
    )
    assert link_response.status_code == 200
    assert link_response.json()[0]["id"] == document["id"]

    second_project_docs = await client.get(
        f"/api/v1/projects/{second_project['id']}/documents"
    )
    assert second_project_docs.status_code == 200
    assert [item["id"] for item in second_project_docs.json()] == [document["id"]]


async def test_link_existing_documents_service_does_not_commit_caller_session(
    session_factory,
) -> None:
    from app.ingestion.ingest import DocumentIngestService

    async with session_factory() as session:
        project = Project(name=f"Project {uuid4()}")
        document = Document(
            title="Uncommitted Link",
            original_filename="uncommitted.pdf",
            content_type="application/pdf",
            file_size=8,
            checksum_sha256="9" * 64,
            status=DocumentStatus.uploaded,
        )
        session.add_all([project, document])
        await session.commit()
        project_id = project.id
        document_id = document.id

    async with session_factory() as session:
        await DocumentIngestService(session).link_existing_documents(
            project_id=project_id,
            document_ids=[document_id],
        )
        await session.rollback()

    async with session_factory() as session:
        link = await session.get(
            ProjectDocument,
            {"project_id": project_id, "document_id": document_id},
        )

    assert link is None


async def test_project_document_listing_includes_processing_progress(
    client,
    session_factory,
) -> None:
    async with session_factory() as session:
        project = Project(name=f"Project {uuid4()}")
        document = Document(
            title="Processing Document",
            original_filename="processing.pdf",
            content_type="application/pdf",
            file_size=8,
            checksum_sha256="1" * 64,
            status=DocumentStatus.statements_pending,
            processing_progress_json={
                "phase": "statement_extraction",
                "completed": 5,
                "total": 15,
                "unit": "parts",
                "message": None,
            },
        )
        session.add_all([project, document])
        await session.flush()
        session.add(ProjectDocument(project_id=project.id, document_id=document.id))
        await session.commit()
        project_id = project.id
        document_id = document.id

    response = await client.get(f"/api/v1/projects/{project_id}/documents")

    assert response.status_code == 200
    payload = response.json()
    assert payload[0]["id"] == str(document_id)
    assert payload[0]["processing_progress"] == {
        "phase": "statement_extraction",
        "completed": 5,
        "total": 15,
        "unit": "parts",
        "message": None,
    }


async def test_remove_project_document_unlinks_only_from_target_project(
    client, pdf_bytes: bytes
) -> None:
    first_project = (await client.post("/api/v1/projects", json={"name": "P1"})).json()
    second_project = (await client.post("/api/v1/projects", json={"name": "P2"})).json()

    upload = await client.post(
        f"/api/v1/projects/{first_project['id']}/documents/upload",
        files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
    )
    document = upload.json()

    link_response = await client.post(
        f"/api/v1/projects/{second_project['id']}/documents/link-existing",
        json={"document_ids": [document["id"]]},
    )
    assert link_response.status_code == 200

    remove_response = await client.delete(
        f"/api/v1/projects/{first_project['id']}/documents/{document['id']}"
    )
    assert remove_response.status_code == 204

    first_project_docs = await client.get(
        f"/api/v1/projects/{first_project['id']}/documents"
    )
    assert first_project_docs.status_code == 200
    assert first_project_docs.json() == []

    second_project_docs = await client.get(
        f"/api/v1/projects/{second_project['id']}/documents"
    )
    assert second_project_docs.status_code == 200
    assert [item["id"] for item in second_project_docs.json()] == [document["id"]]


async def test_document_chat_anchor_create_list_delete_validates_scope(
    client,
    session_factory,
    pdf_bytes: bytes,
) -> None:
    first_project = (await client.post("/api/v1/projects", json={"name": "P1"})).json()
    second_project = (await client.post("/api/v1/projects", json={"name": "P2"})).json()

    upload = await client.post(
        f"/api/v1/projects/{first_project['id']}/documents/upload",
        files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
    )
    document = upload.json()
    thread = (
        await client.post(
            f"/api/v1/projects/{first_project['id']}/chat/threads",
            json={"title": "First project chat"},
        )
    ).json()
    other_thread = (
        await client.post(
            f"/api/v1/projects/{second_project['id']}/chat/threads",
            json={"title": "Second project chat"},
        )
    ).json()
    message_id = uuid4()
    async with session_factory() as session:
        session.add(
            ChatMessage(
                id=message_id,
                thread_id=UUID(thread["id"]),
                role=ChatMessageRole.human,
                content="Explain this",
            )
        )
        await session.commit()

    body = {
        "thread_id": thread["id"],
        "message_id": str(message_id),
        "selected_text": "selected integral",
        "pages": [
            {
                "page_index": 0,
                "rects": [{"x0": 1, "y0": 2, "x1": 3, "y1": 4}],
            }
        ],
        "source_offsets": {"start": 10, "end": 20},
        "sentence_indices": [2, 3],
    }
    create = await client.post(
        f"/api/v1/documents/{document['id']}/chat-anchors",
        json=body,
    )
    assert create.status_code == 201
    anchor = create.json()
    assert "project_id" not in anchor
    assert anchor["document_id"] == document["id"]
    assert anchor["thread_id"] == thread["id"]
    assert anchor["message_id"] == str(message_id)
    assert anchor["selected_text"] == "selected integral"
    assert anchor["pages"] == body["pages"]
    assert anchor["source_offsets"] == {"start": 10, "end": 20}
    assert anchor["sentence_indices"] == [2, 3]

    listed = await client.get(f"/api/v1/documents/{document['id']}/chat-anchors")
    assert listed.status_code == 200
    assert [item["id"] for item in listed.json()] == [anchor["id"]]
    assert "project_id" not in listed.json()[0]

    link_response = await client.post(
        f"/api/v1/projects/{second_project['id']}/documents/link-existing",
        json={"document_ids": [document["id"]]},
    )
    assert link_response.status_code == 200

    listed_after_link = await client.get(
        f"/api/v1/documents/{document['id']}/chat-anchors"
    )
    assert listed_after_link.status_code == 200
    assert [item["id"] for item in listed_after_link.json()] == [anchor["id"]]

    wrong_thread = await client.post(
        f"/api/v1/documents/{document['id']}/chat-anchors",
        json={**body, "thread_id": str(uuid4()), "message_id": None},
    )
    assert wrong_thread.status_code == 422
    assert wrong_thread.json()["error"]["code"] == "chat_thread_not_found_for_anchor"

    wrong_message_thread = await client.post(
        f"/api/v1/documents/{document['id']}/chat-anchors",
        json={**body, "thread_id": other_thread["id"]},
    )
    assert wrong_message_thread.status_code == 422
    assert (
        wrong_message_thread.json()["error"]["code"] == "chat_message_thread_mismatch"
    )

    delete = await client.delete(
        f"/api/v1/documents/{document['id']}/chat-anchors/{anchor['id']}"
    )
    assert delete.status_code == 204
    listed_after_delete = await client.get(
        f"/api/v1/documents/{document['id']}/chat-anchors"
    )
    assert listed_after_delete.json() == []


async def test_document_chat_anchor_create_rejects_empty_rects(
    client,
    pdf_bytes: bytes,
) -> None:
    project = (await client.post("/api/v1/projects", json={"name": "P1"})).json()
    upload = await client.post(
        f"/api/v1/projects/{project['id']}/documents/upload",
        files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
    )
    document = upload.json()
    thread = (
        await client.post(
            f"/api/v1/projects/{project['id']}/chat/threads",
            json={"title": "First project chat"},
        )
    ).json()

    response = await client.post(
        f"/api/v1/documents/{document['id']}/chat-anchors",
        json={
            "thread_id": thread["id"],
            "selected_text": "selected integral",
            "pages": [{"page_index": 0, "rects": []}],
        },
    )

    assert response.status_code == 422


@pytest.mark.parametrize(
    "page",
    [
        {"page_index": "0", "rects": [{"x0": 0, "y0": 0, "x1": 10, "y1": 5}]},
        {"page_index": 0.0, "rects": [{"x0": 0, "y0": 0, "x1": 10, "y1": 5}]},
        {"page_index": True, "rects": [{"x0": 0, "y0": 0, "x1": 10, "y1": 5}]},
        {"page_index": 0, "rects": [{"x0": "0", "y0": 0, "x1": 10, "y1": 5}]},
        {"page_index": 0, "rects": [{"x0": True, "y0": 0, "x1": 10, "y1": 5}]},
    ],
)
async def test_document_chat_anchor_create_rejects_coerced_numeric_values(
    client,
    pdf_bytes: bytes,
    page: dict[str, object],
) -> None:
    project = (await client.post("/api/v1/projects", json={"name": "P1"})).json()
    upload = await client.post(
        f"/api/v1/projects/{project['id']}/documents/upload",
        files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
    )
    document = upload.json()
    thread = (
        await client.post(
            f"/api/v1/projects/{project['id']}/chat/threads",
            json={"title": "First project chat"},
        )
    ).json()

    response = await client.post(
        f"/api/v1/documents/{document['id']}/chat-anchors",
        json={
            "thread_id": thread["id"],
            "selected_text": "selected integral",
            "pages": [page],
        },
    )

    assert response.status_code == 422


async def test_document_chat_anchor_list_serializes_legacy_empty_pages_and_rects(
    client,
    session_factory,
    pdf_bytes: bytes,
) -> None:
    project = (await client.post("/api/v1/projects", json={"name": "P1"})).json()
    upload = await client.post(
        f"/api/v1/projects/{project['id']}/documents/upload",
        files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
    )
    document = upload.json()
    thread = (
        await client.post(
            f"/api/v1/projects/{project['id']}/chat/threads",
            json={"title": "First project chat"},
        )
    ).json()

    async with session_factory() as session:
        session.add_all(
            [
                DocumentChatAnchor(
                    document_id=UUID(document["id"]),
                    thread_id=UUID(thread["id"]),
                    selected_text="legacy empty pages",
                    pages_json=[],
                ),
                DocumentChatAnchor(
                    document_id=UUID(document["id"]),
                    thread_id=UUID(thread["id"]),
                    selected_text="legacy empty rects",
                    pages_json=[{"page_index": 0, "rects": []}],
                ),
            ]
        )
        await session.commit()

    listed = await client.get(f"/api/v1/documents/{document['id']}/chat-anchors")

    assert listed.status_code == 200
    anchors = {anchor["selected_text"]: anchor for anchor in listed.json()}
    assert anchors["legacy empty pages"]["pages"] == []
    assert anchors["legacy empty rects"]["pages"] == [{"page_index": 0, "rects": []}]


async def test_document_chat_anchor_list_drops_malformed_persisted_pages_and_rects(
    client,
    session_factory,
    pdf_bytes: bytes,
) -> None:
    project = (await client.post("/api/v1/projects", json={"name": "P1"})).json()
    upload = await client.post(
        f"/api/v1/projects/{project['id']}/documents/upload",
        files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
    )
    document = upload.json()
    thread = (
        await client.post(
            f"/api/v1/projects/{project['id']}/chat/threads",
            json={"title": "First project chat"},
        )
    ).json()

    async with session_factory() as session:
        session.add_all(
            [
                DocumentChatAnchor(
                    document_id=UUID(document["id"]),
                    thread_id=UUID(thread["id"]),
                    selected_text="non-list pages",
                    pages_json={"page_index": 0, "rects": []},
                ),
                DocumentChatAnchor(
                    document_id=UUID(document["id"]),
                    thread_id=UUID(thread["id"]),
                    selected_text="malformed pages",
                    pages_json=[
                        "not a page",
                        {"rects": []},
                        {"page_index": -1, "rects": []},
                        {"page_index": True, "rects": []},
                        {"page_index": "0", "rects": []},
                        {"page_index": 0.0, "rects": []},
                        {"page_index": 0},
                        {"page_index": 1, "rects": "not rects"},
                        {
                            "page_index": 2,
                            "rects": [{"x0": 1, "y0": 2, "x1": 3, "y1": 4}],
                        },
                    ],
                ),
                DocumentChatAnchor(
                    document_id=UUID(document["id"]),
                    thread_id=UUID(thread["id"]),
                    selected_text="malformed rects",
                    pages_json=[
                        {
                            "page_index": 0,
                            "rects": [
                                "not a rect",
                                {"x0": 0, "y0": 0, "x1": 10},
                                {"x0": True, "y0": 0, "x1": 10, "y1": 5},
                                {"x0": "0", "y0": 0, "x1": 10, "y1": 5},
                                {"x0": 0, "y0": 0, "x1": 0, "y1": 5},
                                {"x0": 10, "y0": 5, "x1": 0, "y1": 1},
                                {"x0": 2, "y0": 3, "x1": 4, "y1": 5},
                            ],
                        }
                    ],
                ),
            ]
        )
        await session.commit()

    listed = await client.get(f"/api/v1/documents/{document['id']}/chat-anchors")

    assert listed.status_code == 200
    anchors = {anchor["selected_text"]: anchor for anchor in listed.json()}
    assert anchors["non-list pages"]["pages"] == []
    assert anchors["malformed pages"]["pages"] == [
        {
            "page_index": 2,
            "rects": [{"x0": 1.0, "y0": 2.0, "x1": 3.0, "y1": 4.0}],
        }
    ]
    assert anchors["malformed rects"]["pages"] == [
        {
            "page_index": 0,
            "rects": [
                {"x0": 0.0, "y0": 1.0, "x1": 10.0, "y1": 5.0},
                {"x0": 2.0, "y0": 3.0, "x1": 4.0, "y1": 5.0},
            ],
        }
    ]


async def test_document_chat_anchor_delete_requires_matching_document(
    client,
    pdf_bytes: bytes,
) -> None:
    project = (await client.post("/api/v1/projects", json={"name": "P1"})).json()

    first_upload = await client.post(
        f"/api/v1/projects/{project['id']}/documents/upload",
        files={"file": ("paper-a.pdf", pdf_bytes, "application/pdf")},
    )
    first_document = first_upload.json()
    second_upload = await client.post(
        f"/api/v1/projects/{project['id']}/documents/upload",
        files={"file": ("paper-b.pdf", pdf_bytes, "application/pdf")},
    )
    second_document = second_upload.json()
    thread = (
        await client.post(
            f"/api/v1/projects/{project['id']}/chat/threads",
            json={"title": "Document chat"},
        )
    ).json()

    body = {
        "thread_id": thread["id"],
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
        f"/api/v1/documents/{first_document['id']}/chat-anchors",
        json=body,
    )
    assert create.status_code == 201
    anchor = create.json()

    wrong_document_delete = await client.delete(
        f"/api/v1/documents/{second_document['id']}/chat-anchors/{anchor['id']}"
    )
    assert wrong_document_delete.status_code == 404

    listed_after_failed_delete = await client.get(
        f"/api/v1/documents/{first_document['id']}/chat-anchors"
    )
    assert listed_after_failed_delete.status_code == 200
    assert [item["id"] for item in listed_after_failed_delete.json()] == [anchor["id"]]


async def test_get_document_pdf_returns_source_bytes(client, pdf_bytes: bytes) -> None:
    project = (await client.post("/api/v1/projects", json={"name": "Project A"})).json()

    upload = await client.post(
        f"/api/v1/projects/{project['id']}/documents/upload",
        files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
    )
    document = upload.json()

    response = await client.get(f"/api/v1/documents/{document['id']}/pdf")
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/pdf"
    assert "inline; filename=" in response.headers["content-disposition"]
    assert response.content == pdf_bytes


async def test_annotated_pdf_save_serves_display_copy_and_preserves_originals(
    client,
    session_factory,
    pdf_bytes: bytes,
) -> None:
    project = (await client.post("/api/v1/projects", json={"name": "Project A"})).json()
    annotated_pdf = b"%PDF-1.4 annotated display copy"

    upload = await client.post(
        f"/api/v1/projects/{project['id']}/documents/upload",
        files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
    )
    document = upload.json()
    document_id = UUID(document["id"])

    async with session_factory() as session:
        stored = await session.get(Document, document_id)
        artifact = await session.get(DocumentArtifact, document_id)
        assert stored is not None
        assert artifact is not None
        stored.status = DocumentStatus.ocr_ready
        artifact.ocr_markdown = "ocr"
        artifact.ocr_blocks_json = []
        artifact.rag_manifest_json = {"chunks": 1}
        await session.commit()

    save = await client.put(
        f"/api/v1/documents/{document['id']}/pdf/annotated",
        files={"file": ("paper-annotated.pdf", annotated_pdf, "application/pdf")},
    )
    assert save.status_code == 200
    assert save.json() == {
        "document_id": document["id"],
        "annotation_revision": 1,
        "annotated_pdf_sha256": hashlib.sha256(annotated_pdf).hexdigest(),
        "has_annotated_pdf": True,
    }

    display = await client.get(f"/api/v1/documents/{document['id']}/pdf")
    assert display.status_code == 200
    assert display.content == annotated_pdf

    original = await client.get(f"/api/v1/documents/{document['id']}/pdf/original")
    assert original.status_code == 200
    assert original.content == pdf_bytes

    async with session_factory() as session:
        stored = await session.get(Document, document_id)
        artifact = await session.get(DocumentArtifact, document_id)
        assert stored is not None
        assert artifact is not None
        assert stored.status == DocumentStatus.ocr_ready
        assert stored.checksum_sha256 == hashlib.sha256(pdf_bytes).hexdigest()
        assert artifact.source_pdf == pdf_bytes
        assert artifact.annotated_pdf == annotated_pdf
        assert artifact.ocr_markdown == "ocr"
        assert artifact.ocr_blocks_json == []
        assert artifact.rag_manifest_json == {"chunks": 1}

    reset = await client.delete(f"/api/v1/documents/{document['id']}/pdf/annotated")
    assert reset.status_code == 200
    assert reset.json()["annotation_revision"] == 2
    assert reset.json()["has_annotated_pdf"] is False

    fallback = await client.get(f"/api/v1/documents/{document['id']}/pdf")
    assert fallback.status_code == 200
    assert fallback.content == pdf_bytes


async def test_annotated_pdf_save_rejects_non_pdf(client, pdf_bytes: bytes) -> None:
    project = (await client.post("/api/v1/projects", json={"name": "Project A"})).json()

    upload = await client.post(
        f"/api/v1/projects/{project['id']}/documents/upload",
        files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
    )
    document = upload.json()

    response = await client.put(
        f"/api/v1/documents/{document['id']}/pdf/annotated",
        files={"file": ("paper.pdf", b"not a pdf", "application/pdf")},
    )
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_pdf_upload"

    unsupported = await client.put(
        f"/api/v1/documents/{document['id']}/pdf/annotated",
        files={"file": ("paper.txt", b"%PDF-1.4", "text/plain")},
    )
    assert unsupported.status_code == 415
    unsupported_error = unsupported.json()["error"]
    assert unsupported_error["code"] == "invalid_pdf_upload"
    assert unsupported_error["details"]["reason"] == "unsupported_media_type"


async def test_get_document_pdf_returns_404_when_artifact_is_missing(
    client,
    session_factory,
) -> None:
    async with session_factory() as session:
        document = Document(
            title="Broken Document",
            original_filename="broken.pdf",
            content_type="application/pdf",
            file_size=0,
            checksum_sha256="0" * 64,
            status=DocumentStatus.uploaded,
        )
        session.add(document)
        await session.commit()
        await session.refresh(document)
        document_id = document.id

    response = await client.get(f"/api/v1/documents/{document_id}/pdf")
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "document_pdf_not_found"


async def test_selection_resolve_returns_alignment_unavailable_for_stale_cache(
    client,
    session_factory,
    monkeypatch,
) -> None:
    async with session_factory() as session:
        document = Document(
            title="Ready Document",
            original_filename="ready.pdf",
            content_type="application/pdf",
            file_size=8,
            checksum_sha256="1" * 64,
            status=DocumentStatus.ocr_ready,
        )
        session.add(document)
        await session.flush()
        artifact = DocumentArtifact(
            document_id=document.id,
            source_pdf=b"pdf",
            ocr_markdown="Mapped markdown.",
            ocr_blocks_json=[],
        )
        set_artifact_source_hashes(artifact)
        session.add(artifact)
        stale_source_hashes = {
            "ocr_markdown_sha256": "0" * 64,
            "ocr_blocks_sha256": "2" * 64,
            "source_pdf_sha256": "3" * 64,
        }
        stale_alignment_json = {
            "version": SELECTION_ALIGNMENT_SHARD_VERSION,
            "source_alignment_version": SELECTION_ALIGNMENT_VERSION,
            "document_id": str(document.id),
            "page_index": 0,
            "source_hashes": stale_source_hashes,
            "lines": [
                {
                    "global_line_index": 0,
                    "page_index": 0,
                    "block_index": 2,
                    "line_index": 0,
                    "bbox_2d": [0, 0, 100, 20],
                    "text": "Stale mapped raw.",
                    "markdown_fragments": [
                        {"markdown_offsets": {"start": 0, "end": 16}}
                    ],
                }
            ],
            "build_summary": {
                "line_count": 1,
                "mapped_line_count": 1,
            },
        }
        session.add(
            DocumentAlignmentPage(
                document_id=document.id,
                page_index=0,
                alignment_version=SELECTION_ALIGNMENT_VERSION,
                source_ocr_markdown_sha256=stale_source_hashes["ocr_markdown_sha256"],
                source_ocr_blocks_sha256=stale_source_hashes["ocr_blocks_sha256"],
                source_pdf_sha256=stale_source_hashes["source_pdf_sha256"],
                pdf_line_count=1,
                mapped_line_count=1,
                markdown_start_offset=0,
                markdown_end_offset=16,
                markdown_start_line=1,
                markdown_end_line=1,
                confidence="high",
                alignment_json=stale_alignment_json,
            )
        )
        await session.commit()
        document_id = document.id

    async def fail_rebuild(*args, **kwargs):
        del args, kwargs
        raise AssertionError("selection resolve should not rebuild alignment")

    monkeypatch.setattr(
        AlignmentIndexService,
        "rebuild_all_alignment_pages_from_source",
        fail_rebuild,
    )
    monkeypatch.setattr(
        AlignmentIndexService,
        "rebuild_all_alignment_pages_for_document",
        fail_rebuild,
    )
    response = await client.post(
        f"/api/v1/documents/{document_id}/selection/resolve",
        json={
            "pages": [
                {
                    "page_index": 0,
                    "rects": [{"x0": 0, "y0": 0, "x1": 100, "y1": 20}],
                }
            ],
            "text": "Mapped raw.",
        },
    )

    assert response.status_code == 409
    error = response.json()["error"]
    assert error["code"] == "document_selection_alignment_unavailable"
    assert error["details"]["requested_page_indices"] == [0]
    assert error["details"]["missing_page_indices"] == []
    assert error["details"]["stale_page_indices"] == [0]

    async with session_factory() as session:
        alignment_page = await session.get(
            DocumentAlignmentPage,
            {"document_id": document_id, "page_index": 0},
        )
        assert alignment_page is not None
        assert alignment_page.alignment_version == SELECTION_ALIGNMENT_VERSION
        assert alignment_page.source_ocr_markdown_sha256 == "0" * 64
        assert alignment_page.source_ocr_blocks_sha256 == "2" * 64
        assert alignment_page.source_pdf_sha256 == "3" * 64
        assert alignment_page.pdf_line_count == 1
        assert alignment_page.mapped_line_count == 1
        assert alignment_page.markdown_start_offset == 0
        assert alignment_page.markdown_end_offset == 16
        assert alignment_page.markdown_start_line == 1
        assert alignment_page.markdown_end_line == 1
        assert alignment_page.confidence == "high"
        assert alignment_page.alignment_json == stale_alignment_json


async def test_selection_resolve_returns_alignment_unavailable_for_missing_shard(
    client,
    session_factory,
    monkeypatch,
) -> None:
    async with session_factory() as session:
        document = Document(
            title="Ready Without Alignment",
            original_filename="ready-without-alignment.pdf",
            content_type="application/pdf",
            file_size=8,
            checksum_sha256="4" * 64,
            status=DocumentStatus.ocr_ready,
        )
        session.add(document)
        await session.flush()
        artifact = DocumentArtifact(
            document_id=document.id,
            source_pdf=b"pdf",
            ocr_markdown="Mapped markdown.",
            ocr_blocks_json=[],
        )
        set_artifact_source_hashes(artifact)
        session.add(artifact)
        document_id = document.id
        await session.commit()

    async def fail_rebuild(*args, **kwargs):
        del args, kwargs
        raise AssertionError("selection resolve should not rebuild alignment")

    monkeypatch.setattr(
        AlignmentIndexService,
        "rebuild_all_alignment_pages_from_source",
        fail_rebuild,
    )
    monkeypatch.setattr(
        AlignmentIndexService,
        "rebuild_all_alignment_pages_for_document",
        fail_rebuild,
    )

    response = await client.post(
        f"/api/v1/documents/{document_id}/selection/resolve",
        json={
            "pages": [
                {
                    "page_index": 0,
                    "rects": [{"x0": 0, "y0": 0, "x1": 100, "y1": 20}],
                }
            ],
            "text": "Mapped raw.",
        },
    )

    assert response.status_code == 409
    error = response.json()["error"]
    assert error["code"] == "document_selection_alignment_unavailable"
    assert error["details"]["requested_page_indices"] == [0]
    assert error["details"]["missing_page_indices"] == [0]
    assert error["details"]["stale_page_indices"] == []


async def test_selection_resolve_returns_alignment_unavailable_for_partial_shards(
    client,
    session_factory,
    monkeypatch,
) -> None:
    async with session_factory() as session:
        document = Document(
            title="Partially Aligned Document",
            original_filename="partially-aligned.pdf",
            content_type="application/pdf",
            file_size=8,
            checksum_sha256="5" * 64,
            status=DocumentStatus.ocr_ready,
        )
        session.add(document)
        await session.flush()
        artifact = DocumentArtifact(
            document_id=document.id,
            source_pdf=b"pdf",
            ocr_markdown="Mapped markdown.",
            ocr_blocks_json=[],
        )
        set_artifact_source_hashes(artifact)
        session.add(artifact)
        current_alignment_json = {
            "version": SELECTION_ALIGNMENT_SHARD_VERSION,
            "source_alignment_version": SELECTION_ALIGNMENT_VERSION,
            "document_id": str(document.id),
            "page_index": 0,
            "source_hashes": {
                "ocr_markdown_sha256": artifact.ocr_markdown_sha256,
                "ocr_blocks_sha256": artifact.ocr_blocks_sha256,
                "source_pdf_sha256": artifact.source_pdf_sha256,
            },
            "lines": [],
            "build_summary": {
                "line_count": 0,
                "mapped_line_count": 0,
            },
        }
        session.add(
            DocumentAlignmentPage(
                document_id=document.id,
                page_index=0,
                alignment_version=SELECTION_ALIGNMENT_VERSION,
                source_ocr_markdown_sha256=artifact.ocr_markdown_sha256,
                source_ocr_blocks_sha256=artifact.ocr_blocks_sha256,
                source_pdf_sha256=artifact.source_pdf_sha256,
                pdf_line_count=0,
                mapped_line_count=0,
                alignment_json=current_alignment_json,
            )
        )
        document_id = document.id
        await session.commit()

    async def fail_rebuild(*args, **kwargs):
        del args, kwargs
        raise AssertionError("selection resolve should not rebuild alignment")

    monkeypatch.setattr(
        AlignmentIndexService,
        "rebuild_all_alignment_pages_from_source",
        fail_rebuild,
    )
    monkeypatch.setattr(
        AlignmentIndexService,
        "rebuild_all_alignment_pages_for_document",
        fail_rebuild,
    )

    response = await client.post(
        f"/api/v1/documents/{document_id}/selection/resolve",
        json={
            "pages": [
                {
                    "page_index": 0,
                    "rects": [{"x0": 0, "y0": 0, "x1": 100, "y1": 20}],
                },
                {
                    "page_index": 1,
                    "rects": [{"x0": 0, "y0": 0, "x1": 100, "y1": 20}],
                },
            ],
            "text": "Mapped raw.",
        },
    )

    assert response.status_code == 409
    error = response.json()["error"]
    assert error["code"] == "document_selection_alignment_unavailable"
    assert error["details"]["requested_page_indices"] == [0, 1]
    assert error["details"]["missing_page_indices"] == [1]
    assert error["details"]["stale_page_indices"] == []


async def test_selection_resolve_returns_ocr_not_ready_when_artifact_is_missing(
    client,
    session_factory,
) -> None:
    async with session_factory() as session:
        document = Document(
            title="Missing OCR Artifact",
            original_filename="missing-ocr-artifact.pdf",
            content_type="application/pdf",
            file_size=8,
            checksum_sha256="4" * 64,
            status=DocumentStatus.ocr_ready,
        )
        session.add(document)
        await session.flush()
        document_id = document.id
        await session.commit()

    response = await client.post(
        f"/api/v1/documents/{document_id}/selection/resolve",
        json={
            "pages": [
                {
                    "page_index": 0,
                    "rects": [{"x0": 0, "y0": 0, "x1": 100, "y1": 20}],
                }
            ],
            "text": "Mapped raw.",
        },
    )

    assert response.status_code == 409
    assert response.json()["error"]["code"] == "document_ocr_not_ready"


@pytest.mark.parametrize("ocr_markdown", [None, "", " \n\t"])
async def test_selection_resolve_returns_ocr_not_ready_when_ocr_markdown_is_invalid(
    client,
    session_factory,
    ocr_markdown: str | None,
) -> None:
    async with session_factory() as session:
        document = Document(
            title="Invalid OCR Markdown",
            original_filename="invalid-ocr-markdown.pdf",
            content_type="application/pdf",
            file_size=8,
            checksum_sha256="5" * 64,
            status=DocumentStatus.ocr_ready,
        )
        session.add(document)
        await session.flush()
        session.add(
            DocumentArtifact(
                document_id=document.id,
                source_pdf=b"pdf",
                ocr_markdown=ocr_markdown,
                ocr_blocks_json=[],
                ocr_markdown_sha256=None,
                ocr_blocks_sha256="6" * 64,
                source_pdf_sha256="7" * 64,
            )
        )
        document_id = document.id
        await session.commit()

    response = await client.post(
        f"/api/v1/documents/{document_id}/selection/resolve",
        json={
            "pages": [
                {
                    "page_index": 0,
                    "rects": [{"x0": 0, "y0": 0, "x1": 100, "y1": 20}],
                }
            ],
            "text": "Mapped raw.",
        },
    )

    assert response.status_code == 409
    assert response.json()["error"]["code"] == "document_ocr_not_ready"


async def _assert_extraction_config_record(
    session_factory,
    config_id: str | None,
    *,
    document_id: str,
    source: str,
    api_key: str | None,
    model: str,
    provider: str,
    base_url: str,
    chunk_limit: int,
) -> None:
    assert config_id is not None
    async with session_factory() as session:
        record = await session.get(ExtractionPipelineConfigRecord, UUID(config_id))

    assert record is not None
    assert record.document_id == UUID(document_id)
    assert record.source == source
    assert record.api_key == api_key
    assert record.model == model
    assert record.provider == provider
    assert record.base_url == base_url
    assert record.chunk_limit == chunk_limit
    assert record.expires_at is not None
