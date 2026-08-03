from __future__ import annotations

import hashlib
from uuid import UUID, uuid4

import pytest
from sqlalchemy import func, select

from app.api.dependencies import get_session
from app.core.request_id import REQUEST_ID_HEADER
from app.documents.enums import DocumentStatus
from app.documents.models import Document, DocumentArtifact
from app.ingestion.extraction_config_dispatcher import ExtractionConfigHandoffDispatcher
from app.ingestion.extraction_config_handoff import (
    EnvironmentExtractionConfigReference,
)
from app.ingestion.models import ExtractionPipelineConfigRecord
from app.projects.models import Project, ProjectDocument


_EXTRACTION_MODEL = "openrouter/owl-alpha"
_EXTRACTION_PROVIDER = "openrouter"
_EXTRACTION_BASE_URL = "https://openrouter.ai/api/v1"
_EXTRACTION_CHUNK_LIMIT = 10000


@pytest.fixture(autouse=True)
def isolate_upload_extraction_settings(app):
    """Keep upload behavior independent of workspace extraction defaults."""
    original_settings = app.state.settings
    app.state.settings = original_settings.model_copy(
        update={
            "app_extraction_llm_api_key": None,
            "app_extraction_llm_model": None,
            "app_extraction_llm_provider": "openai",
            "app_extraction_llm_base_url": None,
            "app_extraction_llm_reasoning_effort": None,
        }
    )
    try:
        yield
    finally:
        app.state.settings = original_settings


def _upload_extraction_form(api_key: str) -> dict[str, str]:
    return {
        "extraction_api_key": api_key,
        "extraction_model": _EXTRACTION_MODEL,
        "extraction_provider": _EXTRACTION_PROVIDER,
        "extraction_base_url": _EXTRACTION_BASE_URL,
        "extraction_chunk_limit": str(_EXTRACTION_CHUNK_LIMIT),
    }


async def _document_persistence_counts(session_factory) -> tuple[int, int, int]:
    async with session_factory() as session:
        document_count = await session.scalar(
            select(func.count()).select_from(Document)
        )
        artifact_count = await session.scalar(
            select(func.count()).select_from(DocumentArtifact)
        )
        link_count = await session.scalar(
            select(func.count()).select_from(ProjectDocument)
        )
    return document_count or 0, artifact_count or 0, link_count or 0


def _count_delta(
    before: tuple[int, int, int],
    after: tuple[int, int, int],
) -> tuple[int, int, int]:
    return (
        after[0] - before[0],
        after[1] - before[1],
        after[2] - before[2],
    )


async def test_upload_persists_document_and_artifact(
    client,
    session_factory,
    app_factory,
    pdf_bytes: bytes,
    captured_document_tasks,
) -> None:
    project = (await client.post("/api/v1/projects", json={"name": "Project A"})).json()
    project_id = UUID(project["id"])
    for index in range(8):
        await app_factory.add_project_document(
            project_id,
            title=f"Existing {index}",
            with_ocr=False,
        )

    before_counts = await _document_persistence_counts(session_factory)

    response = await client.post(
        f"/api/v1/projects/{project['id']}/documents/upload",
        headers={REQUEST_ID_HEADER: "req_upload_parent"},
        files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
        data=_upload_extraction_form("test-key"),
    )

    assert response.status_code == 201
    document = response.json()
    assert set(document) == {
        "id",
        "title",
        "status",
        "processing_progress",
        "rag_indexing_state",
    }
    assert document["title"] == "paper.pdf"
    assert document["status"] == "ocr_pending"
    assert len(captured_document_tasks.ocr_calls) == 1
    config_id = captured_document_tasks.ocr_calls[0].extraction_config_id
    assert config_id is not None
    assert captured_document_tasks.ocr_calls[0].parent_request_id == "req_upload_parent"
    assert captured_document_tasks.ocr_payloads() == [(document["id"], config_id)]
    assert _count_delta(
        before_counts, await _document_persistence_counts(session_factory)
    ) == (1, 1, 1)

    async with session_factory() as session:
        stored = await session.get(Document, UUID(document["id"]))
        artifact = await session.scalar(
            select(DocumentArtifact).where(
                DocumentArtifact.document_id == UUID(document["id"])
            )
        )
        assert stored is not None
        assert stored.title == "paper.pdf"
        assert stored.original_filename == "paper.pdf"
        assert stored.file_size == len(pdf_bytes)
        assert stored.checksum_sha256 == hashlib.sha256(pdf_bytes).hexdigest()
        assert artifact is not None
        assert artifact.source_pdf == pdf_bytes
        assert artifact.annotations_json == {
            "version": 1,
            "annotations": [],
            "deleted_annotation_ids": [],
        }
        assert artifact.annotation_revision == 0


async def test_upload_request_uses_app_owned_settings_and_session_factory(
    app,
    client,
    session_factory,
    pdf_bytes: bytes,
    captured_document_tasks,
) -> None:
    project_response = await client.post(
        "/api/v1/projects",
        json={"name": "App-owned request dependencies"},
    )
    project = project_response.json()
    before_counts = await _document_persistence_counts(session_factory)
    original_settings = app.state.settings
    original_session_factory = app.state.session_factory
    original_override = app.dependency_overrides.pop(get_session)
    session_calls = 0

    def wrapped_session_factory():
        nonlocal session_calls
        session_calls += 1
        return session_factory()

    app.state.session_factory = wrapped_session_factory
    app.state.settings = original_settings.model_copy(
        update={"pdf_upload_max_bytes": len(pdf_bytes) - 1}
    )
    try:
        rejected_response = await client.post(
            f"/api/v1/projects/{project['id']}/documents/upload",
            files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
            data=_upload_extraction_form("test-key"),
        )
        assert rejected_response.status_code == 413
        assert (
            rejected_response.json()["error"]["details"]["reason"]
            == "pdf_upload_too_large"
        )
        assert session_calls == 1
        assert await _document_persistence_counts(session_factory) == before_counts
        assert captured_document_tasks.ocr_calls == []

        app.state.settings = original_settings.model_copy(
            update={"pdf_upload_max_bytes": len(pdf_bytes)}
        )
        successful_response = await client.post(
            f"/api/v1/projects/{project['id']}/documents/upload",
            headers={REQUEST_ID_HEADER: "req_app_owned_composition"},
            files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
            data=_upload_extraction_form("test-key"),
        )
    finally:
        app.state.session_factory = original_session_factory
        app.state.settings = original_settings
        app.dependency_overrides[get_session] = original_override

    assert project_response.status_code == 201
    assert successful_response.status_code == 201
    document = successful_response.json()
    assert document["title"] == "paper.pdf"
    assert document["status"] == DocumentStatus.ocr_pending.value
    assert set(document) == {
        "id",
        "title",
        "status",
        "processing_progress",
        "rag_indexing_state",
    }
    assert session_calls == 3
    assert _count_delta(
        before_counts, await _document_persistence_counts(session_factory)
    ) == (1, 1, 1)

    assert len(captured_document_tasks.ocr_calls) == 1
    ocr_call = captured_document_tasks.ocr_calls[0]
    config_id = ocr_call.extraction_config_id
    assert config_id is not None
    assert ocr_call.parent_request_id == "req_app_owned_composition"
    assert captured_document_tasks.ocr_payloads() == [(document["id"], config_id)]

    document_id = UUID(document["id"])
    async with session_factory() as session:
        assert await session.get(Project, UUID(project["id"])) is not None
        stored = await session.get(Document, document_id)
        artifact = await session.get(DocumentArtifact, document_id)
        link = await session.get(
            ProjectDocument,
            {"project_id": UUID(project["id"]), "document_id": document_id},
        )
        extraction_config = await session.get(
            ExtractionPipelineConfigRecord,
            UUID(config_id),
        )

    assert stored is not None
    assert stored.status == DocumentStatus.ocr_pending
    assert artifact is not None
    assert artifact.source_pdf == pdf_bytes
    assert link is not None
    assert extraction_config is not None
    assert extraction_config.document_id == document_id
    assert extraction_config.source == "request"
    assert extraction_config.api_key == "test-key"
    assert extraction_config.consumed_at is None


async def test_upload_keeps_validated_digest_as_internal_provenance(
    client,
    session_factory,
    pdf_bytes: bytes,
) -> None:
    project = (await client.post("/api/v1/projects", json={"name": "Project B"})).json()

    response = await client.post(
        f"/api/v1/projects/{project['id']}/documents/upload",
        files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
    )

    assert response.status_code == 201
    payload = response.json()
    assert "checksum_sha256" not in payload
    document_id = UUID(payload["id"])
    expected_digest = hashlib.sha256(pdf_bytes).hexdigest()
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        artifact = await session.get(DocumentArtifact, document_id)
        assert document is not None
        assert artifact is not None
        assert document.checksum_sha256 == expected_digest
        assert artifact.source_pdf == pdf_bytes


async def test_upload_persists_bounded_basename_as_title_and_filename(
    client,
    session_factory,
    pdf_bytes: bytes,
) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": "Normalized filename"})
    ).json()
    oversized_filename = "directory/" + "x" * 300 + ".pdf"

    response = await client.post(
        f"/api/v1/projects/{project['id']}/documents/upload",
        files={"file": (oversized_filename, pdf_bytes, "application/pdf")},
    )

    assert response.status_code == 201
    expected = "x" * 255
    assert response.json()["title"] == expected
    async with session_factory() as session:
        document = await session.get(Document, UUID(response.json()["id"]))
    assert document is not None
    assert document.title == expected
    assert document.original_filename == expected


@pytest.mark.parametrize(
    "form_data",
    [
        pytest.param({}, id="missing"),
        pytest.param(
            {
                "extraction_provider": "openai",
                "extraction_chunk_limit": "41000",
            },
            id="equal-to-effective-defaults",
        ),
    ],
)
async def test_untouched_upload_uses_environment_without_database_handoff(
    app,
    client,
    session_factory,
    pdf_bytes: bytes,
    captured_document_tasks,
    form_data: dict[str, str],
) -> None:
    app.state.settings = app.state.settings.model_copy(
        update={
            "app_extraction_llm_api_key": "env-key",
            "app_extraction_llm_model": "env-model",
            "app_extraction_llm_provider": "openai",
            "app_extraction_llm_base_url": "https://env.test/v1",
            "app_extraction_chunk_max_chars": 41_000,
        }
    )
    project = (
        await client.post("/api/v1/projects", json={"name": f"Defaults {uuid4()}"})
    ).json()

    response = await client.post(
        f"/api/v1/projects/{project['id']}/documents/upload",
        files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
        data=form_data,
    )

    assert response.status_code == 201
    assert len(captured_document_tasks.ocr_calls) == 1
    reference = captured_document_tasks.ocr_calls[0].extraction_config_reference
    assert isinstance(reference, EnvironmentExtractionConfigReference)
    async with session_factory() as session:
        handoff_count = await session.scalar(
            select(func.count()).select_from(ExtractionPipelineConfigRecord)
        )
    assert handoff_count == 0


async def test_upload_commits_creation_graph_before_dispatch(
    client,
    session_factory,
    pdf_bytes: bytes,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": "Committed dispatch"})
    ).json()
    dispatch_observed_committed_graph = False

    async def assert_committed_before_dispatch(
        _service,
        document_id: UUID,
        *,
        extraction_config,
        expected_generation_id,
        parent_request_id,
    ) -> None:
        del expected_generation_id
        nonlocal dispatch_observed_committed_graph
        async with session_factory() as session:
            document = await session.get(Document, document_id)
            artifact = await session.get(DocumentArtifact, document_id)
            link = await session.get(
                ProjectDocument,
                {
                    "project_id": UUID(project["id"]),
                    "document_id": document_id,
                },
            )
        dispatch_observed_committed_graph = all(
            value is not None for value in (document, artifact, link)
        )

    monkeypatch.setattr(
        ExtractionConfigHandoffDispatcher,
        "dispatch_ocr",
        assert_committed_before_dispatch,
    )

    response = await client.post(
        f"/api/v1/projects/{project['id']}/documents/upload",
        files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
    )

    assert response.status_code == 201
    assert dispatch_observed_committed_graph is True


async def test_upload_queue_failure_returns_persisted_failed_document(
    client,
    session_factory,
    pdf_bytes: bytes,
    captured_document_tasks,
) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": "Failed dispatch"})
    ).json()
    captured_document_tasks.fail_ocr_with(RuntimeError("broker unavailable"))

    response = await client.post(
        f"/api/v1/projects/{project['id']}/documents/upload",
        files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
    )

    assert response.status_code == 201
    body = response.json()
    assert body["status"] == DocumentStatus.failed.value
    assert set(body) == {
        "id",
        "title",
        "status",
        "processing_progress",
        "rag_indexing_state",
    }
    async with session_factory() as session:
        document = await session.get(Document, UUID(body["id"]))
    assert document is not None
    assert document.status == DocumentStatus.failed


@pytest.mark.parametrize(
    ("payload", "reason"),
    [
        (b"", "empty_pdf_upload"),
        (b"not a pdf", "invalid_pdf_signature"),
        (b"%PDF-1.4 not readable", "unreadable_pdf"),
    ],
)
async def test_upload_rejects_invalid_source_pdf_before_persistence(
    client,
    session_factory,
    payload: bytes,
    reason: str,
) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": f"P {reason}"})
    ).json()
    before_counts = await _document_persistence_counts(session_factory)

    response = await client.post(
        f"/api/v1/projects/{project['id']}/documents/upload",
        files={"file": ("paper.pdf", payload, "application/pdf")},
    )

    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == "invalid_pdf_upload"
    assert error["details"]["reason"] == reason
    assert _count_delta(
        before_counts, await _document_persistence_counts(session_factory)
    ) == (0, 0, 0)


@pytest.mark.parametrize("title", ["Retired title", "   "])
async def test_upload_rejects_removed_title_field_before_persistence(
    client,
    session_factory,
    pdf_bytes: bytes,
    title: str,
) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": f"P {uuid4()}"})
    ).json()
    before_counts = await _document_persistence_counts(session_factory)

    response = await client.post(
        f"/api/v1/projects/{project['id']}/documents/upload",
        files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
        data={"title": title},
    )

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "request_validation_failed"
    assert _count_delta(
        before_counts, await _document_persistence_counts(session_factory)
    ) == (0, 0, 0)
