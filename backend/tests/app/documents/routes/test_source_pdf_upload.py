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
from app.ingestion.models import ExtractionPipelineConfigRecord
from app.projects.models import Project, ProjectDocument
from app.projects.repository import ProjectsRepository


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
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project = (await client.post("/api/v1/projects", json={"name": "Project A"})).json()
    project_id = UUID(project["id"])
    for index in range(8):
        await app_factory.add_project_document(
            project_id,
            title=f"Existing {index}",
            with_ocr=False,
        )

    async def reject_generic_membership_path(*_args, **_kwargs) -> None:
        raise AssertionError("new uploads must not scan existing memberships")

    monkeypatch.setattr(
        ProjectsRepository,
        "add_documents",
        reject_generic_membership_path,
    )
    before_counts = await _document_persistence_counts(session_factory)

    response = await client.post(
        f"/api/v1/projects/{project['id']}/documents/upload",
        headers={REQUEST_ID_HEADER: "req_upload_parent"},
        files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
        data={"title": "Paper Title", **_upload_extraction_form("test-key")},
    )

    assert response.status_code == 201
    document = response.json()
    assert document["title"] == "Paper Title"
    assert document["original_filename"] == "paper.pdf"
    assert "content_type" not in document
    assert document["file_size"] == len(pdf_bytes)
    assert document["checksum_sha256"] == hashlib.sha256(pdf_bytes).hexdigest()
    assert document["status"] == "ocr_pending"
    assert document["created_at"]
    assert document["updated_at"]
    assert document["project_ids"] == [project["id"]]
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
        assert stored.title == "Paper Title"
        assert stored.original_filename == "paper.pdf"
        assert stored.file_size == len(pdf_bytes)
        assert stored.checksum_sha256 == hashlib.sha256(pdf_bytes).hexdigest()
        assert artifact is not None
        assert artifact.source_pdf == pdf_bytes
        assert artifact.source_pdf_sha256 == hashlib.sha256(pdf_bytes).hexdigest()
        assert artifact.annotated_pdf is None
        assert artifact.annotated_pdf_sha256 is None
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
            data={
                "title": "Too large for app settings",
                **_upload_extraction_form("test-key"),
            },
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
            data={
                "title": "Accepted by app settings",
                **_upload_extraction_form("test-key"),
            },
        )
    finally:
        app.state.session_factory = original_session_factory
        app.state.settings = original_settings
        app.dependency_overrides[get_session] = original_override

    assert project_response.status_code == 201
    assert successful_response.status_code == 201
    document = successful_response.json()
    assert document["title"] == "Accepted by app settings"
    assert document["status"] == DocumentStatus.ocr_pending.value
    assert document["project_ids"] == [project["id"]]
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


async def test_upload_reuses_validated_digest_for_initial_artifact(
    client,
    session_factory,
    pdf_bytes: bytes,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from doc_processing.selection import source_hashes

    original_sha256_hex = source_hashes.sha256_hex

    def reject_artifact_pdf_rehash(data: bytes | str) -> str:
        if isinstance(data, bytes):
            raise AssertionError("initial artifact must reuse the upload digest")
        return original_sha256_hex(data)

    monkeypatch.setattr(source_hashes, "sha256_hex", reject_artifact_pdf_rehash)
    project = (await client.post("/api/v1/projects", json={"name": "Project B"})).json()

    response = await client.post(
        f"/api/v1/projects/{project['id']}/documents/upload",
        files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
        data={"title": "Paper Title"},
    )

    assert response.status_code == 201
    document_id = UUID(response.json()["id"])
    expected_digest = hashlib.sha256(pdf_bytes).hexdigest()
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        artifact = await session.get(DocumentArtifact, document_id)
        assert document is not None
        assert artifact is not None
        assert document.checksum_sha256 == expected_digest
        assert artifact.source_pdf_sha256 == expected_digest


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
        parent_request_id,
    ) -> None:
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
        data={"title": "Committed paper"},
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
        data={"title": "Saved paper"},
    )

    assert response.status_code == 201
    body = response.json()
    assert body["status"] == DocumentStatus.failed.value
    assert body["project_ids"] == [project["id"]]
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
        data={"title": "Paper Title"},
    )

    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == "invalid_pdf_upload"
    assert error["details"]["reason"] == reason
    assert _count_delta(
        before_counts, await _document_persistence_counts(session_factory)
    ) == (0, 0, 0)


@pytest.mark.parametrize("data", [{}, {"title": "   "}])
async def test_upload_rejects_missing_or_blank_title_before_persistence(
    client,
    session_factory,
    pdf_bytes: bytes,
    data: dict[str, str],
) -> None:
    project = (
        await client.post("/api/v1/projects", json={"name": f"P {uuid4()}"})
    ).json()
    before_counts = await _document_persistence_counts(session_factory)

    response = await client.post(
        f"/api/v1/projects/{project['id']}/documents/upload",
        files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
        data=data,
    )

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "request_validation_failed"
    assert _count_delta(
        before_counts, await _document_persistence_counts(session_factory)
    ) == (0, 0, 0)
