from __future__ import annotations

import hashlib
from uuid import UUID, uuid4

import pytest
from sqlalchemy import func, select

from app.core.request_id import REQUEST_ID_HEADER
from app.documents.models import Document, DocumentArtifact
from app.projects.models import ProjectDocument


_EXTRACTION_MODEL = "openrouter/owl-alpha"
_EXTRACTION_PROVIDER = "openrouter"
_EXTRACTION_BASE_URL = "https://openrouter.ai/api/v1"
_EXTRACTION_CHUNK_LIMIT = 10000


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
    pdf_bytes: bytes,
    captured_document_tasks,
) -> None:
    project = (await client.post("/api/v1/projects", json={"name": "Project A"})).json()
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
    assert "content_type" not in document
    assert document["file_size"] == len(pdf_bytes)
    assert document["checksum_sha256"] == hashlib.sha256(pdf_bytes).hexdigest()
    assert document["status"] == "ocr_pending"
    assert project["id"] in document["project_ids"]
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
