from __future__ import annotations

from uuid import uuid4

import pytest

from app.core.request_id import REQUEST_ID_HEADER
from app.document_pipeline.exceptions import DocumentPipelineDispatchError
from app.documents.enums import DocumentStatus
from app.documents.models import Document, DocumentArtifact
from doc_processing.layout.pdf_line_index import PDF_LINE_INDEX_VERSION
from tests.app.documents.routes.document_enqueue_scenarios import (
    _document_status,
    _rag_failed_document_for_retry,
)
from tests.app.factories import AppTestFactory


async def test_retry_document_rag_requeues_failed_indexing_once(
    client,
    app_factory: AppTestFactory,
    session_factory,
    pdf_bytes: bytes,
    captured_document_tasks,
) -> None:
    project_id, document_id = await _rag_failed_document_for_retry(
        app_factory, session_factory, pdf_bytes
    )

    response = await client.post(
        f"/api/v1/documents/{document_id}/rag/retry",
        headers={REQUEST_ID_HEADER: "req_rag_retry_parent"},
    )

    assert response.status_code == 200
    assert response.json()["status"] == "chunks_pending"
    assert str(project_id) in response.json()["project_ids"]
    assert captured_document_tasks.rag_payloads() == [str(document_id)]
    assert captured_document_tasks.rag_calls[0].parent_request_id == (
        "req_rag_retry_parent"
    )


@pytest.mark.parametrize(
    "status",
    [
        DocumentStatus.chunks_pending,
        DocumentStatus.indexing_pending,
        DocumentStatus.indexed,
    ],
)
async def test_retry_document_rag_rejects_nonfailed_indexing_statuses(
    client,
    app_factory: AppTestFactory,
    session_factory,
    pdf_bytes: bytes,
    captured_document_tasks,
    status: DocumentStatus,
) -> None:
    _, document_id = await _rag_failed_document_for_retry(
        app_factory, session_factory, pdf_bytes
    )
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        document.status = status
        await session.commit()

    response = await client.post(f"/api/v1/documents/{document_id}/rag/retry")

    assert response.status_code == 409
    assert response.json()["error"]["code"] == "document_rag_retry_not_allowed"
    assert captured_document_tasks.rag_calls == []


async def test_retry_document_rag_accepts_zero_statement_rows(
    client,
    app_factory: AppTestFactory,
    session_factory,
    pdf_bytes: bytes,
    captured_document_tasks,
) -> None:
    _, document_id = await app_factory.create_project_with_ocr_document(
        source_pdf=pdf_bytes
    )
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        document.status = DocumentStatus.indexing_failed
        await session.commit()

    response = await client.post(f"/api/v1/documents/{document_id}/rag/retry")

    assert response.status_code == 200
    assert response.json()["status"] == "chunks_pending"
    assert captured_document_tasks.rag_payloads() == [str(document_id)]


async def test_retry_document_rag_rejects_ocr_incomplete_failed_document(
    client,
    app_factory: AppTestFactory,
    session_factory,
    pdf_bytes: bytes,
    captured_document_tasks,
) -> None:
    _, document_id = await _rag_failed_document_for_retry(
        app_factory, session_factory, pdf_bytes
    )
    async with session_factory() as session:
        artifact = await session.get(DocumentArtifact, document_id)
        assert artifact is not None
        artifact.ocr_blocks_json = None
        await session.commit()

    response = await client.post(f"/api/v1/documents/{document_id}/rag/retry")

    assert response.status_code == 409
    assert response.json()["error"]["code"] == "document_rag_retry_not_allowed"
    assert captured_document_tasks.rag_calls == []


@pytest.mark.parametrize(
    "stale_kind",
    ["missing_payload", "unsupported_version", "digest_mismatch"],
)
async def test_retry_document_rag_rejects_stale_line_index(
    client,
    app_factory: AppTestFactory,
    session_factory,
    pdf_bytes: bytes,
    captured_document_tasks,
    stale_kind: str,
) -> None:
    _, document_id = await _rag_failed_document_for_retry(
        app_factory, session_factory, pdf_bytes
    )
    async with session_factory() as session:
        artifact = await session.get(DocumentArtifact, document_id)
        assert artifact is not None
        if stale_kind == "missing_payload":
            artifact.pdf_line_index_json = None
        elif stale_kind == "unsupported_version":
            artifact.pdf_line_index_version = PDF_LINE_INDEX_VERSION + 1
        else:
            artifact.pdf_line_index_source_pdf_sha256 = "f" * 64
        await session.commit()

    response = await client.post(f"/api/v1/documents/{document_id}/rag/retry")

    assert response.status_code == 409
    assert response.json()["error"]["code"] == "document_rag_retry_not_allowed"
    assert captured_document_tasks.rag_calls == []


async def test_retry_document_rag_rejects_missing_document(
    client,
    captured_document_tasks,
) -> None:
    document_id = uuid4()

    response = await client.post(f"/api/v1/documents/{document_id}/rag/retry")

    assert response.status_code == 404
    assert response.json()["error"]["code"] == "document_not_found"
    assert captured_document_tasks.rag_calls == []


async def test_retry_document_rag_returns_503_and_restores_failed_status(
    client,
    app_factory: AppTestFactory,
    session_factory,
    pdf_bytes: bytes,
    captured_document_tasks,
) -> None:
    _, document_id = await _rag_failed_document_for_retry(
        app_factory, session_factory, pdf_bytes
    )
    captured_document_tasks.fail_rag_with(
        DocumentPipelineDispatchError("broker unavailable")
    )

    response = await client.post(
        f"/api/v1/documents/{document_id}/rag/retry",
        headers={REQUEST_ID_HEADER: "req_rag_enqueue_failure"},
    )

    assert response.status_code == 503
    assert response.json() == {
        "error": {
            "code": "rag_enqueue_unavailable",
            "message": "Document indexing could not be queued. Try again later.",
            "details": {"document_id": str(document_id)},
            "request_id": "req_rag_enqueue_failure",
        }
    }
    assert captured_document_tasks.rag_calls == []
    assert await _document_status(session_factory, document_id) == (
        DocumentStatus.indexing_failed
    )
