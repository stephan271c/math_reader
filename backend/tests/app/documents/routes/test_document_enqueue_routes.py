from __future__ import annotations

from uuid import UUID

import pytest

from app.core.request_id import REQUEST_ID_HEADER
from app.document_pipeline.exceptions import DocumentPipelineDispatchError
from app.documents.enums import DocumentStatus
from app.documents.models import Document
from tests.app.factories import AppTestFactory
from tests.ocr_fixtures import canonical_ocr_payload


_EXTRACTION_MODEL = "openrouter/owl-alpha"
_EXTRACTION_PROVIDER = "openrouter"
_EXTRACTION_BASE_URL = "https://openrouter.ai/api/v1"
_EXTRACTION_CHUNK_LIMIT = 10000


def _request_extraction_config(api_key: str) -> dict[str, str | int]:
    return {
        "api_key": api_key,
        "model": _EXTRACTION_MODEL,
        "provider": _EXTRACTION_PROVIDER,
        "base_url": _EXTRACTION_BASE_URL,
        "chunk_limit": _EXTRACTION_CHUNK_LIMIT,
    }


async def _failed_ocr_document_for_retry(
    app_factory: AppTestFactory,
    pdf_bytes: bytes,
) -> tuple[UUID, UUID]:
    project_id, document_id = await app_factory.create_project_with_document(
        title="Retry Document",
        original_filename="retry.pdf",
        status=DocumentStatus.failed,
    )
    await app_factory.add_artifact(document_id, source_pdf=pdf_bytes)
    return project_id, document_id


async def _statement_failed_document_for_resume(
    app_factory: AppTestFactory,
    pdf_bytes: bytes,
) -> tuple[UUID, UUID]:
    project_id, document_id = await app_factory.create_project_with_document(
        title="Statement Resume Document",
        original_filename="statements.pdf",
        status=DocumentStatus.statement_failed,
    )
    await app_factory.add_artifact(
        document_id,
        source_pdf=pdf_bytes,
        ocr_markdown="# OCR\n\nStatement text.",
        ocr_blocks_json=canonical_ocr_payload("Statement text.", index=1),
    )
    return project_id, document_id


async def _document_status(session_factory, document_id: UUID) -> DocumentStatus:
    async with session_factory() as session:
        document = await session.get(Document, document_id)
    assert document is not None
    return document.status


async def test_retry_document_ocr_requeues_failed_document(
    client,
    app_factory: AppTestFactory,
    pdf_bytes: bytes,
    captured_document_tasks,
) -> None:
    project_id, document_id = await _failed_ocr_document_for_retry(
        app_factory, pdf_bytes
    )

    response = await client.post(
        f"/api/v1/documents/{document_id}/ocr/retry",
        headers={REQUEST_ID_HEADER: "req_retry_parent"},
        json=_request_extraction_config("retry-key"),
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["id"] == str(document_id)
    assert payload["status"] == "ocr_pending"
    assert str(project_id) in payload["project_ids"]
    assert len(captured_document_tasks.ocr_calls) == 1
    config_id = captured_document_tasks.ocr_calls[0].extraction_config_id
    assert config_id is not None
    assert captured_document_tasks.ocr_calls[0].parent_request_id == "req_retry_parent"
    assert captured_document_tasks.ocr_payloads() == [(str(document_id), config_id)]


async def test_retry_document_ocr_returns_503_when_enqueue_fails(
    client,
    app_factory: AppTestFactory,
    pdf_bytes: bytes,
    captured_document_tasks,
    session_factory,
) -> None:
    _, document_id = await _failed_ocr_document_for_retry(app_factory, pdf_bytes)
    captured_document_tasks.fail_ocr_with(
        DocumentPipelineDispatchError("redis secret unavailable")
    )

    response = await client.post(
        f"/api/v1/documents/{document_id}/ocr/retry",
        headers={REQUEST_ID_HEADER: "req_retry_enqueue_failure"},
        json=_request_extraction_config("retry-key"),
    )

    assert response.status_code == 503
    assert response.json() == {
        "error": {
            "code": "ocr_enqueue_unavailable",
            "message": "OCR could not be queued. Try again later.",
            "details": {"document_id": str(document_id)},
            "request_id": "req_retry_enqueue_failure",
        }
    }
    assert captured_document_tasks.ocr_calls == []
    assert await _document_status(session_factory, document_id) == DocumentStatus.failed


async def test_retry_document_ocr_does_not_record_programmer_enqueue_errors(
    client,
    app_factory: AppTestFactory,
    pdf_bytes: bytes,
    captured_document_tasks,
    session_factory,
) -> None:
    _, document_id = await _failed_ocr_document_for_retry(app_factory, pdf_bytes)
    captured_document_tasks.fail_ocr_with(ValueError("bad task arg"))

    with pytest.raises(ValueError, match="bad task arg"):
        await client.post(
            f"/api/v1/documents/{document_id}/ocr/retry",
            headers={REQUEST_ID_HEADER: "req_retry_programmer_error"},
            json=_request_extraction_config("retry-key"),
        )

    assert captured_document_tasks.ocr_calls == []
    assert await _document_status(session_factory, document_id) == (
        DocumentStatus.ocr_pending
    )


async def test_retry_document_ocr_returns_422_for_partial_extraction_config(
    client,
    app_factory: AppTestFactory,
    pdf_bytes: bytes,
) -> None:
    _, document_id = await _failed_ocr_document_for_retry(app_factory, pdf_bytes)

    response = await client.post(
        f"/api/v1/documents/{document_id}/ocr/retry",
        json={"api_key": "request-key"},
    )

    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == "request_validation_failed"
    assert [issue["path"] for issue in error["details"]["issues"]] == [
        ["body", "model"],
        ["body", "base_url"],
    ]


async def test_resume_document_statements_enqueues_without_ocr(
    client,
    app_factory: AppTestFactory,
    pdf_bytes: bytes,
    captured_document_tasks,
) -> None:
    project_id, document_id = await _statement_failed_document_for_resume(
        app_factory, pdf_bytes
    )

    response = await client.post(
        f"/api/v1/documents/{document_id}/statements/resume",
        headers={REQUEST_ID_HEADER: "req_statement_parent"},
        json=_request_extraction_config("resume-key"),
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["id"] == str(document_id)
    assert payload["status"] == "statements_pending"
    assert str(project_id) in payload["project_ids"]
    assert captured_document_tasks.ocr_calls == []
    assert len(captured_document_tasks.statement_calls) == 1
    config_id = captured_document_tasks.statement_calls[0].extraction_config_id
    assert config_id is not None
    assert (
        captured_document_tasks.statement_calls[0].parent_request_id
        == "req_statement_parent"
    )
    assert captured_document_tasks.statement_payloads() == [
        (str(document_id), config_id, False)
    ]


async def test_resume_document_statements_returns_503_when_enqueue_fails(
    client,
    app_factory: AppTestFactory,
    pdf_bytes: bytes,
    captured_document_tasks,
    session_factory,
) -> None:
    _, document_id = await _statement_failed_document_for_resume(app_factory, pdf_bytes)
    captured_document_tasks.fail_statements_with(
        DocumentPipelineDispatchError("provider secret unavailable")
    )

    response = await client.post(
        f"/api/v1/documents/{document_id}/statements/resume",
        headers={REQUEST_ID_HEADER: "req_statement_enqueue_failure"},
        json=_request_extraction_config("resume-key"),
    )

    assert response.status_code == 503
    assert response.json() == {
        "error": {
            "code": "statement_extraction_enqueue_unavailable",
            "message": "Statement extraction could not be queued. Try again later.",
            "details": {"document_id": str(document_id)},
            "request_id": "req_statement_enqueue_failure",
        }
    }
    assert captured_document_tasks.ocr_calls == []
    assert captured_document_tasks.statement_calls == []
    assert await _document_status(session_factory, document_id) == (
        DocumentStatus.statement_failed
    )


async def test_resume_document_statements_does_not_record_programmer_enqueue_errors(
    client,
    app_factory: AppTestFactory,
    pdf_bytes: bytes,
    captured_document_tasks,
    session_factory,
) -> None:
    _, document_id = await _statement_failed_document_for_resume(
        app_factory,
        pdf_bytes,
    )
    captured_document_tasks.fail_statements_with(TypeError("bad task arg"))

    with pytest.raises(TypeError, match="bad task arg"):
        await client.post(
            f"/api/v1/documents/{document_id}/statements/resume",
            headers={REQUEST_ID_HEADER: "req_statement_programmer_error"},
            json=_request_extraction_config("resume-key"),
        )

    assert captured_document_tasks.ocr_calls == []
    assert captured_document_tasks.statement_calls == []
    assert await _document_status(session_factory, document_id) == (
        DocumentStatus.statements_pending
    )


async def test_resume_document_statements_returns_422_without_extraction_settings(
    client,
    app_factory: AppTestFactory,
    pdf_bytes: bytes,
) -> None:
    _, document_id = await _statement_failed_document_for_resume(
        app_factory,
        pdf_bytes,
    )

    response = await client.post(
        f"/api/v1/documents/{document_id}/statements/resume",
        json=None,
    )

    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == "request_validation_failed"
    assert error["details"]["issues"] == [
        {
            "path": ["body"],
            "message": "Statement extraction requires LLM extraction settings.",
            "type": "value_error",
        }
    ]
