from __future__ import annotations

import asyncio
from uuid import UUID, uuid4

import pytest
from sqlalchemy import JSON, null, update

from app.core.request_id import REQUEST_ID_HEADER
from app.document_pipeline.exceptions import DocumentPipelineDispatchError
from app.documents.enums import DocumentStatus
from app.documents.models import Document, DocumentArtifact
from app.ingestion.ingest import DocumentIngestService, DocumentWorkAdmission
from app.statement_index.repository import StatementIndexRepository
from app.statement_index.sanitization import AppResolvedStatements
from tests.app.factories import AppTestFactory
from tests.ocr_fixtures import canonical_ocr_payload
from doc_processing.layout.pdf_line_index import PDF_LINE_INDEX_VERSION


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
    await app_factory.add_artifact(
        document_id,
        source_pdf=pdf_bytes,
        ocr_markdown="# Existing OCR",
        ocr_blocks_json=canonical_ocr_payload("Existing OCR", index=1),
    )
    return project_id, document_id


async def _legacy_ocr_document_for_retry(
    app_factory: AppTestFactory,
    session_factory,
    pdf_bytes: bytes,
    *,
    status: DocumentStatus = DocumentStatus.indexed,
) -> tuple[UUID, UUID]:
    project_id, document_id = await app_factory.create_project_with_document(
        title="Legacy OCR Document",
        original_filename="legacy-ocr.pdf",
        status=status,
    )
    await app_factory.add_artifact(document_id, source_pdf=pdf_bytes)
    async with session_factory() as session:
        await session.execute(
            update(DocumentArtifact)
            .where(DocumentArtifact.document_id == document_id)
            .values(
                pdf_line_index_json=null(),
                pdf_line_index_version=null(),
                pdf_line_index_source_pdf_sha256=null(),
            )
        )
        await session.commit()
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


async def _rag_failed_document_for_retry(
    app_factory: AppTestFactory,
    session_factory,
    pdf_bytes: bytes,
) -> tuple[UUID, UUID]:
    ocr_markdown = "# OCR\n\nTheorem 1. Retry indexing."
    project_id, document_id = await app_factory.create_project_with_ocr_document(
        title="RAG Retry Document",
        original_filename="rag-retry.pdf",
        source_pdf=pdf_bytes,
        ocr_markdown=ocr_markdown,
        ocr_blocks_json=canonical_ocr_payload("Theorem 1. Retry indexing.", index=1),
    )
    async with session_factory() as session:
        await StatementIndexRepository(session).replace_for_document(
            document_id=document_id,
            app_resolved_statements=AppResolvedStatements.from_pipeline_payload(
                {
                    "statements": [
                        {
                            "index": 0,
                            "type": "Theorem",
                            "author_label": "1",
                            "system_number": "1",
                            "statement": "Theorem 1. Retry indexing.",
                        }
                    ]
                }
            ),
            ocr_markdown=ocr_markdown,
        )
        document = await session.get(Document, document_id)
        assert document is not None
        document.status = DocumentStatus.indexing_failed
        await session.commit()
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


async def test_retry_document_ocr_commits_pending_state_before_dispatch(
    client,
    app_factory: AppTestFactory,
    pdf_bytes: bytes,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, document_id = await _failed_ocr_document_for_retry(app_factory, pdf_bytes)
    observed_dispatches: list[tuple[str, object, str | None]] = []

    async def observe_dispatch(
        dispatched_document_id,
        extraction_config_reference=None,
        *,
        parent_request_id,
        session_factory=None,
    ) -> None:
        assert session_factory is not None
        async with session_factory() as independent_session:
            dispatched_document = await independent_session.get(
                Document,
                dispatched_document_id,
            )
        assert dispatched_document is not None
        assert dispatched_document.status == DocumentStatus.ocr_pending
        observed_dispatches.append(
            (
                str(dispatched_document_id),
                extraction_config_reference,
                parent_request_id,
            )
        )

    monkeypatch.setattr(
        "app.document_pipeline.dispatch.async_enqueue_document_ocr",
        observe_dispatch,
    )

    response = await client.post(
        f"/api/v1/documents/{document_id}/ocr/retry",
        headers={REQUEST_ID_HEADER: "req_retry_commit_visibility"},
        json=_request_extraction_config("retry-commit-key"),
    )

    assert response.status_code == 200
    assert response.json()["status"] == "ocr_pending"
    assert len(observed_dispatches) == 1
    dispatched_id, config_reference, parent_request_id = observed_dispatches[0]
    assert dispatched_id == str(document_id)
    assert config_reference is not None
    assert parent_request_id == "req_retry_commit_visibility"


async def test_retry_document_ocr_pending_loser_does_not_publish_again(
    client,
    app_factory: AppTestFactory,
    session_factory,
    pdf_bytes: bytes,
    captured_document_tasks,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, document_id = await _legacy_ocr_document_for_retry(
        app_factory,
        session_factory,
        pdf_bytes,
    )
    original_prepare = DocumentIngestService.mark_ocr_pending_for_retry
    ready = 0
    ready_lock = asyncio.Lock()
    release = asyncio.Event()

    async def gated_prepare(
        service: DocumentIngestService,
        target_document_id: UUID,
    ) -> DocumentWorkAdmission:
        nonlocal ready
        async with ready_lock:
            ready += 1
            if ready == 2:
                release.set()
        await release.wait()
        return await original_prepare(service, target_document_id)

    monkeypatch.setattr(
        DocumentIngestService,
        "mark_ocr_pending_for_retry",
        gated_prepare,
    )

    first, second = await asyncio.gather(
        client.post(
            f"/api/v1/documents/{document_id}/ocr/retry",
            json=_request_extraction_config("retry-key"),
        ),
        client.post(
            f"/api/v1/documents/{document_id}/ocr/retry",
            json=_request_extraction_config("retry-key"),
        ),
    )

    assert [first.status_code, second.status_code] == [200, 200]
    assert first.json()["status"] == "ocr_pending"
    assert second.json()["status"] == "ocr_pending"
    assert len(captured_document_tasks.ocr_calls) == 1


async def test_retry_document_ocr_repairs_legacy_settled_document(
    client,
    app_factory: AppTestFactory,
    session_factory,
    pdf_bytes: bytes,
    captured_document_tasks,
) -> None:
    project_id, document_id = await _legacy_ocr_document_for_retry(
        app_factory,
        session_factory,
        pdf_bytes,
        status=DocumentStatus.statements_ready,
    )

    response = await client.post(
        f"/api/v1/documents/{document_id}/ocr/retry",
        headers={REQUEST_ID_HEADER: "req_legacy_ocr_repair"},
        json=_request_extraction_config("legacy-repair-key"),
    )

    assert response.status_code == 200
    assert response.json()["status"] == "ocr_pending"
    assert str(project_id) in response.json()["project_ids"]
    assert len(captured_document_tasks.ocr_calls) == 1
    call = captured_document_tasks.ocr_calls[0]
    assert call.extraction_config_id is not None
    assert call.parent_request_id == "req_legacy_ocr_repair"
    assert captured_document_tasks.ocr_payloads() == [
        (str(document_id), call.extraction_config_id)
    ]


async def test_retry_document_ocr_rejects_nonretryable_status(
    client,
    app_factory: AppTestFactory,
    pdf_bytes: bytes,
    captured_document_tasks,
) -> None:
    _, document_id = await app_factory.create_project_with_ocr_document(
        source_pdf=pdf_bytes
    )

    response = await client.post(f"/api/v1/documents/{document_id}/ocr/retry")

    assert response.status_code == 409
    assert response.json()["error"]["code"] == "document_ocr_retry_not_allowed"
    assert captured_document_tasks.ocr_calls == []


@pytest.mark.parametrize(
    "invalid_kind",
    [
        "partial",
        "unsupported_version",
        "digest_mismatch",
        "invalid_payload",
        "json_null",
    ],
)
async def test_retry_document_ocr_rejects_present_invalid_line_index(
    client,
    app_factory: AppTestFactory,
    session_factory,
    pdf_bytes: bytes,
    captured_document_tasks,
    invalid_kind: str,
) -> None:
    _, document_id = await app_factory.create_project_with_ocr_document(
        source_pdf=pdf_bytes
    )
    async with session_factory() as session:
        artifact = await session.get(DocumentArtifact, document_id)
        assert artifact is not None
        if invalid_kind == "partial":
            artifact.pdf_line_index_version = None
        elif invalid_kind == "unsupported_version":
            artifact.pdf_line_index_version = PDF_LINE_INDEX_VERSION + 1
        elif invalid_kind == "digest_mismatch":
            artifact.pdf_line_index_source_pdf_sha256 = "f" * 64
        elif invalid_kind == "invalid_payload":
            artifact.pdf_line_index_json = {  # type: ignore[assignment]
                "pages": "invalid"
            }
        else:
            artifact.pdf_line_index_json = JSON.NULL  # type: ignore[assignment]
            artifact.pdf_line_index_version = None
            artifact.pdf_line_index_source_pdf_sha256 = None
        await session.commit()

    response = await client.post(f"/api/v1/documents/{document_id}/ocr/retry")

    assert response.status_code == 409
    assert response.json()["error"]["code"] == "document_ocr_retry_not_allowed"
    assert captured_document_tasks.ocr_calls == []


async def test_retry_document_ocr_preserves_missing_document_error(
    client,
    captured_document_tasks,
) -> None:
    response = await client.post(f"/api/v1/documents/{uuid4()}/ocr/retry")

    assert response.status_code == 404
    assert response.json()["error"]["code"] == "document_not_found"
    assert captured_document_tasks.ocr_calls == []


async def test_retry_document_ocr_preserves_missing_source_pdf_error(
    client,
    app_factory: AppTestFactory,
    captured_document_tasks,
) -> None:
    _, document_id = await app_factory.create_project_with_document(
        status=DocumentStatus.indexed
    )

    response = await client.post(f"/api/v1/documents/{document_id}/ocr/retry")

    assert response.status_code == 404
    assert response.json()["error"]["code"] == "document_pdf_not_found"
    assert captured_document_tasks.ocr_calls == []


async def test_retry_document_ocr_returns_503_when_enqueue_fails(
    client,
    app_factory: AppTestFactory,
    pdf_bytes: bytes,
    captured_document_tasks,
    session_factory,
) -> None:
    _, document_id = await _legacy_ocr_document_for_retry(
        app_factory,
        session_factory,
        pdf_bytes,
    )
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
    _, document_id = await _legacy_ocr_document_for_retry(
        app_factory,
        session_factory,
        pdf_bytes,
    )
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


async def test_resume_document_statements_commits_pending_state_before_dispatch(
    client,
    app_factory: AppTestFactory,
    pdf_bytes: bytes,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, document_id = await _statement_failed_document_for_resume(
        app_factory,
        pdf_bytes,
    )
    observed_dispatches: list[tuple[str, object, bool, str | None]] = []

    async def observe_dispatch(
        dispatched_document_id,
        extraction_config_reference=None,
        force_refresh=False,
        *,
        parent_request_id,
        session_factory=None,
    ) -> None:
        assert session_factory is not None
        async with session_factory() as independent_session:
            dispatched_document = await independent_session.get(
                Document,
                dispatched_document_id,
            )
        assert dispatched_document is not None
        assert dispatched_document.status == DocumentStatus.statements_pending
        observed_dispatches.append(
            (
                str(dispatched_document_id),
                extraction_config_reference,
                force_refresh,
                parent_request_id,
            )
        )

    monkeypatch.setattr(
        "app.document_pipeline.dispatch.async_enqueue_document_statements",
        observe_dispatch,
    )

    response = await client.post(
        f"/api/v1/documents/{document_id}/statements/resume?force_refresh=true",
        headers={REQUEST_ID_HEADER: "req_statement_commit_visibility"},
        json=_request_extraction_config("statement-commit-key"),
    )

    assert response.status_code == 200
    assert response.json()["status"] == "statements_pending"
    assert len(observed_dispatches) == 1
    dispatched_id, config_reference, force_refresh, parent_request_id = (
        observed_dispatches[0]
    )
    assert dispatched_id == str(document_id)
    assert config_reference is not None
    assert force_refresh is True
    assert parent_request_id == "req_statement_commit_visibility"


async def test_resume_document_statements_starts_from_ocr_ready(
    client,
    app_factory: AppTestFactory,
    pdf_bytes: bytes,
    captured_document_tasks,
) -> None:
    project_id, document_id = await app_factory.create_project_with_ocr_document(
        source_pdf=pdf_bytes
    )

    response = await client.post(
        f"/api/v1/documents/{document_id}/statements/resume",
        json=_request_extraction_config("start-key"),
    )

    assert response.status_code == 200
    assert response.json()["status"] == "statements_pending"
    assert str(project_id) in response.json()["project_ids"]
    assert captured_document_tasks.ocr_calls == []
    assert captured_document_tasks.statement_payloads()[0][0] == str(document_id)


async def test_resume_document_statements_does_not_republish_pending_work(
    client,
    app_factory: AppTestFactory,
    session_factory,
    pdf_bytes: bytes,
    captured_document_tasks,
) -> None:
    _, document_id = await _statement_failed_document_for_resume(app_factory, pdf_bytes)
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        document.status = DocumentStatus.statements_pending
        artifact = await session.get(DocumentArtifact, document_id)
        assert artifact is not None
        artifact.pdf_line_index_json = None
        artifact.pdf_line_index_version = None
        artifact.pdf_line_index_source_pdf_sha256 = None
        await session.commit()

    response = await client.post(
        f"/api/v1/documents/{document_id}/statements/resume",
        json=_request_extraction_config("pending-key"),
    )

    assert response.status_code == 200
    assert response.json()["status"] == "statements_pending"
    assert captured_document_tasks.statement_calls == []


async def test_resume_document_statements_rejects_stale_line_index_without_enqueue(
    client,
    app_factory: AppTestFactory,
    session_factory,
    pdf_bytes: bytes,
    captured_document_tasks,
) -> None:
    _, document_id = await _statement_failed_document_for_resume(app_factory, pdf_bytes)
    async with session_factory() as session:
        artifact = await session.get(DocumentArtifact, document_id)
        assert artifact is not None
        artifact.pdf_line_index_version = PDF_LINE_INDEX_VERSION + 1
        await session.commit()

    response = await client.post(
        f"/api/v1/documents/{document_id}/statements/resume",
        json=_request_extraction_config("stale-key"),
    )

    assert response.status_code == 409
    assert response.json()["error"]["code"] == "document_ocr_not_ready"
    assert captured_document_tasks.statement_calls == []
    assert await _document_status(session_factory, document_id) == (
        DocumentStatus.statement_failed
    )


async def test_resume_document_statements_preserves_force_refresh(
    client,
    app_factory: AppTestFactory,
    pdf_bytes: bytes,
    captured_document_tasks,
) -> None:
    _, document_id = await _statement_failed_document_for_resume(app_factory, pdf_bytes)

    response = await client.post(
        f"/api/v1/documents/{document_id}/statements/resume?force_refresh=true",
        json=_request_extraction_config("refresh-key"),
    )

    assert response.status_code == 200
    assert captured_document_tasks.statement_calls[0].force_refresh is True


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
