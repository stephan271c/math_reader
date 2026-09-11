from __future__ import annotations

from datetime import UTC, datetime, timedelta
import pytest
from sqlalchemy import func, select

from app.core.request_id import REQUEST_ID_HEADER
from app.document_pipeline.exceptions import DocumentPipelineDispatchError
from app.documents.enums import DocumentStatus
from app.documents.models import (
    Document,
    DocumentArtifact,
    DocumentStatementExtractionCheckpoint,
)
from doc_processing.layout.artifacts.pdf_line_index import PDF_LINE_INDEX_VERSION
from tests.app.documents.routes.document_enqueue_scenarios import (
    _document_status,
    _request_extraction_config,
    _statement_failed_document_for_resume,
)
from tests.app.factories import AppTestFactory


@pytest.fixture(autouse=True)
def configure_environment_extraction(app):
    original = app.state.settings
    app.state.settings = original.model_copy(
        update={
            "app_extraction_llm_api_key": "route-test-key",
            "app_extraction_llm_model": "route-test-model",
            "app_extraction_llm_provider": "openai",
            "app_extraction_llm_base_url": "https://route.test/v1",
        }
    )
    try:
        yield
    finally:
        app.state.settings = original


async def test_resume_document_statements_enqueues_without_ocr(
    client,
    app_factory: AppTestFactory,
    session_factory,
    pdf_bytes: bytes,
    captured_document_tasks,
) -> None:
    _, document_id = await _statement_failed_document_for_resume(app_factory, pdf_bytes)

    response = await client.post(
        f"/api/v1/documents/{document_id}/statements/resume",
        headers={REQUEST_ID_HEADER: "req_statement_parent"},
        json={**_request_extraction_config("resume-key"), "concurrency": 4},
    )

    assert response.status_code == 202
    assert response.content == b""
    assert captured_document_tasks.ocr_calls == []
    assert len(captured_document_tasks.statement_calls) == 1
    reference = captured_document_tasks.statement_calls[0].extraction_config_reference
    assert reference.concurrency == 4
    model_ref = captured_document_tasks.statement_calls[0].extraction_model_ref
    assert model_ref == "openai:route-test-model"
    assert (
        captured_document_tasks.statement_calls[0].parent_request_id
        == "req_statement_parent"
    )
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        assert captured_document_tasks.statement_calls[0].expected_generation_id == str(
            document.pipeline_generation_id
        )
    assert captured_document_tasks.statement_payloads() == [
        (str(document_id), model_ref)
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
    observed_dispatches: list[tuple[str, object, str | None]] = []

    async def observe_dispatch(
        publisher,
        dispatched_document_id,
        extraction_config_reference=None,
        *,
        expected_generation_id,
        parent_request_id,
    ) -> None:
        async with publisher.session_factory() as independent_session:
            dispatched_document = await independent_session.get(
                Document,
                dispatched_document_id,
            )
        assert dispatched_document is not None
        assert dispatched_document.status == DocumentStatus.statements_pending
        assert expected_generation_id == (dispatched_document.pipeline_generation_id)
        observed_dispatches.append(
            (
                str(dispatched_document_id),
                extraction_config_reference,
                parent_request_id,
            )
        )

    monkeypatch.setattr(
        "app.document_pipeline.dispatch.CeleryDocumentPipelinePublisher.dispatch_statements",
        observe_dispatch,
    )

    response = await client.post(
        f"/api/v1/documents/{document_id}/statements/resume",
        headers={REQUEST_ID_HEADER: "req_statement_commit_visibility"},
        json=_request_extraction_config("statement-commit-key"),
    )

    assert response.status_code == 202
    assert response.content == b""
    assert len(observed_dispatches) == 1
    dispatched_id, config_reference, parent_request_id = observed_dispatches[0]
    assert dispatched_id == str(document_id)
    assert config_reference is not None
    assert parent_request_id == "req_statement_commit_visibility"


async def test_resume_document_statements_starts_from_ocr_ready(
    client,
    app_factory: AppTestFactory,
    pdf_bytes: bytes,
    captured_document_tasks,
) -> None:
    _, document_id = await app_factory.create_project_with_ocr_document(
        source_pdf=pdf_bytes
    )

    response = await client.post(
        f"/api/v1/documents/{document_id}/statements/resume",
        json=_request_extraction_config("start-key"),
    )

    assert response.status_code == 202
    assert response.content == b""
    assert captured_document_tasks.ocr_calls == []
    assert captured_document_tasks.statement_payloads()[0][0] == str(document_id)


async def test_repeated_resume_document_statements_republishes_without_dispatch_lease(
    app,
    client,
    app_factory: AppTestFactory,
    pdf_bytes: bytes,
    captured_document_tasks,
) -> None:
    _, document_id = await _statement_failed_document_for_resume(app_factory, pdf_bytes)
    url = f"/api/v1/documents/{document_id}/statements/resume"

    first_response = await client.post(
        url,
        json=_request_extraction_config("resume-key"),
    )
    app.state.settings = app.state.settings.model_copy(
        update={"app_extraction_llm_model": "new-default-must-not-retarget"}
    )
    second_response = await client.post(
        url,
        json=_request_extraction_config("resume-key"),
    )

    assert first_response.status_code == 202
    assert second_response.status_code == 202
    assert len(captured_document_tasks.statement_calls) == 2
    assert [
        call.extraction_model_ref for call in captured_document_tasks.statement_calls
    ] == ["openai:route-test-model", "openai:route-test-model"]


async def test_resume_document_statements_does_not_republish_live_work(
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
        document.statement_extraction_config_reference_json = {
            "provider_slug": "openai",
            "remote_model_id": "admitted-model",
            "reasoning_effort": None,
            "api_protocol": "chat_completions",
            "reasoning_control_kind": None,
            "chunk_limit": 30_000,
        }
        document.statement_extraction_task_id = "live-task"
        document.statement_extraction_lease_expires_at = datetime.now(UTC) + timedelta(
            seconds=90
        )
        await session.commit()

    response = await client.post(
        f"/api/v1/documents/{document_id}/statements/resume",
        json=_request_extraction_config("resume-key"),
    )

    assert response.status_code == 202
    assert captured_document_tasks.statement_calls == []


async def test_resume_document_statements_republishes_pending_work_without_clearing_cache(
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
        document.statement_extraction_config_reference_json = {
            "provider_slug": "openai",
            "remote_model_id": "admitted-model",
            "reasoning_effort": None,
            "api_protocol": "chat_completions",
            "reasoning_control_kind": None,
            "chunk_limit": 30_000,
        }
        session.add(
            DocumentStatementExtractionCheckpoint(
                document_id=document_id,
                pipeline_generation_id=document.pipeline_generation_id,
                chunk_id="chunk-0",
                input_fingerprint="p" * 64,
                normalized_result_json={"response": []},
                expires_at=datetime.now(UTC) + timedelta(hours=1),
            )
        )
        await session.commit()

    response = await client.post(
        f"/api/v1/documents/{document_id}/statements/resume",
        json=_request_extraction_config("pending-key"),
    )

    assert response.status_code == 202
    assert response.content == b""
    assert len(captured_document_tasks.statement_calls) == 1
    assert (
        captured_document_tasks.statement_calls[0].extraction_model_ref
        == "openai:admitted-model"
    )
    async with session_factory() as session:
        remaining = await session.scalar(
            select(func.count())
            .select_from(DocumentStatementExtractionCheckpoint)
            .where(DocumentStatementExtractionCheckpoint.document_id == document_id)
        )
    assert remaining == 1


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
    app,
    client,
    app_factory: AppTestFactory,
    pdf_bytes: bytes,
) -> None:
    app.state.settings = app.state.settings.model_copy(
        update={
            "app_extraction_llm_api_key": None,
            "app_extraction_llm_model": None,
            "app_extraction_llm_base_url": None,
        }
    )
    _, document_id = await _statement_failed_document_for_resume(
        app_factory,
        pdf_bytes,
    )

    response = await client.post(
        f"/api/v1/documents/{document_id}/statements/resume",
        json={},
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
