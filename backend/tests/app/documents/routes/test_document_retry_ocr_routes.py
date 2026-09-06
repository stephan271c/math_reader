from __future__ import annotations

import asyncio
from copy import deepcopy
from uuid import UUID, uuid4

import pytest
from sqlalchemy import JSON, select

from app.core.config import get_settings
from app.core.request_id import REQUEST_ID_HEADER
from app.document_pipeline.exceptions import DocumentPipelineDispatchError
from app.documents.alignment.rebuild import AlignmentIndexRebuilder
from app.documents.alignment.reader import AlignmentIndexReader
from app.documents.enums import DocumentStatus
from app.documents.models import Document, DocumentAlignmentPage, DocumentArtifact
from app.documents.repositories.documents import DocumentsRepository
from app.ingestion.ingest import DocumentIngestService, DocumentWorkAdmission
from app.ingestion.ocr import DocumentOcrService
from app.ingestion.ocr_providers.contracts import OcrParseResult
from app.observability.pipeline import PipelineTaskOutcome
from doc_processing.layout.artifacts.pdf_line_index import (
    PDF_LINE_INDEX_VERSION,
    build_pdf_line_index,
)
from doc_processing.layout.artifacts.ocr_content import CanonicalOcrContent
from tests.alignment_fixtures import alignment_source_fixture
from tests.app.documents.routes.document_enqueue_scenarios import (
    _document_status,
    _failed_ocr_document_for_retry,
    _legacy_ocr_document_for_retry,
    _request_extraction_config,
)
from tests.app.factories import AppTestFactory
from tests.app.ingestion.document_ocr.scenarios import _FakeProvider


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


async def test_retry_document_ocr_requeues_failed_document(
    client,
    app_factory: AppTestFactory,
    session_factory,
    pdf_bytes: bytes,
    captured_document_tasks,
) -> None:
    _, document_id = await _failed_ocr_document_for_retry(app_factory, pdf_bytes)

    response = await client.post(
        f"/api/v1/documents/{document_id}/ocr/retry",
        headers={REQUEST_ID_HEADER: "req_retry_parent"},
        json=_request_extraction_config("retry-key"),
    )

    assert response.status_code == 202
    assert response.content == b""
    assert len(captured_document_tasks.ocr_calls) == 1
    model_ref = captured_document_tasks.ocr_calls[0].extraction_model_ref
    assert model_ref == "openai:route-test-model"
    assert captured_document_tasks.ocr_calls[0].parent_request_id == "req_retry_parent"
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        assert captured_document_tasks.ocr_calls[0].expected_generation_id == str(
            document.pipeline_generation_id
        )
    assert captured_document_tasks.ocr_payloads() == [(str(document_id), model_ref)]


async def test_retry_document_ocr_queues_uploaded_document(
    client,
    app_factory: AppTestFactory,
    session_factory,
    pdf_bytes: bytes,
    captured_document_tasks,
) -> None:
    _, document_id = await app_factory.create_project_with_document(
        status=DocumentStatus.uploaded
    )
    await app_factory.add_artifact(document_id, source_pdf=pdf_bytes)

    response = await client.post(
        f"/api/v1/documents/{document_id}/ocr/retry",
        json=_request_extraction_config("initial-processing-key"),
    )

    assert response.status_code == 202
    assert response.content == b""
    assert len(captured_document_tasks.ocr_calls) == 1
    async with session_factory() as session:
        document = await session.get(Document, document_id)
    assert document is not None
    assert document.status == DocumentStatus.ocr_pending
    assert captured_document_tasks.ocr_calls[0].expected_generation_id == str(
        document.pipeline_generation_id
    )


async def test_retry_document_ocr_commits_pending_state_before_dispatch(
    client,
    app_factory: AppTestFactory,
    pdf_bytes: bytes,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, document_id = await _failed_ocr_document_for_retry(app_factory, pdf_bytes)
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
        assert dispatched_document.status == DocumentStatus.ocr_pending
        assert expected_generation_id == (dispatched_document.pipeline_generation_id)
        observed_dispatches.append(
            (
                str(dispatched_document_id),
                extraction_config_reference,
                parent_request_id,
            )
        )

    monkeypatch.setattr(
        "app.document_pipeline.dispatch.CeleryDocumentPipelinePublisher.dispatch_ocr",
        observe_dispatch,
    )

    response = await client.post(
        f"/api/v1/documents/{document_id}/ocr/retry",
        headers={REQUEST_ID_HEADER: "req_retry_commit_visibility"},
        json=_request_extraction_config("retry-commit-key"),
    )

    assert response.status_code == 202
    assert response.content == b""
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

    assert [first.status_code, second.status_code] == [202, 202]
    assert first.content == second.content == b""
    assert len(captured_document_tasks.ocr_calls) == 1


async def test_retry_document_ocr_repairs_legacy_settled_document(
    client,
    app_factory: AppTestFactory,
    session_factory,
    pdf_bytes: bytes,
    captured_document_tasks,
) -> None:
    _, document_id = await _legacy_ocr_document_for_retry(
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

    assert response.status_code == 202
    assert response.content == b""
    assert len(captured_document_tasks.ocr_calls) == 1
    call = captured_document_tasks.ocr_calls[0]
    assert call.extraction_model_ref == "openai:route-test-model"
    assert call.parent_request_id == "req_legacy_ocr_repair"
    assert captured_document_tasks.ocr_payloads() == [
        (str(document_id), call.extraction_model_ref)
    ]


async def test_retry_document_ocr_repairs_complete_older_line_index_in_same_generation(
    client,
    app_factory: AppTestFactory,
    session_factory,
    captured_document_tasks,
) -> None:
    source_fixture = alignment_source_fixture("Repaired mapped text.")
    expected_line_index = build_pdf_line_index(source_fixture.source_pdf).to_payload()
    _, document_id = await app_factory.create_project_with_ocr_document(
        source_pdf=source_fixture.source_pdf,
        ocr_markdown=source_fixture.markdown_text,
        ocr_blocks_json=source_fixture.ocr_blocks,
    )
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        artifact = await session.get(DocumentArtifact, document_id)
        assert document is not None
        assert artifact is not None
        assert artifact.pdf_line_index_json == expected_line_index
        generation_id = document.pipeline_generation_id
        built = await AlignmentIndexRebuilder().rebuild_document_alignment(
            document_id=document_id,
            session=session,
            commit_on_success=False,
        )
        assert built.page_count == 1
        legacy_page = await session.get(
            DocumentAlignmentPage,
            {"document_id": document_id, "page_index": 0},
        )
        assert legacy_page is not None
        legacy_page.alignment_json = {
            **legacy_page.alignment_json,
            "pipeline_generation_id": str(uuid4()),
        }
        legacy_line_index = deepcopy(expected_line_index)
        assert legacy_line_index["lines"]
        legacy_line_index["lines"][0]["norm"] = "legacy normalization sentinel"
        artifact.pdf_line_index_json = legacy_line_index
        artifact.pdf_line_index_version = PDF_LINE_INDEX_VERSION - 1
        await session.commit()

    response = await client.post(
        f"/api/v1/documents/{document_id}/ocr/retry",
        json=_request_extraction_config("old-line-index-key"),
    )

    assert response.status_code == 202
    assert response.content == b""
    assert len(captured_document_tasks.ocr_calls) == 1
    call = captured_document_tasks.ocr_calls[0]
    assert call.expected_generation_id == str(generation_id)

    class _RepairProvider(_FakeProvider):
        async def parse_pdf(self, source_pdf: bytes) -> OcrParseResult:
            assert source_pdf == source_fixture.source_pdf
            return OcrParseResult(
                content=CanonicalOcrContent(
                    markdown=source_fixture.markdown_text,
                    blocks=source_fixture.ocr_blocks,
                )
            )

    outcome = await DocumentOcrService(
        session_factory,
        provider=_RepairProvider(),
        settings=get_settings(),
    ).process_document(
        document_id,
        expected_generation_id=generation_id,
    )
    assert outcome is PipelineTaskOutcome.COMPLETED

    async with session_factory() as session:
        document = await session.get(Document, document_id)
        artifact = await session.get(DocumentArtifact, document_id)
        pages = list(
            (
                await session.scalars(
                    select(DocumentAlignmentPage)
                    .where(DocumentAlignmentPage.document_id == document_id)
                    .order_by(DocumentAlignmentPage.page_index.asc())
                )
            ).all()
        )
        read_source = await DocumentsRepository(session).get_alignment_read_source(
            document_id
        )
        assert read_source is not None
        selection_index = await AlignmentIndexReader().require_current_alignment_index(
            source=read_source,
            page_indices={0},
            session=session,
        )

    assert document is not None
    assert artifact is not None
    assert document.pipeline_generation_id == generation_id
    assert document.status is DocumentStatus.ocr_ready
    assert artifact.pdf_line_index_version == PDF_LINE_INDEX_VERSION
    assert artifact.pdf_line_index_json == expected_line_index
    assert pages
    assert {page.pipeline_generation_id for page in pages} == {generation_id}
    assert all("pipeline_generation_id" not in page.alignment_json for page in pages)
    assert [line.text for line in selection_index.lines] == [
        source_fixture.markdown_text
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

    response = await client.post(
        f"/api/v1/documents/{document_id}/ocr/retry",
        json=_request_extraction_config("nonretryable-key"),
    )

    assert response.status_code == 409
    assert response.json()["error"]["code"] == "document_ocr_retry_not_allowed"
    assert captured_document_tasks.ocr_calls == []


@pytest.mark.parametrize(
    "invalid_kind",
    [
        "partial",
        "unsupported_version",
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
        elif invalid_kind == "invalid_payload":
            artifact.pdf_line_index_json = {  # type: ignore[assignment]
                "pages": "invalid"
            }
        else:
            artifact.pdf_line_index_json = JSON.NULL  # type: ignore[assignment]
            artifact.pdf_line_index_version = None
        await session.commit()

    response = await client.post(
        f"/api/v1/documents/{document_id}/ocr/retry",
        json=_request_extraction_config("invalid-line-index-key"),
    )

    assert response.status_code == 409
    assert response.json()["error"]["code"] == "document_ocr_retry_not_allowed"
    assert captured_document_tasks.ocr_calls == []


async def test_retry_document_ocr_preserves_missing_document_error(
    client,
    captured_document_tasks,
) -> None:
    response = await client.post(
        f"/api/v1/documents/{uuid4()}/ocr/retry",
        json=_request_extraction_config("missing-document-key"),
    )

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

    response = await client.post(
        f"/api/v1/documents/{document_id}/ocr/retry",
        json=_request_extraction_config("missing-pdf-key"),
    )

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


async def test_retry_document_ocr_rejects_legacy_request_credentials(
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
        ["body", "api_key"],
    ]
