from __future__ import annotations

import asyncio
from unittest.mock import Mock
from uuid import uuid4

import pytest
from sqlalchemy import select

from app.core.config import PipelineDiagnosticDetail
from app.core.request_id import REQUEST_ID_HEADER
from app.document_pipeline.exceptions import DocumentPipelineDispatchError
from app.documents.enums import DocumentStatus, RAGIndexingState
from app.documents.models import Document, DocumentArtifact
from app.ingestion.ingest import record_rag_admission
from app.observability.models import ObservabilityEvent
from app.rag.dispatch import DurableAdmittedRAGPhaseDispatcher
from app.rag.models import DocumentChunk
from app.rag.ownership import RAGWorkRepository
from doc_processing.layout.artifacts.pdf_line_index import PDF_LINE_INDEX_VERSION
from tests.app.documents.routes.document_enqueue_scenarios import (
    _document_status,
    _rag_failed_document_for_retry,
)
from tests.app.factories import AppTestFactory


async def test_record_rag_admission_off_skips_event_construction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    event_factory = Mock(
        side_effect=AssertionError("off mode must not construct a diagnostic event")
    )
    monkeypatch.setattr(
        "app.ingestion.ingest.DiagnosticEvent",
        event_factory,
    )
    session_factory = Mock()

    await record_rag_admission(
        session_factory,
        Mock(pipeline_diagnostic_detail=PipelineDiagnosticDetail.OFF),
        document_id=uuid4(),
        request_id="req-off",
        admission=Mock(),
        celery_task_id="rag-task",
    )

    event_factory.assert_not_called()
    session_factory.assert_not_called()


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
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        assert captured_document_tasks.rag_calls[0].expected_generation_id == str(
            document.pipeline_generation_id
        )
        assert captured_document_tasks.rag_calls[0].run_token == str(
            document.rag_indexing_run_token
        )


async def test_retry_document_rag_explicitly_replaces_existing_admission(
    app,
    client,
    app_factory: AppTestFactory,
    session_factory,
    pdf_bytes: bytes,
    captured_document_tasks,
) -> None:
    app.state.settings = app.state.settings.model_copy(
        update={"diagnostic_event_persistence_enabled": True}
    )
    _, document_id = await _rag_failed_document_for_retry(
        app_factory, session_factory, pdf_bytes
    )

    first = await client.post(
        f"/api/v1/documents/{document_id}/rag/retry",
        headers={REQUEST_ID_HEADER: "req-rag-resumed"},
    )
    second = await client.post(
        f"/api/v1/documents/{document_id}/rag/retry",
        headers={REQUEST_ID_HEADER: "req-rag-joined"},
    )

    assert first.status_code == second.status_code == 200
    assert first.json()["status"] == second.json()["status"] == "chunks_pending"
    assert captured_document_tasks.rag_payloads() == [
        str(document_id),
        str(document_id),
    ]
    async with session_factory() as session:
        events = list(
            await session.scalars(
                select(ObservabilityEvent)
                .where(
                    ObservabilityEvent.correlation_json["document_id"].as_string()
                    == str(document_id),
                    ObservabilityEvent.event_type.like(
                        "document_pipeline.rag.admission.%"
                    ),
                )
                .order_by(ObservabilityEvent.created_at)
            )
        )
    assert [
        (event.status, event.correlation_json.get("request_id")) for event in events
    ] == [
        ("resumed", "req-rag-resumed"),
        ("resumed", "req-rag-joined"),
    ]
    assert events[0].payload_json is not None
    assert events[0].payload_json["run_token"] != events[1].payload_json["run_token"]
    assert captured_document_tasks.rag_calls[0].run_token != (
        captured_document_tasks.rag_calls[1].run_token
    )


async def test_concurrent_explicit_rag_resumes_each_publish_a_new_token(
    client,
    app_factory: AppTestFactory,
    session_factory,
    pdf_bytes: bytes,
    captured_document_tasks,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, document_id = await _rag_failed_document_for_retry(
        app_factory, session_factory, pdf_bytes
    )
    original_admit = RAGWorkRepository.resume
    admission_gate = asyncio.Event()
    release_admission = asyncio.Event()
    arrival_lock = asyncio.Lock()
    admission_callers: set[asyncio.Task] = set()

    async def gated_admit(self, *args, **kwargs):
        caller = asyncio.current_task()
        assert caller is not None
        async with arrival_lock:
            admission_callers.add(caller)
            if len(admission_callers) == 2:
                admission_gate.set()
        await release_admission.wait()
        return await original_admit(self, *args, **kwargs)

    monkeypatch.setattr(RAGWorkRepository, "resume", gated_admit)

    first_request = asyncio.create_task(
        client.post(f"/api/v1/documents/{document_id}/rag/retry")
    )
    second_request = asyncio.create_task(
        client.post(f"/api/v1/documents/{document_id}/rag/retry")
    )
    try:
        await asyncio.wait_for(admission_gate.wait(), timeout=10)
    finally:
        release_admission.set()

    first, second = await asyncio.gather(first_request, second_request)

    assert first.status_code == second.status_code == 200
    assert len(admission_callers) == 2
    assert captured_document_tasks.rag_payloads() == [
        str(document_id),
        str(document_id),
    ]


async def test_retry_replaces_after_admission_commit_before_dispatch_publication(
    client,
    app_factory: AppTestFactory,
    session_factory,
    pdf_bytes: bytes,
    captured_document_tasks,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, document_id = await _rag_failed_document_for_retry(
        app_factory, session_factory, pdf_bytes
    )
    original_enqueue = DurableAdmittedRAGPhaseDispatcher.dispatch
    first_dispatch_boundary = asyncio.Event()
    release_dispatch = asyncio.Event()
    dispatch_arrivals = 0

    async def gated_enqueue(self, admission, *, parent_request_id):
        nonlocal dispatch_arrivals
        dispatch_arrivals += 1
        first_dispatch_boundary.set()
        await release_dispatch.wait()
        return await original_enqueue(
            self,
            admission,
            parent_request_id=parent_request_id,
        )

    monkeypatch.setattr(
        DurableAdmittedRAGPhaseDispatcher,
        "dispatch",
        gated_enqueue,
    )

    first_request = asyncio.create_task(
        client.post(f"/api/v1/documents/{document_id}/rag/retry")
    )
    await asyncio.wait_for(first_dispatch_boundary.wait(), timeout=10)
    second_request = asyncio.create_task(
        client.post(f"/api/v1/documents/{document_id}/rag/retry")
    )
    while dispatch_arrivals < 2:
        await asyncio.sleep(0)
    release_dispatch.set()

    first, second = await asyncio.gather(first_request, second_request)

    assert first.status_code == second.status_code == 200
    assert dispatch_arrivals == 2
    assert captured_document_tasks.rag_payloads() == [
        str(document_id),
        str(document_id),
    ]


@pytest.mark.parametrize(
    "status",
    [
        DocumentStatus.chunks_pending,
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
        document.rag_indexing_state = None
        document.rag_indexing_run_token = None
        await session.commit()

    response = await client.post(f"/api/v1/documents/{document_id}/rag/retry")

    assert response.status_code == 409
    assert response.json()["error"]["code"] == "document_rag_retry_not_allowed"
    assert captured_document_tasks.rag_calls == []


async def test_retry_document_rag_resumes_interrupted_indexing_progress(
    client,
    app_factory: AppTestFactory,
    session_factory,
    pdf_bytes: bytes,
    captured_document_tasks,
) -> None:
    _, document_id = await _rag_failed_document_for_retry(
        app_factory, session_factory, pdf_bytes
    )
    progress = {
        "phase": "embedding",
        "completed": 100,
        "total": 2_000,
        "unit": "chunks",
        "message": None,
    }
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        document.status = DocumentStatus.indexing_pending
        document.processing_progress_json = progress
        document.rag_indexing_state = RAGIndexingState.interrupted
        document.rag_indexing_run_token = uuid4()
        await session.commit()

    response = await client.post(f"/api/v1/documents/{document_id}/rag/retry")

    assert response.status_code == 200
    assert response.json()["status"] == "chunks_pending"
    assert response.json()["processing_progress"] == progress
    assert captured_document_tasks.rag_payloads() == [str(document_id)]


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
        document.status = DocumentStatus.statements_ready
        admission = await RAGWorkRepository(session).admit_prepared_handoff(
            document_id,
            expected_generation_id=document.pipeline_generation_id,
        )
        assert admission is not None
        document.status = DocumentStatus.indexing_failed
        document.rag_indexing_state = RAGIndexingState.interrupted
        await session.commit()

    response = await client.post(f"/api/v1/documents/{document_id}/rag/retry")

    assert response.status_code == 200
    assert response.json()["status"] == "chunks_pending"
    assert captured_document_tasks.rag_payloads() == [str(document_id)]


@pytest.mark.parametrize(
    "status",
    [DocumentStatus.ocr_ready, DocumentStatus.indexing_failed],
)
async def test_retry_document_rag_rejects_status_only_document(
    client,
    app_factory: AppTestFactory,
    session_factory,
    pdf_bytes: bytes,
    captured_document_tasks,
    status: DocumentStatus,
) -> None:
    _, document_id = await app_factory.create_project_with_ocr_document(
        source_pdf=pdf_bytes
    )
    progress = {
        "phase": "embedding",
        "completed": 1,
        "total": 2,
        "unit": "chunks",
        "message": None,
    }
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        document.status = status
        document.rag_embedding_plan_key = "a" * 64
        document.processing_progress_json = progress
        session.add(
            DocumentChunk(
                document_id=document_id,
                chunk_id="preserved",
                text="Preserved",
                search_text="preserved",
                embedding=[1.0] * 1024,
            )
        )
        await session.commit()

    response = await client.post(f"/api/v1/documents/{document_id}/rag/retry")

    assert response.status_code == 409
    assert response.json()["error"]["code"] == "document_rag_retry_not_allowed"
    assert captured_document_tasks.rag_calls == []
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        chunk = await session.scalar(
            select(DocumentChunk).where(DocumentChunk.document_id == document_id)
        )
        assert document is not None
        assert document.rag_indexing_state is None
        assert document.rag_indexing_run_token is None
        assert document.rag_embedding_plan_key == "a" * 64
        assert document.processing_progress_json == progress
        assert chunk is not None
        assert chunk.embedding is not None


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
    ["missing_payload", "unsupported_version"],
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
