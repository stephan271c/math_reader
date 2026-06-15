from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

import pytest
from sqlalchemy import select

from app.document_pipeline.state import (
    DocumentPipelineStateService,
    statement_extraction_progress,
)
import app.document_pipeline.tasks as pipeline_tasks
from app.document_pipeline.tasks import (
    process_document_rag_task,
    process_document_statements,
)
from app.documents.enums import DocumentStatus
from app.documents.models import Document, DocumentArtifact
from app.ingestion.extraction_config_handoff import (
    ExtractionConfigReference,
)
from app.ingestion.models import ExtractionPipelineConfigRecord
from app.observability.contracts import CorrelationSnapshot
from app.observability.pipeline import EnqueuedPipelineTask
from app.observability.models import ObservabilityEvent
from app.rag.models import DocumentChunk
from app.statement_index.sanitization import AppResolvedStatements
from tests.ocr_fixtures import canonical_ocr_payload


async def _seed_document(
    session_factory, document_id: UUID, *, status: DocumentStatus
) -> None:
    async with session_factory() as session:
        document = Document(
            id=document_id,
            title="Doc",
            original_filename="doc.pdf",
            content_type="application/pdf",
            file_size=15,
            checksum_sha256="a" * 64,
            status=status,
        )
        artifact = DocumentArtifact(
            document_id=document_id,
            source_pdf=b"%PDF-1.4 fake",
            ocr_markdown="# Parsed OCR",
            ocr_blocks_json=canonical_ocr_payload("Parsed OCR", index=1),
        )
        session.add(document)
        session.add(artifact)
        await session.commit()


def _rag_dispatch(document_id: UUID | str) -> EnqueuedPipelineTask:
    return EnqueuedPipelineTask(
        pipeline_phase="rag",
        document_id=document_id,
        celery_task_id="rag-task-id",
        parent_request_id="req_parent",
    )


async def test_run_document_statements_task_uses_task_scoped_session_factory(
    session_factory,
    monkeypatch,
) -> None:
    document_id = uuid4()
    await _seed_document(session_factory, document_id, status=DocumentStatus.ocr_ready)
    captured: dict[str, object] = {"entries": 0, "exits": 0}

    @asynccontextmanager
    async def fake_context():
        captured["entries"] += 1
        try:
            yield session_factory
        finally:
            captured["exits"] += 1

    class _FakeService:
        def __init__(self, session_factory_arg) -> None:
            captured["service_factory"] = session_factory_arg
            self.session_factory = session_factory_arg

        async def run_statement_extraction(
            self,
            *,
            document_id: UUID,
            config,
            extraction_payloads=None,
            force_refresh=False,
            correlation=None,
        ):
            captured["document_id"] = document_id
            captured["config_model"] = config.extraction.model
            captured["service_correlation"] = correlation
            async with self.session_factory() as session:
                document = await session.get(Document, document_id)
                assert document is not None
                captured["status_when_service_called"] = document.status
            return {"resolved_statements": {"statements": [], "summary": {}}}

    def fail_get_session_factory():
        raise AssertionError("global factory was reused")

    monkeypatch.setattr(
        "app.document_pipeline.tasks.task_session_factory_context", fake_context
    )
    monkeypatch.setattr(
        "app.document_pipeline.tasks.get_session_factory", fail_get_session_factory
    )
    monkeypatch.setattr(
        "app.document_pipeline.tasks.StatementExtractionService", _FakeService
    )

    async def fake_enqueue_document_rag(
        queued_document_id, *, parent_request_id
    ) -> EnqueuedPipelineTask:
        captured.update(
            {
                "queued_document_id": queued_document_id,
                "queued_parent_request_id": parent_request_id,
            }
        )
        return _rag_dispatch(queued_document_id)

    monkeypatch.setattr(
        "app.document_pipeline.dispatch.async_enqueue_document_rag",
        fake_enqueue_document_rag,
    )

    extraction_config_id = await _create_extraction_config_record(
        session_factory,
        document_id=document_id,
        api_key="frontend-key",
        model="openrouter/owl-alpha",
        provider="openrouter",
        base_url="https://openrouter.ai/api/v1",
        chunk_limit=10000,
    )

    await pipeline_tasks._run_document_statements_task(
        str(document_id),
        _database_reference(extraction_config_id),
        correlation=CorrelationSnapshot(
            document_id=document_id,
            pipeline_phase="statement_extraction",
            parent_request_id="req_parent",
        ),
    )

    assert captured["entries"] == 1
    assert captured["exits"] == 1
    assert captured["service_factory"] is session_factory
    assert captured["document_id"] == document_id
    assert captured["config_model"] == "openrouter/owl-alpha"
    assert captured["service_correlation"] == CorrelationSnapshot(
        document_id=document_id,
        pipeline_phase="statement_extraction",
        parent_request_id="req_parent",
    )
    assert captured["status_when_service_called"] == DocumentStatus.statements_pending
    assert captured["queued_document_id"] == document_id
    assert captured["queued_parent_request_id"] == "req_parent"

    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        assert document.status == DocumentStatus.statements_pending


async def test_process_document_statements_task_delegates_config_and_enqueues_rag(
    session_factory,
    monkeypatch,
) -> None:
    document_id = uuid4()
    await _seed_document(session_factory, document_id, status=DocumentStatus.ocr_ready)
    captured: dict[str, object] = {}

    class _FakeService:
        def __init__(self, session_factory_arg) -> None:
            self.session_factory = session_factory_arg

        async def run_statement_extraction(
            self,
            *,
            document_id: UUID,
            config,
            extraction_payloads=None,
            force_refresh=False,
            correlation=None,
        ):
            captured["document_id"] = document_id
            captured["chunk_limit"] = config.extraction_chunk_limit
            captured["api_key"] = config.extraction.api_key
            captured["model"] = config.extraction.model
            async with self.session_factory() as session:
                document = await session.get(Document, document_id)
                assert document is not None
                captured["status_when_service_called"] = document.status
            async with self.session_factory() as session:
                await DocumentPipelineStateService(session).update_status(
                    document_id, DocumentStatus.chunks_pending
                )
                await session.commit()
            return {"resolved_statements": {"statements": [], "summary": {}}}

    monkeypatch.setattr(
        "app.document_pipeline.tasks.get_session_factory", lambda: session_factory
    )
    monkeypatch.setattr(
        "app.document_pipeline.tasks.StatementExtractionService", _FakeService
    )

    class _ApplyAsyncResult:
        id = "rag-task-id"

    def fake_apply_async(*, args, queue, headers):
        captured.update(
            {
                "queued_document_id": UUID(args[0]),
                "rag_queue": queue,
                "rag_headers": headers,
            }
        )
        return _ApplyAsyncResult()

    monkeypatch.setattr(process_document_rag_task, "apply_async", fake_apply_async)

    extraction_config_id = await _create_extraction_config_record(
        session_factory,
        document_id=document_id,
        api_key="frontend-key",
        model="openrouter/owl-alpha",
        provider="openrouter",
        base_url="https://openrouter.ai/api/v1",
        chunk_limit=10000,
    )
    await process_document_statements(
        str(document_id), _database_reference(extraction_config_id)
    )

    assert captured["document_id"] == document_id
    assert captured["chunk_limit"] == 10000
    assert captured["api_key"] == "frontend-key"
    assert captured["model"] == "openrouter/owl-alpha"
    assert captured["status_when_service_called"] == DocumentStatus.statements_pending
    assert captured["queued_document_id"] == document_id
    assert captured["rag_queue"] == "math_reader.ocr"
    assert captured["rag_headers"] == {}

    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        assert document.status == DocumentStatus.chunks_pending
        events = (
            await session.scalars(
                select(ObservabilityEvent).where(
                    ObservabilityEvent.document_id == document_id,
                    ObservabilityEvent.pipeline_phase == "rag",
                )
            )
        ).all()

    by_type = {event.event_type: event for event in events}
    event = by_type["document_pipeline.rag.enqueued"]
    assert event.status == "enqueued"
    assert event.celery_task_id == "rag-task-id"
    assert event.payload_json == {"status": "enqueued"}


async def test_process_document_statements_task_does_not_enqueue_rag_when_extraction_fails(
    session_factory,
    monkeypatch,
) -> None:
    document_id = uuid4()
    await _seed_document(session_factory, document_id, status=DocumentStatus.ocr_ready)
    captured: dict[str, object] = {}

    class _FailingService:
        def __init__(self, session_factory_arg) -> None:
            pass

        async def run_statement_extraction(
            self,
            *,
            document_id: UUID,
            config,
            extraction_payloads=None,
            force_refresh=False,
            correlation=None,
        ):
            raise RuntimeError("statement extraction failed")

    monkeypatch.setattr(
        "app.document_pipeline.tasks.get_session_factory", lambda: session_factory
    )
    monkeypatch.setattr(
        "app.document_pipeline.tasks.StatementExtractionService", _FailingService
    )

    async def fake_enqueue_document_rag(
        queued_document_id, *, parent_request_id
    ) -> None:
        captured.update({"queued_document_id": queued_document_id})

    monkeypatch.setattr(
        "app.document_pipeline.dispatch.async_enqueue_document_rag",
        fake_enqueue_document_rag,
    )

    extraction_config_id = await _create_extraction_config_record(
        session_factory,
        document_id=document_id,
        api_key="frontend-key",
        model="openrouter/owl-alpha",
        provider="openrouter",
        base_url="https://openrouter.ai/api/v1",
        chunk_limit=10000,
    )
    with pytest.raises(RuntimeError, match="statement extraction failed"):
        await process_document_statements(
            str(document_id), _database_reference(extraction_config_id)
        )

    assert "queued_document_id" not in captured
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        assert document.status == DocumentStatus.statement_failed


async def test_process_document_statements_task_preserves_failed_statement_progress(
    session_factory,
    monkeypatch,
) -> None:
    document_id = uuid4()
    await _seed_document(session_factory, document_id, status=DocumentStatus.ocr_ready)

    class _FailingService:
        def __init__(self, session_factory_arg) -> None:
            self.session_factory = session_factory_arg

        async def run_statement_extraction(
            self,
            *,
            document_id: UUID,
            config,
            extraction_payloads=None,
            force_refresh=False,
            correlation=None,
        ):
            async with self.session_factory() as session:
                await DocumentPipelineStateService(session).update_statement_progress(
                    document_id=document_id,
                    progress=statement_extraction_progress(completed=5, total=15),
                )
                await session.commit()
            raise RuntimeError("statement extraction failed")

    monkeypatch.setattr(
        "app.document_pipeline.tasks.get_session_factory", lambda: session_factory
    )
    monkeypatch.setattr(
        "app.document_pipeline.tasks.StatementExtractionService", _FailingService
    )

    extraction_config_id = await _create_extraction_config_record(
        session_factory,
        document_id=document_id,
        api_key="frontend-key",
        model="openrouter/owl-alpha",
        provider="openrouter",
        base_url="https://openrouter.ai/api/v1",
        chunk_limit=10000,
    )
    with pytest.raises(RuntimeError, match="statement extraction failed"):
        await process_document_statements(
            str(document_id), _database_reference(extraction_config_id)
        )

    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        assert document.status == DocumentStatus.statement_failed
        assert document.processing_progress_json == {
            "phase": "statement_extraction",
            "completed": 5,
            "total": 15,
            "unit": "parts",
            "message": None,
        }


async def test_process_document_statements_task_marks_failed_on_progress_persistence_failure(
    session_factory,
    monkeypatch,
) -> None:
    document_id = uuid4()
    await _seed_document(session_factory, document_id, status=DocumentStatus.ocr_ready)

    class _FailingProgressPersistenceService:
        def __init__(self, session_factory_arg) -> None:
            self.session_factory = session_factory_arg

        async def run_statement_extraction(
            self,
            *,
            document_id: UUID,
            config,
            extraction_payloads=None,
            force_refresh=False,
            correlation=None,
        ):
            raise RuntimeError("progress persistence failed")

    monkeypatch.setattr(
        "app.document_pipeline.tasks.get_session_factory", lambda: session_factory
    )
    monkeypatch.setattr(
        "app.document_pipeline.tasks.StatementExtractionService",
        _FailingProgressPersistenceService,
    )

    extraction_config_id = await _create_extraction_config_record(
        session_factory,
        document_id=document_id,
        api_key="frontend-key",
        model="openrouter/owl-alpha",
        provider="openrouter",
        base_url="https://openrouter.ai/api/v1",
        chunk_limit=10000,
    )
    with pytest.raises(RuntimeError, match="progress persistence failed"):
        await process_document_statements(
            str(document_id), _database_reference(extraction_config_id)
        )

    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        assert document.status == DocumentStatus.statement_failed
        assert document.processing_progress_json is None


async def test_process_document_statements_task_marks_failed_on_config_resolution_failure(
    session_factory,
    monkeypatch,
) -> None:
    document_id = uuid4()
    await _seed_document(session_factory, document_id, status=DocumentStatus.ocr_ready)
    monkeypatch.setattr(
        "app.document_pipeline.tasks.get_session_factory", lambda: session_factory
    )

    with pytest.raises(ValueError, match="requires an extraction config reference"):
        await process_document_statements(str(document_id), None)

    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        assert document.status == DocumentStatus.statement_failed


async def test_process_document_statements_task_marks_indexing_failed_when_rag_enqueue_fails(
    session_factory,
    monkeypatch,
) -> None:
    document_id = uuid4()
    await _seed_document(session_factory, document_id, status=DocumentStatus.ocr_ready)
    async with session_factory() as session:
        artifact = await session.get(DocumentArtifact, document_id)
        assert artifact is not None
        artifact.rag_manifest_json = {"chunk_count": 1, "source": "old"}
        session.add(
            DocumentChunk(
                document_id=document_id,
                chunk_id="chunk_001",
                text="Old chunk text.",
                search_text="old chunk text",
                statement_indices_json=[0],
            )
        )
        await session.commit()

    class _FakeService:
        def __init__(self, session_factory_arg) -> None:
            self.session_factory = session_factory_arg

        async def run_statement_extraction(
            self,
            *,
            document_id: UUID,
            config,
            extraction_payloads=None,
            force_refresh=False,
            correlation=None,
        ):
            payload = {"statements": [], "summary": {}}
            async with self.session_factory() as session:
                await DocumentPipelineStateService(session).store_statement_success(
                    document_id=document_id,
                    app_resolved_statements=AppResolvedStatements.from_pipeline_payload(
                        payload
                    ),
                    ocr_markdown="# Parsed OCR",
                )
                await session.commit()
            return {"resolved_statements": payload}

    async def fail_enqueue(document_id, *, parent_request_id) -> None:
        raise ConnectionError("Redis is unavailable.")

    monkeypatch.setattr(
        "app.document_pipeline.tasks.get_session_factory", lambda: session_factory
    )
    monkeypatch.setattr(
        "app.document_pipeline.tasks.StatementExtractionService", _FakeService
    )
    monkeypatch.setattr(
        "app.document_pipeline.dispatch.async_enqueue_document_rag", fail_enqueue
    )

    extraction_config_id = await _create_extraction_config_record(
        session_factory,
        document_id=document_id,
        api_key="frontend-key",
        model="openrouter/owl-alpha",
        provider="openrouter",
        base_url="https://openrouter.ai/api/v1",
        chunk_limit=10000,
    )
    try:
        await process_document_statements(
            str(document_id), _database_reference(extraction_config_id)
        )
    except ConnectionError as exc:
        assert str(exc) == "Redis is unavailable."
    else:
        raise AssertionError("Expected RAG enqueue failure to be re-raised.")

    async with session_factory() as session:
        document = await session.get(Document, document_id)
        artifact = await session.get(DocumentArtifact, document_id)
        chunk = await session.scalar(
            select(DocumentChunk).where(DocumentChunk.document_id == document_id)
        )
        assert document is not None
        assert artifact is not None
        assert document.status == DocumentStatus.indexing_failed
        assert artifact.rag_manifest_json is None
        assert chunk is None


async def _create_extraction_config_record(
    session_factory,
    *,
    document_id: UUID,
    api_key: str,
    model: str,
    provider: str,
    base_url: str,
    chunk_limit: int,
) -> str:
    async with session_factory() as session:
        record = ExtractionPipelineConfigRecord(
            document_id=document_id,
            source="request",
            api_key=api_key,
            model=model,
            provider=provider,
            base_url=base_url,
            chunk_limit=chunk_limit,
            expires_at=datetime.now(UTC) + timedelta(hours=1),
        )
        session.add(record)
        await session.commit()
        return str(record.id)


def _database_reference(config_id: str) -> dict[str, str]:
    return ExtractionConfigReference.database(UUID(config_id)).to_task_arg()
