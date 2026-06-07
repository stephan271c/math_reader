from __future__ import annotations

from contextlib import asynccontextmanager
from uuid import UUID, uuid4

import pytest
from pydantic import ValidationError
from sqlalchemy import select

from app.core.config import get_settings
from app.document_pipeline.state import (
    DocumentPipelineStateService,
    statement_extraction_progress,
)
from app.documents.models import Document, DocumentArtifact
from app.documents.enums import DocumentStatus
from app.ingestion.ocr import DocumentOcrService
import app.ingestion.tasks as ingestion_tasks
from app.observability.models import ObservabilityEvent
import app.rag.tasks as rag_tasks
from app.projects.models import Project, ProjectDocument
from app.rag.models import DocumentChunk
from app.rag.retrieval import RetrievalService
from app.rag.tasks import (
    enqueue_document_rag,
    process_document_rag,
    process_document_rag_task,
)
from app.ingestion.tasks import (
    enqueue_document_ocr,
    enqueue_document_statements,
    process_document_ocr_task,
    process_document_statements,
    process_document_statements_task,
)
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


def test_enqueue_document_ocr_uses_named_queue(monkeypatch) -> None:
    captured: dict[str, object] = {}

    def fake_apply_async(*, args, queue, headers):
        captured["args"] = args
        captured["queue"] = queue
        captured["headers"] = headers

    monkeypatch.setattr(process_document_ocr_task, "apply_async", fake_apply_async)
    monkeypatch.setattr(
        "app.ingestion.tasks.record_enqueued_pipeline_task",
        lambda *args, **kwargs: None,
    )

    document_id = uuid4()
    extraction_config = {
        "api_key": "test-key",
        "model": "test-model",
        "base_url": "https://example.test",
    }
    enqueue_document_ocr(document_id, extraction_config)

    assert captured["args"] == [str(document_id), extraction_config]
    assert captured["queue"] == "math_reader.ocr"
    assert captured["headers"] == {}


def test_enqueue_document_statements_uses_named_queue(monkeypatch) -> None:
    captured: dict[str, object] = {}

    def fake_apply_async(*, args, queue, headers):
        captured["args"] = args
        captured["queue"] = queue
        captured["headers"] = headers

    monkeypatch.setattr(
        process_document_statements_task, "apply_async", fake_apply_async
    )
    monkeypatch.setattr(
        "app.ingestion.tasks.record_enqueued_pipeline_task",
        lambda *args, **kwargs: None,
    )

    document_id = uuid4()
    extraction_config = {
        "api_key": "test-key",
        "model": "test-model",
        "base_url": "https://example.test",
    }
    enqueue_document_statements(document_id, extraction_config)

    assert captured["args"] == [str(document_id), extraction_config]
    assert captured["queue"] == "math_reader.ocr"
    assert captured["headers"] == {}


def test_enqueue_document_rag_uses_named_queue(monkeypatch) -> None:
    captured: dict[str, object] = {}

    def fake_apply_async(*, args, queue, headers):
        captured["args"] = args
        captured["queue"] = queue
        captured["headers"] = headers

    monkeypatch.setattr(process_document_rag_task, "apply_async", fake_apply_async)
    monkeypatch.setattr(
        "app.rag.tasks.record_enqueued_pipeline_task",
        lambda *args, **kwargs: None,
    )

    document_id = uuid4()
    enqueue_document_rag(document_id)

    assert captured["args"] == [str(document_id)]
    assert captured["queue"] == "math_reader.ocr"
    assert captured["headers"] == {}


@pytest.mark.parametrize(
    "env",
    [
        {},
        {"OCR_QUEUE_NAME": "legacy.documents"},
        {"DOCUMENT_PIPELINE_QUEUE_NAME": "pipeline.documents"},
        {
            "OCR_QUEUE_NAME": "legacy.documents",
            "DOCUMENT_PIPELINE_QUEUE_NAME": "pipeline.documents",
        },
    ],
)
def test_imported_task_modules_ignore_queue_env_vars(
    monkeypatch, env: dict[str, str]
) -> None:
    for env_name in ("OCR_QUEUE_NAME", "DOCUMENT_PIPELINE_QUEUE_NAME"):
        monkeypatch.delenv(env_name, raising=False)
    for env_name, value in env.items():
        monkeypatch.setenv(env_name, value)

    captured: dict[str, object] = {}

    def capture_ocr_task(*, args, queue, headers):
        captured["ocr_args"] = args
        captured["ocr_queue"] = queue
        captured["ocr_headers"] = headers

    def capture_statement_task(*, args, queue, headers):
        captured["statement_args"] = args
        captured["statement_queue"] = queue
        captured["statement_headers"] = headers

    def capture_rag_task(*, args, queue, headers):
        captured["rag_args"] = args
        captured["rag_queue"] = queue
        captured["rag_headers"] = headers

    monkeypatch.setattr(
        ingestion_tasks.process_document_ocr_task,
        "apply_async",
        capture_ocr_task,
    )
    monkeypatch.setattr(
        ingestion_tasks.process_document_statements_task,
        "apply_async",
        capture_statement_task,
    )
    monkeypatch.setattr(
        rag_tasks.process_document_rag_task, "apply_async", capture_rag_task
    )
    monkeypatch.setattr(
        "app.ingestion.tasks.record_enqueued_pipeline_task",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        "app.rag.tasks.record_enqueued_pipeline_task",
        lambda *args, **kwargs: None,
    )

    document_id = uuid4()
    extraction_config = {
        "api_key": "test-key",
        "model": "test-model",
        "base_url": "https://example.test",
    }
    ingestion_tasks.enqueue_document_ocr(document_id, extraction_config)
    enqueue_document_statements(document_id, extraction_config)
    enqueue_document_rag(document_id)

    assert captured == {
        "ocr_args": [str(document_id), extraction_config],
        "ocr_queue": "math_reader.ocr",
        "ocr_headers": {},
        "statement_args": [str(document_id), extraction_config],
        "statement_queue": "math_reader.ocr",
        "statement_headers": {},
        "rag_args": [str(document_id)],
        "rag_queue": "math_reader.ocr",
        "rag_headers": {},
    }


def test_pipeline_tasks_use_dedicated_time_limits() -> None:
    settings = get_settings()

    assert (
        process_document_statements_task.soft_time_limit
        == settings.statement_task_soft_time_limit_seconds
    )
    assert (
        process_document_statements_task.time_limit
        == settings.statement_task_time_limit_seconds
    )
    assert (
        process_document_rag_task.soft_time_limit
        == settings.rag_task_soft_time_limit_seconds
    )
    assert process_document_rag_task.time_limit == settings.rag_task_time_limit_seconds


def test_process_document_statements_task_delegates_to_scoped_runner(
    monkeypatch,
) -> None:
    captured: dict[str, object] = {}

    async def fake_run_document_statements_task(
        document_id: str,
        extraction_config: dict[str, object] | None = None,
        force_refresh: bool = False,
    ) -> None:
        captured["document_id"] = document_id
        captured["extraction_config"] = extraction_config
        captured["force_refresh"] = force_refresh

    monkeypatch.setattr(
        ingestion_tasks,
        "_run_document_statements_task",
        fake_run_document_statements_task,
    )

    document_id = str(uuid4())
    extraction_config = {"api_key": "key"}

    process_document_statements_task.run(document_id, extraction_config, True)

    assert captured["document_id"] == document_id
    assert captured["extraction_config"] is extraction_config
    assert captured["force_refresh"] is True


def test_process_document_rag_task_delegates_to_scoped_runner(
    monkeypatch,
) -> None:
    captured: dict[str, object] = {}

    async def fake_run_document_rag_task(document_id: str) -> None:
        captured["document_id"] = document_id

    monkeypatch.setattr(
        rag_tasks,
        "_run_document_rag_task",
        fake_run_document_rag_task,
    )

    document_id = str(uuid4())
    process_document_rag_task.run(document_id)

    assert captured == {"document_id": document_id}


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
            self, *, document_id: UUID, config, extraction_payloads=None
        ):
            captured["document_id"] = document_id
            captured["config_model"] = config.extraction.model
            async with self.session_factory() as session:
                document = await session.get(Document, document_id)
                assert document is not None
                captured["status_when_service_called"] = document.status
            return {"resolved_statements": {"statements": [], "summary": {}}}

    def fail_get_session_factory():
        raise AssertionError("global factory was reused")

    monkeypatch.setattr(
        "app.ingestion.tasks.task_session_factory_context", fake_context
    )
    monkeypatch.setattr(
        "app.ingestion.tasks.get_session_factory", fail_get_session_factory
    )
    monkeypatch.setattr("app.ingestion.tasks.StatementExtractionService", _FakeService)

    async def fake_enqueue_document_rag(queued_document_id) -> None:
        captured.update({"queued_document_id": queued_document_id})

    monkeypatch.setattr(
        "app.ingestion.tasks.async_enqueue_document_rag",
        fake_enqueue_document_rag,
    )

    extraction_config = {
        "api_key": "frontend-key",
        "model": "openrouter/owl-alpha",
        "provider": "openrouter",
        "base_url": "https://openrouter.ai/api/v1",
        "chunk_limit": 10000,
    }

    await ingestion_tasks._run_document_statements_task(
        str(document_id), extraction_config
    )

    assert captured["entries"] == 1
    assert captured["exits"] == 1
    assert captured["service_factory"] is session_factory
    assert captured["document_id"] == document_id
    assert captured["config_model"] == "openrouter/owl-alpha"
    assert captured["status_when_service_called"] == DocumentStatus.statements_pending
    assert captured["queued_document_id"] == document_id

    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        assert document.status == DocumentStatus.statements_pending


async def test_run_document_rag_task_uses_task_scoped_session_factory(
    session_factory,
    monkeypatch,
) -> None:
    document_id = uuid4()
    await _seed_document(
        session_factory, document_id, status=DocumentStatus.statements_ready
    )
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

        async def run_rag_chunking(self, *, document_id: UUID, config):
            captured["document_id"] = document_id
            captured["config_type"] = type(config).__name__
            async with self.session_factory() as session:
                document = await session.get(Document, document_id)
                assert document is not None
                captured["status_when_service_called"] = document.status
            return {"rag_manifest": {"chunk_count": 0}, "chunks": []}

    def fail_get_session_factory():
        raise AssertionError("global factory was reused")

    monkeypatch.setattr("app.rag.tasks.task_session_factory_context", fake_context)
    monkeypatch.setattr("app.rag.tasks.get_session_factory", fail_get_session_factory)
    monkeypatch.setattr("app.rag.tasks.RAGIndexingService", _FakeService)

    await rag_tasks._run_document_rag_task(str(document_id))

    assert captured["entries"] == 1
    assert captured["exits"] == 1
    assert captured["service_factory"] is session_factory
    assert captured["document_id"] == document_id
    assert captured["config_type"] == "RAGChunkingConfig"
    assert captured["status_when_service_called"] == DocumentStatus.indexing_pending

    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        assert document.status == DocumentStatus.indexing_pending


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
            self, *, document_id: UUID, config, extraction_payloads=None
        ):
            captured["document_id"] = document_id
            captured["chunk_limit"] = config.extraction_chunk_limit
            captured["api_key"] = config.extraction.api_key
            captured["model"] = config.extraction.model
            captured["custom_llm_provider"] = config.extraction.custom_llm_provider
            captured["base_url"] = config.extraction.base_url
            captured["reasoning_effort"] = config.extraction.reasoning_effort
            captured["concurrency"] = config.extraction.concurrency
            captured["delay_seconds"] = config.extraction.delay_seconds
            captured["delay_after_request"] = config.extraction.delay_after_request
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
        "app.ingestion.tasks.get_session_factory", lambda: session_factory
    )
    monkeypatch.setattr("app.ingestion.tasks.StatementExtractionService", _FakeService)

    async def fake_enqueue_document_rag(queued_document_id) -> None:
        captured.update({"queued_document_id": queued_document_id})

    monkeypatch.setattr(
        "app.ingestion.tasks.async_enqueue_document_rag",
        fake_enqueue_document_rag,
    )

    extraction_config = {
        "api_key": "frontend-key",
        "model": "openrouter/owl-alpha",
        "provider": "openrouter",
        "base_url": "https://openrouter.ai/api/v1",
        "chunk_limit": 10000,
        "reasoning_effort": "high",
    }
    await process_document_statements(str(document_id), extraction_config)

    assert captured["document_id"] == document_id
    assert captured["chunk_limit"] == 10000
    assert captured["api_key"] == "frontend-key"
    assert captured["model"] == "openrouter/owl-alpha"
    assert captured["custom_llm_provider"] == "openrouter"
    assert captured["base_url"] == "https://openrouter.ai/api/v1"
    assert captured["reasoning_effort"] == "high"
    assert captured["concurrency"] == 1
    assert captured["delay_seconds"] == 0.0
    assert captured["delay_after_request"] == 0.0
    assert captured["status_when_service_called"] == DocumentStatus.statements_pending
    assert captured["queued_document_id"] == document_id

    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        assert document.status == DocumentStatus.chunks_pending
        events = (
            await session.scalars(
                select(ObservabilityEvent).where(
                    ObservabilityEvent.document_id == document_id,
                    ObservabilityEvent.pipeline_phase == "statement_extraction",
                )
            )
        ).all()

    by_type = {event.event_type: event for event in events}
    assert "document_pipeline.statement_extraction.rag_enqueue.attempted" in by_type
    assert "document_pipeline.statement_extraction.rag_enqueue.succeeded" in by_type
    assert (
        by_type[
            "document_pipeline.statement_extraction.rag_enqueue.succeeded"
        ].duration_ms
        is not None
    )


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
            self, *, document_id: UUID, config, extraction_payloads=None
        ):
            raise RuntimeError("statement extraction failed")

    monkeypatch.setattr(
        "app.ingestion.tasks.get_session_factory", lambda: session_factory
    )
    monkeypatch.setattr(
        "app.ingestion.tasks.StatementExtractionService", _FailingService
    )

    async def fake_enqueue_document_rag(queued_document_id) -> None:
        captured.update({"queued_document_id": queued_document_id})

    monkeypatch.setattr(
        "app.ingestion.tasks.async_enqueue_document_rag",
        fake_enqueue_document_rag,
    )

    extraction_config = {
        "api_key": "frontend-key",
        "model": "openrouter/owl-alpha",
        "provider": "openrouter",
        "base_url": "https://openrouter.ai/api/v1",
        "chunk_limit": 10000,
    }
    with pytest.raises(RuntimeError, match="statement extraction failed"):
        await process_document_statements(str(document_id), extraction_config)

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
            self, *, document_id: UUID, config, extraction_payloads=None
        ):
            async with self.session_factory() as session:
                await DocumentPipelineStateService(session).update_statement_progress(
                    document_id=document_id,
                    progress=statement_extraction_progress(completed=5, total=15),
                )
                await session.commit()
            raise RuntimeError("statement extraction failed")

    monkeypatch.setattr(
        "app.ingestion.tasks.get_session_factory", lambda: session_factory
    )
    monkeypatch.setattr(
        "app.ingestion.tasks.StatementExtractionService", _FailingService
    )

    extraction_config = {
        "api_key": "frontend-key",
        "model": "openrouter/owl-alpha",
        "provider": "openrouter",
        "base_url": "https://openrouter.ai/api/v1",
        "chunk_limit": 10000,
    }
    with pytest.raises(RuntimeError, match="statement extraction failed"):
        await process_document_statements(str(document_id), extraction_config)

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


async def test_process_document_statements_task_marks_failed_on_invalid_config(
    session_factory,
    monkeypatch,
) -> None:
    document_id = uuid4()
    await _seed_document(session_factory, document_id, status=DocumentStatus.ocr_ready)
    monkeypatch.setattr(
        "app.ingestion.tasks.get_session_factory", lambda: session_factory
    )

    try:
        await process_document_statements(
            str(document_id),
            {"model": "test-model", "base_url": "https://example.test"},
        )
    except ValidationError as exc:
        assert "api_key" in str(exc)
    else:
        raise AssertionError("Expected invalid extraction config to be re-raised.")

    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        assert document.status == DocumentStatus.statement_failed


async def test_process_document_statements_task_marks_failed_on_missing_base_url(
    session_factory,
    monkeypatch,
) -> None:
    document_id = uuid4()
    await _seed_document(session_factory, document_id, status=DocumentStatus.ocr_ready)
    monkeypatch.setattr(
        "app.ingestion.tasks.get_session_factory", lambda: session_factory
    )

    try:
        await process_document_statements(
            str(document_id),
            {"api_key": "test-key", "model": "test-model"},
        )
    except ValidationError as exc:
        assert "base_url" in str(exc)
    else:
        raise AssertionError("Expected invalid extraction config to be re-raised.")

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
            self, *, document_id: UUID, config, extraction_payloads=None
        ):
            async with self.session_factory() as session:
                await DocumentPipelineStateService(session).update_status(
                    document_id, DocumentStatus.chunks_pending
                )
                await session.commit()
            return {"resolved_statements": {"statements": [], "summary": {}}}

    async def fail_enqueue(document_id) -> None:
        raise ConnectionError("Redis is unavailable.")

    monkeypatch.setattr(
        "app.ingestion.tasks.get_session_factory", lambda: session_factory
    )
    monkeypatch.setattr("app.ingestion.tasks.StatementExtractionService", _FakeService)
    monkeypatch.setattr("app.ingestion.tasks.async_enqueue_document_rag", fail_enqueue)

    extraction_config = {
        "api_key": "frontend-key",
        "model": "openrouter/owl-alpha",
        "provider": "openrouter",
        "base_url": "https://openrouter.ai/api/v1",
        "chunk_limit": 10000,
    }
    try:
        await process_document_statements(str(document_id), extraction_config)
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
        events = (
            await session.scalars(
                select(ObservabilityEvent).where(
                    ObservabilityEvent.document_id == document_id,
                    ObservabilityEvent.pipeline_phase == "statement_extraction",
                )
            )
        ).all()
        assert document is not None
        assert artifact is not None
        assert document.status == DocumentStatus.indexing_failed
        assert artifact.rag_manifest_json == {"chunk_count": 1, "source": "old"}
        assert chunk is not None
        assert chunk.text == "Old chunk text."
        by_type = {event.event_type: event for event in events}
        failure = by_type["document_pipeline.statement_extraction.rag_enqueue.failed"]
        assert failure.level == "error"
        assert failure.error_type == "ConnectionError"
        assert failure.error_message == "Redis is unavailable."
        assert failure.duration_ms is not None


async def test_process_document_ocr_task_noops_when_document_was_deleted(
    session_factory,
) -> None:
    await DocumentOcrService(session_factory).process_document(uuid4())


async def test_process_document_statements_task_noops_when_document_was_deleted(
    session_factory,
    monkeypatch,
) -> None:
    captured: dict[str, object] = {}
    monkeypatch.setattr(
        "app.ingestion.tasks.get_session_factory", lambda: session_factory
    )

    async def fake_enqueue_document_rag(document_id) -> None:
        captured.update({"queued_document_id": document_id})

    monkeypatch.setattr(
        "app.ingestion.tasks.async_enqueue_document_rag",
        fake_enqueue_document_rag,
    )

    await process_document_statements(
        str(uuid4()),
        {
            "api_key": "frontend-key",
            "model": "openrouter/owl-alpha",
            "provider": "openrouter",
            "base_url": "https://openrouter.ai/api/v1",
        },
    )

    assert captured == {}


async def test_process_document_rag_task_marks_indexing_pending_before_delegating(
    session_factory, monkeypatch
) -> None:
    project_id = uuid4()
    document_id = uuid4()
    await _seed_document(
        session_factory, document_id, status=DocumentStatus.statements_ready
    )
    async with session_factory() as session:
        artifact = await session.get(DocumentArtifact, document_id)
        assert artifact is not None
        artifact.rag_manifest_json = {"chunk_count": 1, "source": "old"}
        session.add(Project(id=project_id, name="Project"))
        session.add(ProjectDocument(project_id=project_id, document_id=document_id))
        session.add(
            DocumentChunk(
                document_id=document_id,
                chunk_id="chunk_001",
                text="Old chunk text.",
                search_text="old chunk text",
                statement_indices_json=[0],
                embedding=[1.0, 0.0],
            )
        )
        await session.commit()

    class _FakeService:
        def __init__(self, session_factory_arg) -> None:
            self.session_factory = session_factory_arg

        async def run_rag_chunking(self, *, document_id: UUID, config):
            async with self.session_factory() as session:
                document = await session.get(Document, document_id)
                assert document is not None
                captured["document_id"] = document_id
                captured["config_type"] = type(config).__name__
                captured["config_max_chars"] = config.max_chars
                captured["config_min_chunk_chars"] = config.min_chunk_chars
                captured["status_when_service_called"] = document.status
                retrieval_results = await RetrievalService(session).retrieve(
                    query="old chunk",
                    project_id=project_id,
                    document_id=document_id,
                    limit=1,
                )
                captured["retrieved_chunk_ids"] = [
                    item.chunk_id for item in retrieval_results
                ]
            return {"rag_manifest": {"chunk_count": 0}, "chunks": []}

    captured: dict[str, object] = {}
    monkeypatch.setattr("app.rag.tasks.get_session_factory", lambda: session_factory)
    monkeypatch.setattr("app.rag.tasks.RAGIndexingService", _FakeService)
    monkeypatch.setattr("app.rag.retrieval.embed_query", lambda query: [1.0, 0.0])

    await process_document_rag(str(document_id))

    assert captured == {
        "document_id": document_id,
        "config_type": "RAGChunkingConfig",
        "config_max_chars": 4000,
        "config_min_chunk_chars": 1000,
        "status_when_service_called": DocumentStatus.indexing_pending,
        "retrieved_chunk_ids": ["chunk_001"],
    }
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        artifact = await session.get(DocumentArtifact, document_id)
        chunk = await session.scalar(
            select(DocumentChunk).where(DocumentChunk.document_id == document_id)
        )
        assert document is not None
        assert artifact is not None
        assert document.status == DocumentStatus.indexing_pending
        assert artifact.rag_manifest_json == {"chunk_count": 1, "source": "old"}
        assert chunk is not None
        assert chunk.text == "Old chunk text."


async def test_process_document_rag_task_marks_failed_on_exception(
    session_factory, monkeypatch
) -> None:
    document_id = uuid4()
    await _seed_document(
        session_factory, document_id, status=DocumentStatus.statements_ready
    )

    class _FailingService:
        def __init__(self, session_factory_arg) -> None:
            pass

        async def run_rag_chunking(self, *, document_id: UUID, config):
            raise RuntimeError("index failed")

    monkeypatch.setattr("app.rag.tasks.get_session_factory", lambda: session_factory)
    monkeypatch.setattr("app.rag.tasks.RAGIndexingService", _FailingService)

    try:
        await process_document_rag(str(document_id))
    except RuntimeError as exc:
        assert str(exc) == "index failed"
    else:
        raise AssertionError("Expected RAG failure to be re-raised.")

    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        assert document.status == DocumentStatus.indexing_failed


async def test_process_document_rag_task_noops_when_document_was_deleted(
    session_factory,
    monkeypatch,
) -> None:
    captured: dict[str, object] = {}

    class _UnexpectedService:
        def __init__(self, session_factory_arg) -> None:
            pass

        async def run_rag_chunking(self, *, document_id: UUID, config):
            captured["document_id"] = document_id

    monkeypatch.setattr("app.rag.tasks.get_session_factory", lambda: session_factory)
    monkeypatch.setattr("app.rag.tasks.RAGIndexingService", _UnexpectedService)

    await process_document_rag(str(uuid4()))

    assert captured == {}
