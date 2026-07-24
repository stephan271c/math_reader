from __future__ import annotations

from contextlib import asynccontextmanager
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest
from sqlalchemy import select

from app.celery_app import celery_app
from app.core.config import get_settings
from app.document_pipeline.task_names import (
    DOCUMENT_OCR_TASK_NAME,
    DOCUMENT_PIPELINE_TASK_NAMES,
    DOCUMENT_RAG_TASK_NAME,
    DOCUMENT_STATEMENTS_TASK_NAME,
)
from app.document_pipeline.state import StatementPublicationSourceStaleError
from app.documents.models import Document, DocumentArtifact
from app.documents.enums import DocumentStatus
import app.document_pipeline.tasks as pipeline_tasks
from app.document_pipeline.dispatch import (
    async_enqueue_document_ocr,
    async_enqueue_document_rag,
    async_enqueue_document_statements,
    async_enqueue_pipeline_phase,
)
from app.document_pipeline.flow import PipelinePhase
from app.document_pipeline.tasks import (
    process_document_ocr_task,
    process_document_rag,
    process_document_rag_task,
    process_document_statements,
    process_document_statements_task,
)
from app.ingestion.extraction_config_handoff import ExtractionConfigReference
from app.observability.contracts import CorrelationSnapshot
import app.observability.pipeline as pipeline
from app.rag.models import DocumentChunk
from app.rag.repository import RAGIndexingSourceStaleError
from tests.ocr_fixtures import canonical_ocr_payload


async def _seed_document(
    session_factory, document_id: UUID, *, status: DocumentStatus
) -> None:
    async with session_factory() as session:
        document = Document(
            id=document_id,
            title="Doc",
            original_filename="doc.pdf",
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


@pytest.mark.parametrize(
    "phase",
    [
        pytest.param("ocr", id="ocr dispatch uses sanitized queue args"),
        pytest.param(
            "statement_extraction",
            id="statement dispatch uses sanitized queue args",
        ),
        pytest.param("rag", id="rag dispatch uses document-only queue args"),
    ],
)
async def test_enqueue_document_helpers_use_named_queue_and_serializable_args(
    monkeypatch,
    phase: str,
) -> None:
    """Queue dispatch catches wrong task routing, headers, or Celery arg shape."""
    captured: dict[str, object] = {}

    def fake_apply_async(*, args, queue, headers):
        captured["args"] = args
        captured["queue"] = queue
        captured["headers"] = headers
        return SimpleNamespace(id=f"{phase}-task-id")

    monkeypatch.setattr(process_document_ocr_task, "apply_async", fake_apply_async)
    monkeypatch.setattr(
        process_document_statements_task, "apply_async", fake_apply_async
    )
    monkeypatch.setattr(process_document_rag_task, "apply_async", fake_apply_async)

    async def ignore_enqueue_event(*args, **kwargs) -> None:
        return None

    monkeypatch.setattr(
        pipeline, "async_record_pipeline_enqueue_event", ignore_enqueue_event
    )

    document_id = uuid4()
    extraction_config_id = str(uuid4())
    extraction_config_reference = {
        "kind": "database",
        "config_id": extraction_config_id,
    }
    if phase == "ocr":
        dispatch = await async_enqueue_document_ocr(
            document_id, extraction_config_reference
        )
        expected_args = [str(document_id), extraction_config_reference]
    elif phase == "statement_extraction":
        dispatch = await async_enqueue_document_statements(
            document_id,
            extraction_config_reference,
        )
        expected_args = [str(document_id), extraction_config_reference]
    else:
        dispatch = await async_enqueue_document_rag(document_id)
        expected_args = [str(document_id)]

    assert captured["args"] == expected_args
    assert "test-key" not in str(captured["args"])
    assert captured["queue"] == "math_reader.ocr"
    assert captured["headers"] == {}
    assert isinstance(dispatch, pipeline.EnqueuedPipelineTask)
    assert dispatch.pipeline_phase == phase


async def test_enqueue_helpers_serialize_typed_extraction_config_references(
    monkeypatch,
) -> None:
    captured: dict[str, object] = {}

    def capture_ocr_task(*, args, queue, headers):
        del queue, headers
        captured["ocr_args"] = args
        return SimpleNamespace(id="ocr-task-id")

    def capture_statement_task(*, args, queue, headers):
        del queue, headers
        captured["statement_args"] = args
        return SimpleNamespace(id="statement-task-id")

    monkeypatch.setattr(process_document_ocr_task, "apply_async", capture_ocr_task)
    monkeypatch.setattr(
        process_document_statements_task,
        "apply_async",
        capture_statement_task,
    )

    async def ignore_enqueue_event(*args, **kwargs) -> None:
        return None

    monkeypatch.setattr(
        pipeline, "async_record_pipeline_enqueue_event", ignore_enqueue_event
    )

    document_id = uuid4()
    reference = ExtractionConfigReference.database(uuid4())
    expected_task_arg = reference.to_task_arg()

    await async_enqueue_document_ocr(document_id, reference)
    await async_enqueue_document_statements(document_id, reference)

    assert captured == {
        "ocr_args": [str(document_id), expected_task_arg],
        "statement_args": [str(document_id), expected_task_arg],
    }


async def test_enqueue_helpers_strip_unknown_extraction_config_fields(
    monkeypatch,
) -> None:
    captured: dict[str, object] = {}

    def capture_ocr_task(*, args, queue, headers):
        captured["ocr_args"] = args
        return SimpleNamespace(id="ocr-task-id")

    def capture_statement_task(*, args, queue, headers):
        captured["statement_args"] = args
        return SimpleNamespace(id="statement-task-id")

    monkeypatch.setattr(process_document_ocr_task, "apply_async", capture_ocr_task)
    monkeypatch.setattr(
        process_document_statements_task,
        "apply_async",
        capture_statement_task,
    )

    async def ignore_enqueue_event(*args, **kwargs) -> None:
        return None

    monkeypatch.setattr(
        pipeline, "async_record_pipeline_enqueue_event", ignore_enqueue_event
    )

    document_id = uuid4()
    extraction_config_id = str(uuid4())
    unsafe_reference = {
        "kind": "database",
        "config_id": extraction_config_id,
        "api_key": "secret-api-key",
    }
    expected_reference = {
        "kind": "database",
        "config_id": extraction_config_id,
    }

    await async_enqueue_document_ocr(document_id, unsafe_reference)
    await async_enqueue_document_statements(document_id, unsafe_reference)

    assert captured["ocr_args"] == [str(document_id), expected_reference]
    assert captured["statement_args"] == [str(document_id), expected_reference]
    assert "secret-api-key" not in str(captured)


async def test_enqueue_document_statements_appends_force_refresh_only_when_true(
    monkeypatch,
) -> None:
    """Statement dispatch catches accidental loss of forced rerun intent."""
    captured: dict[str, object] = {}

    def fake_apply_async(*, args, queue, headers):
        captured["args"] = args
        return SimpleNamespace(id="statement-task-id")

    monkeypatch.setattr(
        process_document_statements_task, "apply_async", fake_apply_async
    )

    async def ignore_enqueue_event(*args, **kwargs) -> None:
        return None

    monkeypatch.setattr(
        pipeline, "async_record_pipeline_enqueue_event", ignore_enqueue_event
    )

    document_id = uuid4()
    reference = ExtractionConfigReference.database(uuid4()).to_task_arg()

    await async_enqueue_document_statements(document_id, reference, force_refresh=True)

    assert captured["args"] == [str(document_id), reference, True]


async def test_async_enqueue_pipeline_phase_delegates_by_phase(monkeypatch) -> None:
    captured: dict[str, object] = {}

    def capture_ocr_task(*, args, queue, headers):
        captured["ocr_args"] = args
        captured["ocr_queue"] = queue
        captured["ocr_headers"] = headers
        return SimpleNamespace(id="ocr-task-id")

    def capture_statement_task(*, args, queue, headers):
        captured["statement_args"] = args
        captured["statement_queue"] = queue
        captured["statement_headers"] = headers
        return SimpleNamespace(id="statement-task-id")

    def capture_rag_task(*, args, queue, headers):
        captured["rag_args"] = args
        captured["rag_queue"] = queue
        captured["rag_headers"] = headers
        return SimpleNamespace(id="rag-task-id")

    async def fake_record_pipeline_enqueue_event(*args, **kwargs) -> None:
        return None

    monkeypatch.setattr(process_document_ocr_task, "apply_async", capture_ocr_task)
    monkeypatch.setattr(
        process_document_statements_task,
        "apply_async",
        capture_statement_task,
    )
    monkeypatch.setattr(process_document_rag_task, "apply_async", capture_rag_task)
    monkeypatch.setattr(
        pipeline,
        "async_record_pipeline_enqueue_event",
        fake_record_pipeline_enqueue_event,
    )

    document_id = uuid4()
    extraction_config_reference = ExtractionConfigReference.environment().to_task_arg()

    ocr_dispatch = await async_enqueue_pipeline_phase(
        PipelinePhase.OCR,
        document_id=document_id,
        extraction_config_reference=extraction_config_reference,
        parent_request_id="req_parent",
    )
    statement_dispatch = await async_enqueue_pipeline_phase(
        PipelinePhase.STATEMENT_EXTRACTION,
        document_id=document_id,
        extraction_config_reference=extraction_config_reference,
        parent_request_id="req_parent",
    )
    rag_dispatch = await async_enqueue_pipeline_phase(
        PipelinePhase.RAG,
        document_id=document_id,
        parent_request_id="req_parent",
    )

    assert captured == {
        "ocr_args": [str(document_id), extraction_config_reference],
        "ocr_queue": "math_reader.ocr",
        "ocr_headers": {"parent_request_id": "req_parent"},
        "statement_args": [str(document_id), extraction_config_reference],
        "statement_queue": "math_reader.ocr",
        "statement_headers": {"parent_request_id": "req_parent"},
        "rag_args": [str(document_id)],
        "rag_queue": "math_reader.ocr",
        "rag_headers": {"parent_request_id": "req_parent"},
    }
    assert ocr_dispatch.pipeline_phase == PipelinePhase.OCR
    assert statement_dispatch.pipeline_phase == PipelinePhase.STATEMENT_EXTRACTION
    assert rag_dispatch.pipeline_phase == PipelinePhase.RAG


async def test_async_enqueue_pipeline_phase_requires_statement_config() -> None:
    with pytest.raises(
        ValueError,
        match="Statement extraction requires an extraction config reference.",
    ):
        await async_enqueue_pipeline_phase(
            PipelinePhase.STATEMENT_EXTRACTION,
            document_id=uuid4(),
        )


def test_document_pipeline_task_names_are_registered_without_legacy_names() -> None:
    assert process_document_ocr_task.name == DOCUMENT_OCR_TASK_NAME
    assert process_document_statements_task.name == DOCUMENT_STATEMENTS_TASK_NAME
    assert process_document_rag_task.name == DOCUMENT_RAG_TASK_NAME

    for task_name in DOCUMENT_PIPELINE_TASK_NAMES:
        assert task_name in celery_app.tasks
        assert celery_app.conf.task_routes[task_name] == {"queue": "math_reader.ocr"}

    assert "app.ingestion.tasks.process_document_ocr_task" not in celery_app.tasks
    assert (
        "app.ingestion.tasks.process_document_statements_task" not in celery_app.tasks
    )
    assert "app.rag.tasks.process_document_rag_task" not in celery_app.tasks

    routed_document_pipeline_tasks = {
        task_name
        for task_name in celery_app.conf.task_routes
        if task_name.endswith(
            (
                "process_document_ocr_task",
                "process_document_statements_task",
                "process_document_rag_task",
            )
        )
    }
    assert routed_document_pipeline_tasks == set(DOCUMENT_PIPELINE_TASK_NAMES)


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


@pytest.mark.parametrize(
    ("task", "runner_name", "phase", "extra_args"),
    [
        pytest.param(
            process_document_ocr_task,
            "_run_document_ocr_task",
            "ocr",
            ("reference",),
            id="ocr wrapper preserves lifecycle correlation",
        ),
        pytest.param(
            process_document_statements_task,
            "_run_document_statements_task",
            "statement_extraction",
            ("reference", True),
            id="statement wrapper preserves lifecycle correlation and force refresh",
        ),
        pytest.param(
            process_document_rag_task,
            "_run_document_rag_task",
            "rag",
            (),
            id="rag wrapper preserves lifecycle correlation",
        ),
    ],
)
def test_process_document_task_wrappers_delegate_lifecycle_correlation_to_runners(
    monkeypatch,
    task,
    runner_name: str,
    phase: str,
    extra_args: tuple[object, ...],
) -> None:
    """Lifecycle wrappers catch lost task IDs, parent IDs, or runner args."""
    captured: dict[str, object] = {}

    async def fake_record_pipeline_lifecycle_event(**kwargs) -> None:
        return None

    async def fake_runner(*args, correlation: CorrelationSnapshot):
        captured["args"] = args
        captured["correlation"] = correlation
        return pipeline.PipelineTaskOutcome.COMPLETED

    monkeypatch.setattr(
        pipeline,
        "record_pipeline_lifecycle_event",
        fake_record_pipeline_lifecycle_event,
    )
    monkeypatch.setattr(pipeline_tasks, runner_name, fake_runner)

    document_id = str(uuid4())
    extraction_config_reference = {
        "kind": "database",
        "config_id": str(uuid4()),
    }
    resolved_extra_args = tuple(
        extraction_config_reference if arg == "reference" else arg for arg in extra_args
    )
    celery_task_id = f"{phase}-celery-task-id"
    task.push_request(
        id=celery_task_id,
        retries=1,
        headers={pipeline.PARENT_REQUEST_ID_HEADER: "req_parent"},
    )
    try:
        task.run(document_id, *resolved_extra_args)
    finally:
        task.pop_request()

    assert captured["args"] == (document_id, *resolved_extra_args)
    assert captured["correlation"] == CorrelationSnapshot(
        document_id=UUID(document_id),
        pipeline_phase=phase,
        celery_task_id=celery_task_id,
        parent_request_id="req_parent",
    )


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

        async def run_rag_chunking(self, *, document_id: UUID, config, correlation):
            captured["document_id"] = document_id
            captured["config_type"] = type(config).__name__
            async with self.session_factory() as session:
                document = await session.get(Document, document_id)
                assert document is not None
                captured["status_when_service_called"] = document.status
            return {"rag_manifest": {"chunk_count": 0}, "chunks": []}

    def fail_get_session_factory():
        raise AssertionError("global factory was reused")

    monkeypatch.setattr(
        "app.document_pipeline.tasks.task_session_factory_context", fake_context
    )
    monkeypatch.setattr(
        "app.document_pipeline.tasks.get_session_factory", fail_get_session_factory
    )
    monkeypatch.setattr("app.document_pipeline.tasks.RAGIndexingService", _FakeService)

    await pipeline_tasks._run_document_rag_task(
        str(document_id),
        correlation=CorrelationSnapshot(document_id=document_id, pipeline_phase="rag"),
    )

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


async def test_run_document_ocr_task_skips_flow_when_document_was_deleted(
    monkeypatch,
) -> None:
    """Deleted documents catch accidental continuation into statement extraction."""
    captured: dict[str, object] = {}
    session_factory = object()

    @asynccontextmanager
    async def fake_context():
        yield session_factory

    class _SkippedService:
        def __init__(self, session_factory_arg, *, settings, provider) -> None:
            del settings, provider
            captured["session_factory"] = session_factory_arg

        async def process_document(self, document_id: UUID, *, correlation):
            captured["document_id"] = document_id
            captured["correlation"] = correlation
            return pipeline.PipelineTaskOutcome.SKIPPED

    class _UnexpectedFlow:
        def __init__(self, session_factory_arg) -> None:
            raise AssertionError("OCR skip must not continue pipeline flow.")

    monkeypatch.setattr(
        "app.document_pipeline.tasks.task_session_factory_context",
        fake_context,
    )
    monkeypatch.setattr(
        "app.document_pipeline.tasks.DocumentOcrService", _SkippedService
    )
    monkeypatch.setattr(
        "app.document_pipeline.tasks.DocumentPipelineFlow", _UnexpectedFlow
    )

    document_id = uuid4()
    correlation = CorrelationSnapshot(document_id=document_id, pipeline_phase="ocr")
    outcome = await pipeline_tasks._run_document_ocr_task(
        str(document_id),
        ExtractionConfigReference.environment().to_task_arg(),
        correlation=correlation,
    )

    assert outcome == pipeline.PipelineTaskOutcome.SKIPPED
    assert captured["session_factory"] is session_factory
    assert captured["document_id"] == document_id
    assert captured["correlation"] == correlation


async def test_process_document_statements_task_noops_when_document_was_deleted(
    session_factory,
    monkeypatch,
) -> None:
    captured: dict[str, object] = {}
    monkeypatch.setattr(
        "app.document_pipeline.tasks.get_session_factory", lambda: session_factory
    )

    class _UnexpectedFlow:
        def __init__(self, session_factory_arg) -> None:
            captured["flow_called"] = True

    monkeypatch.setattr(
        "app.document_pipeline.tasks.DocumentPipelineFlow",
        _UnexpectedFlow,
    )

    await process_document_statements(
        str(uuid4()),
        ExtractionConfigReference.database(uuid4()).to_task_arg(),
    )

    assert captured == {}


async def test_stale_statement_completion_is_skipped_without_overwriting_newer_status(
    session_factory,
    monkeypatch,
) -> None:
    document_id = uuid4()
    await _seed_document(
        session_factory,
        document_id,
        status=DocumentStatus.ocr_ready,
    )

    class _StaleService:
        def __init__(self, session_factory_arg) -> None:
            self.session_factory = session_factory_arg

        async def run_statement_extraction(self, *, document_id: UUID, **kwargs):
            del kwargs
            async with self.session_factory() as session:
                document = await session.get(Document, document_id)
                assert document is not None
                document.status = DocumentStatus.ocr_ready
                await session.commit()
            raise StatementPublicationSourceStaleError("older source snapshot")

    class _UnexpectedFlow:
        def __init__(self, session_factory_arg) -> None:
            del session_factory_arg
            raise AssertionError("Stale statement work must not continue the flow.")

    class _ConfigResolver:
        def __init__(self, session_factory_arg, *, settings) -> None:
            del session_factory_arg, settings

        async def resolve_task_reference(self, reference, *, document_id):
            del reference, document_id
            return SimpleNamespace(
                api_key="test-key",
                model="test-model",
                provider="openai",
                base_url="https://example.test/v1",
                chunk_limit=1000,
                reasoning_effort=None,
            )

    monkeypatch.setattr(
        "app.document_pipeline.tasks.get_session_factory", lambda: session_factory
    )
    monkeypatch.setattr(
        "app.document_pipeline.tasks.StatementExtractionService", _StaleService
    )
    monkeypatch.setattr(
        "app.document_pipeline.tasks.ExtractionConfigResolver", _ConfigResolver
    )
    monkeypatch.setattr(
        "app.document_pipeline.tasks.DocumentPipelineFlow", _UnexpectedFlow
    )

    outcome = await process_document_statements(
        document_id,
        ExtractionConfigReference.environment().to_task_arg(),
    )

    assert outcome == pipeline.PipelineTaskOutcome.SKIPPED
    async with session_factory() as session:
        document = await session.get(Document, document_id)
    assert document is not None
    assert document.status == DocumentStatus.ocr_ready


async def test_process_document_rag_task_marks_indexing_pending_before_delegating(
    session_factory, monkeypatch
) -> None:
    document_id = uuid4()
    await _seed_document(
        session_factory, document_id, status=DocumentStatus.statements_ready
    )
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
                embedding=[1.0, 0.0],
            )
        )
        await session.commit()

    class _FakeService:
        def __init__(self, session_factory_arg) -> None:
            self.session_factory = session_factory_arg

        async def run_rag_chunking(self, *, document_id: UUID, config, correlation):
            async with self.session_factory() as session:
                document = await session.get(Document, document_id)
                assert document is not None
                captured["document_id"] = document_id
                captured["config_type"] = type(config).__name__
                captured["config_max_chars"] = config.max_chars
                captured["config_min_chunk_chars"] = config.min_chunk_chars
                captured["status_when_service_called"] = document.status
            return {"rag_manifest": {"chunk_count": 0}, "chunks": []}

    captured: dict[str, object] = {}
    monkeypatch.setattr(
        "app.document_pipeline.tasks.get_session_factory", lambda: session_factory
    )
    monkeypatch.setattr("app.document_pipeline.tasks.RAGIndexingService", _FakeService)

    await process_document_rag(str(document_id))

    assert captured == {
        "document_id": document_id,
        "config_type": "RAGChunkingConfig",
        "config_max_chars": 4000,
        "config_min_chunk_chars": 1000,
        "status_when_service_called": DocumentStatus.indexing_pending,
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

        async def run_rag_chunking(self, *, document_id: UUID, config, correlation):
            raise RuntimeError("index failed")

    monkeypatch.setattr(
        "app.document_pipeline.tasks.get_session_factory", lambda: session_factory
    )
    monkeypatch.setattr(
        "app.document_pipeline.tasks.RAGIndexingService", _FailingService
    )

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


@pytest.mark.parametrize(
    "newer_status",
    [
        DocumentStatus.ocr_ready,
        DocumentStatus.indexing_pending,
        DocumentStatus.indexed,
    ],
)
async def test_stale_rag_completion_does_not_overwrite_newer_document_status(
    session_factory,
    monkeypatch,
    newer_status: DocumentStatus,
) -> None:
    document_id = uuid4()
    await _seed_document(
        session_factory,
        document_id,
        status=DocumentStatus.statements_ready,
    )

    class _StaleService:
        def __init__(self, session_factory_arg) -> None:
            self.session_factory = session_factory_arg

        async def run_rag_chunking(self, *, document_id: UUID, config, correlation):
            async with self.session_factory() as session:
                document = await session.get(Document, document_id)
                assert document is not None
                document.status = newer_status
                await session.commit()
            raise RAGIndexingSourceStaleError("older source snapshot")

    monkeypatch.setattr(
        "app.document_pipeline.tasks.get_session_factory", lambda: session_factory
    )
    monkeypatch.setattr("app.document_pipeline.tasks.RAGIndexingService", _StaleService)

    outcome = await process_document_rag(str(document_id))

    assert outcome == pipeline.PipelineTaskOutcome.SKIPPED
    async with session_factory() as session:
        document = await session.get(Document, document_id)

    assert document is not None
    assert document.status == newer_status


async def test_process_document_rag_task_noops_when_document_was_deleted(
    session_factory,
    monkeypatch,
) -> None:
    captured: dict[str, object] = {}

    class _UnexpectedService:
        def __init__(self, session_factory_arg) -> None:
            pass

        async def run_rag_chunking(self, *, document_id: UUID, config, correlation):
            captured["document_id"] = document_id

    monkeypatch.setattr(
        "app.document_pipeline.tasks.get_session_factory", lambda: session_factory
    )
    monkeypatch.setattr(
        "app.document_pipeline.tasks.RAGIndexingService", _UnexpectedService
    )

    await process_document_rag(str(uuid4()))

    assert captured == {}
