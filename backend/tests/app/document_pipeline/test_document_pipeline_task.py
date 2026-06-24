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
from app.documents.models import Document, DocumentArtifact
from app.documents.enums import DocumentStatus
import app.document_pipeline.dispatch as pipeline_dispatch
import app.document_pipeline.tasks as pipeline_tasks
from app.document_pipeline.dispatch import (
    async_enqueue_pipeline_phase,
    enqueue_document_ocr,
    enqueue_document_rag,
    enqueue_document_statements,
)
from app.document_pipeline.flow import PipelinePhase
from app.document_pipeline.tasks import (
    process_document_ocr_task,
    process_document_rag,
    process_document_rag_task,
    process_document_statements,
    process_document_statements_task,
)
from app.ingestion.ocr import DocumentOcrService
from app.ingestion.extraction_config_handoff import ExtractionConfigReference
from app.observability.contracts import CorrelationSnapshot
import app.observability.pipeline as pipeline
from app.rag.models import DocumentChunk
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


def test_enqueue_document_ocr_uses_named_queue(monkeypatch) -> None:
    captured: dict[str, object] = {}

    def fake_apply_async(*, args, queue, headers):
        captured["args"] = args
        captured["queue"] = queue
        captured["headers"] = headers
        return SimpleNamespace(id="ocr-task-id")

    monkeypatch.setattr(process_document_ocr_task, "apply_async", fake_apply_async)
    monkeypatch.setattr(
        pipeline, "record_pipeline_enqueue_event", lambda *args, **kwargs: None
    )

    document_id = uuid4()
    extraction_config_id = str(uuid4())
    extraction_config_reference = {
        "kind": "database",
        "config_id": extraction_config_id,
    }
    dispatch = enqueue_document_ocr(document_id, extraction_config_reference)

    assert captured["args"] == [str(document_id), extraction_config_reference]
    assert "test-key" not in str(captured["args"])
    assert captured["queue"] == "math_reader.ocr"
    assert captured["headers"] == {}
    assert isinstance(dispatch, pipeline.EnqueuedPipelineTask)
    assert dispatch.pipeline_phase == "ocr"


def test_enqueue_document_statements_uses_named_queue(monkeypatch) -> None:
    captured: dict[str, object] = {}

    def fake_apply_async(*, args, queue, headers):
        captured["args"] = args
        captured["queue"] = queue
        captured["headers"] = headers
        return SimpleNamespace(id="statement-task-id")

    monkeypatch.setattr(
        process_document_statements_task, "apply_async", fake_apply_async
    )
    monkeypatch.setattr(
        pipeline, "record_pipeline_enqueue_event", lambda *args, **kwargs: None
    )

    document_id = uuid4()
    extraction_config_id = str(uuid4())
    extraction_config_reference = {
        "kind": "database",
        "config_id": extraction_config_id,
    }
    dispatch = enqueue_document_statements(document_id, extraction_config_reference)

    assert captured["args"] == [str(document_id), extraction_config_reference]
    assert "test-key" not in str(captured["args"])
    assert captured["queue"] == "math_reader.ocr"
    assert captured["headers"] == {}
    assert isinstance(dispatch, pipeline.EnqueuedPipelineTask)
    assert dispatch.pipeline_phase == "statement_extraction"


def test_enqueue_helpers_serialize_typed_extraction_config_references(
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
    monkeypatch.setattr(
        pipeline, "record_pipeline_enqueue_event", lambda *args, **kwargs: None
    )

    document_id = uuid4()
    reference = ExtractionConfigReference.database(uuid4())
    expected_task_arg = reference.to_task_arg()

    enqueue_document_ocr(document_id, reference)
    enqueue_document_statements(document_id, reference)

    assert captured == {
        "ocr_args": [str(document_id), expected_task_arg],
        "statement_args": [str(document_id), expected_task_arg],
    }


def test_enqueue_helpers_strip_unknown_extraction_config_fields(monkeypatch) -> None:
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
    monkeypatch.setattr(
        pipeline, "record_pipeline_enqueue_event", lambda *args, **kwargs: None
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

    enqueue_document_ocr(document_id, unsafe_reference)
    enqueue_document_statements(document_id, unsafe_reference)

    assert captured["ocr_args"] == [str(document_id), expected_reference]
    assert captured["statement_args"] == [str(document_id), expected_reference]
    assert "secret-api-key" not in str(captured)


def test_enqueue_document_rag_uses_named_queue(monkeypatch) -> None:
    captured: dict[str, object] = {}

    def fake_apply_async(*, args, queue, headers):
        captured["args"] = args
        captured["queue"] = queue
        captured["headers"] = headers
        return SimpleNamespace(id="rag-task-id")

    monkeypatch.setattr(process_document_rag_task, "apply_async", fake_apply_async)
    monkeypatch.setattr(
        pipeline, "record_pipeline_enqueue_event", lambda *args, **kwargs: None
    )

    document_id = uuid4()
    dispatch = enqueue_document_rag(document_id)

    assert captured["args"] == [str(document_id)]
    assert captured["queue"] == "math_reader.ocr"
    assert captured["headers"] == {}
    assert isinstance(dispatch, pipeline.EnqueuedPipelineTask)
    assert dispatch.pipeline_phase == "rag"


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

    monkeypatch.setattr(
        pipeline_tasks.process_document_ocr_task,
        "apply_async",
        capture_ocr_task,
    )
    monkeypatch.setattr(
        pipeline_tasks.process_document_statements_task,
        "apply_async",
        capture_statement_task,
    )
    monkeypatch.setattr(
        pipeline_tasks.process_document_rag_task, "apply_async", capture_rag_task
    )
    monkeypatch.setattr(
        pipeline, "record_pipeline_enqueue_event", lambda *args, **kwargs: None
    )

    document_id = uuid4()
    extraction_config_id = str(uuid4())
    extraction_config_reference = ExtractionConfigReference.database(
        UUID(extraction_config_id)
    ).to_task_arg()
    pipeline_dispatch.enqueue_document_ocr(document_id, extraction_config_reference)
    enqueue_document_statements(document_id, extraction_config_reference)
    enqueue_document_rag(document_id)

    assert captured == {
        "ocr_args": [str(document_id), extraction_config_reference],
        "ocr_queue": "math_reader.ocr",
        "ocr_headers": {},
        "statement_args": [str(document_id), extraction_config_reference],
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


def test_process_document_ocr_task_delegates_lifecycle_correlation_to_runner(
    monkeypatch,
) -> None:
    captured: dict[str, object] = {}

    async def fake_record_pipeline_lifecycle_event(**kwargs) -> None:
        return None

    async def fake_run_document_ocr_task(
        document_id: str,
        extraction_config_reference: dict[str, str] | None = None,
        *,
        correlation: CorrelationSnapshot,
    ) -> pipeline.PipelineTaskOutcome:
        captured["document_id"] = document_id
        captured["extraction_config_reference"] = extraction_config_reference
        captured["correlation"] = correlation
        return pipeline.PipelineTaskOutcome.COMPLETED

    monkeypatch.setattr(
        pipeline,
        "record_pipeline_lifecycle_event",
        fake_record_pipeline_lifecycle_event,
    )
    monkeypatch.setattr(
        pipeline_tasks,
        "_run_document_ocr_task",
        fake_run_document_ocr_task,
    )

    document_id = str(uuid4())
    extraction_config_reference = {
        "kind": "database",
        "config_id": str(uuid4()),
    }
    process_document_ocr_task.push_request(
        id="ocr-celery-task-id",
        retries=1,
        headers={pipeline.PARENT_REQUEST_ID_HEADER: "req_parent"},
    )
    try:
        process_document_ocr_task.run(document_id, extraction_config_reference)
    finally:
        process_document_ocr_task.pop_request()

    assert captured["document_id"] == document_id
    assert captured["extraction_config_reference"] == extraction_config_reference
    assert captured["correlation"] == CorrelationSnapshot(
        document_id=UUID(document_id),
        pipeline_phase="ocr",
        celery_task_id="ocr-celery-task-id",
        parent_request_id="req_parent",
    )


def test_process_document_statements_task_delegates_to_scoped_runner(
    monkeypatch,
) -> None:
    captured: dict[str, object] = {}

    async def fake_record_pipeline_lifecycle_event(**kwargs) -> None:
        return None

    async def fake_run_document_statements_task(
        document_id: str,
        extraction_config_reference: dict[str, str] | None = None,
        force_refresh: bool = False,
        *,
        correlation: CorrelationSnapshot,
    ) -> pipeline.PipelineTaskOutcome:
        captured["document_id"] = document_id
        captured["extraction_config_reference"] = extraction_config_reference
        captured["force_refresh"] = force_refresh
        captured["correlation"] = correlation
        return pipeline.PipelineTaskOutcome.COMPLETED

    monkeypatch.setattr(
        pipeline,
        "record_pipeline_lifecycle_event",
        fake_record_pipeline_lifecycle_event,
    )
    monkeypatch.setattr(
        pipeline_tasks,
        "_run_document_statements_task",
        fake_run_document_statements_task,
    )

    document_id = str(uuid4())
    extraction_config_id = str(uuid4())
    extraction_config_reference = {
        "kind": "database",
        "config_id": extraction_config_id,
    }

    process_document_statements_task.push_request(
        id="statement-celery-task-id",
        retries=1,
        headers={pipeline.PARENT_REQUEST_ID_HEADER: "req_parent"},
    )
    try:
        process_document_statements_task.run(
            document_id, extraction_config_reference, True
        )
    finally:
        process_document_statements_task.pop_request()

    assert captured["document_id"] == document_id
    assert captured["extraction_config_reference"] == extraction_config_reference
    assert captured["force_refresh"] is True
    assert captured["correlation"] == CorrelationSnapshot(
        document_id=UUID(document_id),
        pipeline_phase="statement_extraction",
        celery_task_id="statement-celery-task-id",
        parent_request_id="req_parent",
    )


def test_process_document_rag_task_delegates_to_scoped_runner(
    monkeypatch,
) -> None:
    captured: dict[str, object] = {}

    async def fake_record_pipeline_lifecycle_event(**kwargs) -> None:
        return None

    async def fake_run_document_rag_task(
        document_id: str,
        *,
        correlation: CorrelationSnapshot,
    ) -> pipeline.PipelineTaskOutcome:
        captured["document_id"] = document_id
        captured["correlation"] = correlation
        return pipeline.PipelineTaskOutcome.COMPLETED

    monkeypatch.setattr(
        pipeline,
        "record_pipeline_lifecycle_event",
        fake_record_pipeline_lifecycle_event,
    )
    monkeypatch.setattr(
        pipeline_tasks,
        "_run_document_rag_task",
        fake_run_document_rag_task,
    )

    document_id = str(uuid4())
    process_document_rag_task.push_request(
        id="rag-celery-task-id",
        retries=1,
        headers={pipeline.PARENT_REQUEST_ID_HEADER: "req_parent"},
    )
    try:
        process_document_rag_task.run(document_id)
    finally:
        process_document_rag_task.pop_request()

    assert captured == {
        "document_id": document_id,
        "correlation": CorrelationSnapshot(
            document_id=UUID(document_id),
            pipeline_phase="rag",
            celery_task_id="rag-celery-task-id",
            parent_request_id="req_parent",
        ),
    }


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
