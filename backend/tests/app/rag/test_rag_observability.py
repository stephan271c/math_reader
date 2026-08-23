from __future__ import annotations

from typing import cast
from uuid import UUID, uuid4

import pytest
from sqlalchemy import null, select, update

from app.core.config import PipelineDiagnosticDetail, Settings
from app.document_pipeline.tasks import _process_document_rag
from app.document_pipeline.state import DocumentPipelineDocumentMissing
from app.documents.enums import DocumentStatus, RAGIndexingState
from app.documents.models import Document, DocumentArtifact
from app.documents.repositories.artifacts import DocumentPdfLineIndexUnavailableError
from app.observability.contracts import CorrelationSnapshot, DiagnosticEvent
from app.observability.pipeline import PipelineTaskOutcome
from app.observability.diagnostics import DiagnosticRecorder
from app.observability.stage_recorder import PipelineStageRecorder
from app.rag.indexing import RAGIndexingService
from app.rag.models import DocumentChunk
from app.rag.ownership import (
    RAGAdmissionOutcome,
    RAGExecutionFence,
    RAGWorkRepository,
)
from app.rag.repository import RAGIndexingSourceStaleError
from app.statement_index.repository import StatementIndexRepository
from app.statement_index.sanitization import AppResolvedStatements
from doc_processing.layout.artifacts.ocr_blocks import OcrBlocksPayload
from doc_processing.layout.artifacts.pdf_line_index import (
    PDF_LINE_INDEX_VERSION,
    build_pdf_line_index,
)
from app.rag.chunking.contracts import (
    RAGChunkingConfig,
    RagChunkerSnapshot,
    RagStatementSpanMatchCounts,
    RagStatementSpanValidationSnapshot,
)
from app.rag.chunking.rag_chunking import RAGChunkBuildResult
from tests.app.factories import default_ocr_source_pdf
from tests.app.rag.embedding_runtime import StubEmbeddingRuntime
from tests.ocr_fixtures import canonical_ocr_block, canonical_ocr_payload
from tests.app.observability.recording import diagnostic_events


_DEFAULT_BLOCKS = object()


def _rag_service(
    session_factory,
    *,
    embedding_model_name: str,
    embed_texts=None,
    embedding_batch_size: int = 32,
    diagnostic_detail: PipelineDiagnosticDetail = PipelineDiagnosticDetail.VERBOSE,
) -> RAGIndexingService:
    settings = Settings(
        _env_file=None,
        embedding_model_name=embedding_model_name,
        embedding_batch_size=embedding_batch_size,
        pipeline_diagnostic_detail=diagnostic_detail,
    )
    return RAGIndexingService(
        session_factory,
        settings=settings,
        embedding_runtime=StubEmbeddingRuntime(embed_texts=embed_texts),
    )


def _work_repository(session) -> RAGWorkRepository:
    return RAGWorkRepository(
        session,
    )


async def test_rag_indexing_records_stage_events_with_counts_and_model(
    session_factory,
    monkeypatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    document_id = uuid4()
    fence = await _seed_document(
        session_factory,
        document_id=document_id,
    )
    config = RAGChunkingConfig(max_chars=120)
    captured_chunker_kwargs: dict[str, object] = {}

    def fake_run_rag_chunking(**kwargs):
        captured_chunker_kwargs.update(kwargs)
        statement_records = kwargs["statement_records"]
        assert [record.statement_index for record in statement_records] == [0]
        assert statement_records[0].statement_text == "Theorem 1. A compact statement."
        return _rag_chunking_result(config=kwargs["config"])

    def fake_embed_texts(
        texts,
        *,
        model_name,
        device,
        backend,
        batch_size,
        collect_diagnostics,
    ):
        assert texts == ["First persisted chunk.", "Second persisted chunk."]
        assert model_name == "test-embedding-model"
        assert device == "cpu"
        assert backend == "torch"
        assert batch_size == 32
        assert collect_diagnostics is True
        return [[0.1] * 1024, [0.0] * 1024]

    monkeypatch.setattr("app.rag.indexing.run_rag_chunking", fake_run_rag_chunking)
    service = _rag_service(
        session_factory,
        embedding_model_name="test-embedding-model",
        embed_texts=fake_embed_texts,
    )
    caplog.set_level("INFO", logger="app.observability.diagnostics")
    caplog.set_level("INFO", logger="app.observability.metrics")
    result = await service.run_rag_chunking(
        config=config,
        fence=fence,
    )

    assert result.chunk_count == 2
    assert set(captured_chunker_kwargs) == {
        "markdown_text",
        "statement_records",
        "layout_context",
        "config",
    }
    assert captured_chunker_kwargs["markdown_text"] == (
        "Theorem 1. A compact statement."
    )
    assert captured_chunker_kwargs["config"] is config
    assert result.chunker.config is config
    assert result.ocr_revision == 1
    layout_context = captured_chunker_kwargs["layout_context"]
    assert getattr(layout_context, "bbox_index", None) is not None

    events = await _events_for_document(session_factory, document_id)
    event_by_type = {event.event_name: event for event in events}

    for stage in ("input_load", "chunking", "embedding", "vector_write"):
        assert f"document_pipeline.rag.{stage}.started" in event_by_type
        assert f"document_pipeline.rag.{stage}.completed" in event_by_type

    chunking_completed = event_by_type["document_pipeline.rag.chunking.completed"]
    assert chunking_completed.duration_ms is not None
    assert chunking_completed.fields["stage"] == "chunking"
    assert chunking_completed.status == "completed"
    assert chunking_completed.fields["chunk_count"] == 2
    assert chunking_completed.fields["oversized_chunk_count"] == 1

    embedding_started = event_by_type["document_pipeline.rag.embedding.started"]
    embedding_completed = event_by_type["document_pipeline.rag.embedding.completed"]
    assert embedding_started.fields["chunk_count"] == 2
    assert embedding_started.fields["embedding_model"] == "test-embedding-model"
    assert embedding_started.fields["embedding_device"] == "cpu"
    assert embedding_started.fields["embedding_backend"] == "torch"
    assert embedding_started.fields["embedding_batch_size"] == 32
    assert embedding_completed.fields["embedding_count"] == 2
    assert embedding_completed.fields["embedding_model"] == "test-embedding-model"
    assert embedding_completed.fields["embedding_device"] == "cpu"
    assert embedding_completed.fields["embedding_backend"] == "torch"
    assert embedding_completed.fields["embedding_batch_size"] == 32

    vector_completed = event_by_type["document_pipeline.rag.vector_write.completed"]
    assert vector_completed.fields["chunk_count"] == 2
    assert vector_completed.fields["embedding_count"] == 2
    assert vector_completed.fields["vector_write_count"] == 2
    assert vector_completed.fields["upsert_count"] == 2

    assert all(event.correlation.pipeline_phase == "rag" for event in events)
    assert all(event.correlation.document_id == document_id for event in events)
    assert not [event for event in events if event.status == "failed"]
    assert any(
        '"event":"document_pipeline.rag.chunking.completed"' in record.message
        for record in caplog.records
    )
    assert all(
        "test-embedding-model" not in record.message for record in caplog.records
    )
    progress_logs = [
        record.message
        for record in caplog.records
        if '"metric":"math_reader_pipeline_progress_units"' in record.message
    ]
    assert any(
        '"measure":"completed","phase":"rag"' in message and '"value":"0"' in message
        for message in progress_logs
    )
    assert any(
        '"measure":"completed","phase":"rag"' in message and '"value":"2"' in message
        for message in progress_logs
    )
    assert all('"kind":"histogram"' in message for message in progress_logs)


async def test_rag_embedding_diagnostics_report_executed_model(
    session_factory,
    monkeypatch,
) -> None:
    document_id = uuid4()
    fence = await _seed_document(session_factory, document_id=document_id)
    monkeypatch.setattr(
        "app.rag.indexing.run_rag_chunking",
        lambda **kwargs: _rag_chunking_result(config=kwargs["config"]),
    )
    executed_configs: list[tuple[str, str, str, int, bool]] = []

    def fake_embed_texts(
        texts,
        *,
        model_name="global-model",
        device,
        backend,
        batch_size,
        collect_diagnostics,
    ):
        assert texts == ["First persisted chunk.", "Second persisted chunk."]
        executed_configs.append(
            (model_name, device, backend, batch_size, collect_diagnostics)
        )
        return [[0.1] * 1024, [0.0] * 1024]

    service = _rag_service(
        session_factory,
        embedding_model_name="injected-model",
        embed_texts=fake_embed_texts,
    )

    await service.run_rag_chunking(
        config=RAGChunkingConfig(max_chars=120),
        fence=fence,
    )

    events = await _events_for_document(session_factory, document_id)
    event_by_type = {event.event_name: event for event in events}
    assert executed_configs == [("injected-model", "cpu", "torch", 32, True)]
    assert (
        event_by_type["document_pipeline.rag.embedding.started"].fields[
            "embedding_model"
        ]
        == executed_configs[0][0]
    )
    assert (
        event_by_type["document_pipeline.rag.embedding.completed"].fields[
            "embedding_model"
        ]
        == executed_configs[0][0]
    )


async def test_standard_rag_observability_keeps_terminal_counts_without_detail(
    session_factory,
    monkeypatch,
) -> None:
    document_id = uuid4()
    fence = await _seed_document(session_factory, document_id=document_id)
    monkeypatch.setattr(
        "app.rag.indexing.run_rag_chunking",
        lambda **kwargs: _rag_chunking_result(config=kwargs["config"]),
    )
    diagnostic_flags: list[bool] = []

    def fake_embed_texts(texts, *, collect_diagnostics, **_kwargs):
        diagnostic_flags.append(collect_diagnostics)
        return [[0.1] * 1024 for _ in texts]

    service = _rag_service(
        session_factory,
        embedding_model_name="test-embedding-model",
        embed_texts=fake_embed_texts,
        diagnostic_detail=PipelineDiagnosticDetail.STANDARD,
    )

    await service.run_rag_chunking(
        config=RAGChunkingConfig(max_chars=120),
        fence=fence,
    )

    events = await _events_for_document(session_factory, document_id)
    event_by_type = {event.event_name: event for event in events}
    assert diagnostic_flags == [False]
    assert not [event for event in events if event.status == "started"]
    for stage in ("input_load", "chunking", "embedding", "vector_write"):
        assert f"document_pipeline.rag.{stage}.completed" in event_by_type
    input_payload = event_by_type["document_pipeline.rag.input_load.completed"].fields
    assert input_payload["ocr_layout_cache_hit"] is False
    assert "ocr_layout_database_hydration_ms" not in input_payload
    assert (
        event_by_type["document_pipeline.rag.embedding.completed"].fields[
            "embedding_count"
        ]
        == 2
    )


async def test_off_rag_observability_preserves_progress_cache_and_publication(
    session_factory,
    monkeypatch,
) -> None:
    document_id = uuid4()
    fence = await _seed_document(session_factory, document_id=document_id)
    monkeypatch.setattr(
        "app.rag.indexing.run_rag_chunking",
        lambda **kwargs: _rag_chunking_result(config=kwargs["config"]),
    )
    diagnostic_flags: list[bool] = []

    def fake_embed_texts(texts, *, collect_diagnostics, **_kwargs):
        diagnostic_flags.append(collect_diagnostics)
        return [[0.1] * 1024 for _ in texts]

    service = _rag_service(
        session_factory,
        embedding_model_name="test-embedding-model",
        embed_texts=fake_embed_texts,
        diagnostic_detail=PipelineDiagnosticDetail.OFF,
    )
    await service.run_rag_chunking(
        config=RAGChunkingConfig(max_chars=120),
        fence=fence,
    )

    assert diagnostic_flags == [False]
    assert await _events_for_document(session_factory, document_id) == []
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        chunks = (
            await session.scalars(
                select(DocumentChunk).where(DocumentChunk.document_id == document_id)
            )
        ).all()
    assert document is not None
    assert document.status == DocumentStatus.indexed
    assert len(chunks) == 2


async def test_mid_batch_embedding_failure_resumes_missing_chunks_and_publishes_once(
    session_factory,
    monkeypatch,
) -> None:
    document_id = uuid4()
    fence = await _seed_document(
        session_factory,
        document_id=document_id,
        claim_work=False,
    )
    monkeypatch.setattr(
        "app.rag.indexing.run_rag_chunking",
        lambda **kwargs: _rag_chunking_result(config=kwargs["config"]),
    )
    embedded_batches: list[tuple[str, ...]] = []

    def fail_second_batch_once(texts, **_kwargs):
        embedded_batches.append(tuple(texts))
        if len(embedded_batches) == 2:
            raise RuntimeError("second embedding batch failed")
        value = 0.1 if texts == ["First persisted chunk."] else 0.2
        return [[value] * 1024 for _ in texts]

    settings = Settings(
        _env_file=None,
        embedding_model_name="test-embedding-model",
        embedding_batch_size=1,
        pipeline_diagnostic_detail=PipelineDiagnosticDetail.VERBOSE,
    )
    embedding_runtime = StubEmbeddingRuntime(embed_texts=fail_second_batch_once)

    with pytest.raises(RuntimeError, match="second embedding batch failed"):
        await _process_document_rag(
            document_id,
            settings=settings,
            session_factory=session_factory,
            embedding_runtime=embedding_runtime,
            expected_generation_id=fence.pipeline_generation_id,
            run_token=fence.run_token,
        )

    async with session_factory() as session:
        failed_document = await session.get(Document, document_id)
        first_attempt_chunks = list(
            await session.scalars(
                select(DocumentChunk)
                .where(DocumentChunk.document_id == document_id)
                .order_by(DocumentChunk.chunk_id)
            )
        )
        artifact = await session.get(DocumentArtifact, document_id)
    assert failed_document is not None
    assert failed_document.status is DocumentStatus.indexing_failed
    assert failed_document.rag_indexing_state is RAGIndexingState.interrupted
    assert failed_document.rag_indexing_run_token == fence.run_token
    assert artifact is not None
    assert artifact.rag_manifest_json is None
    assert [chunk.embedding is not None for chunk in first_attempt_chunks] == [
        True,
        False,
    ]

    async with session_factory() as session:
        replacement = await RAGWorkRepository(session).resume(document_id)
        assert replacement is not None
        assert replacement.outcome is RAGAdmissionOutcome.resumed
        assert replacement.pipeline_generation_id == fence.pipeline_generation_id
        assert replacement.run_token != fence.run_token
        assert replacement.document.rag_indexing_state is RAGIndexingState.queued
        await session.commit()

    outcome = await _process_document_rag(
        document_id,
        settings=settings,
        session_factory=session_factory,
        embedding_runtime=embedding_runtime,
        expected_generation_id=replacement.pipeline_generation_id,
        run_token=replacement.run_token,
    )

    assert outcome is PipelineTaskOutcome.COMPLETED
    assert embedded_batches == [
        ("First persisted chunk.",),
        ("Second persisted chunk.",),
        ("Second persisted chunk.",),
    ]
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        artifact = await session.get(DocumentArtifact, document_id)
        completed_chunks = list(
            await session.scalars(
                select(DocumentChunk)
                .where(DocumentChunk.document_id == document_id)
                .order_by(DocumentChunk.chunk_id)
            )
        )
    assert document is not None
    assert document.status == DocumentStatus.indexed
    assert document.rag_indexing_state is RAGIndexingState.completed
    assert document.rag_indexing_run_token == replacement.run_token
    assert document.processing_progress_json is None
    assert artifact is not None
    assert artifact.rag_manifest_json is not None
    assert artifact.rag_manifest_json["document_id"] == str(document_id)
    assert artifact.rag_manifest_json["ocr_revision"] == 1
    assert artifact.rag_manifest_json["chunk_count"] == 2
    assert [chunk.chunk_id for chunk in completed_chunks] == [
        "chunk_001",
        "chunk_002",
    ]
    assert [list(chunk.embedding)[0] for chunk in completed_chunks] == [0.1, 0.2]
    events = await _events_for_document(session_factory, document_id)
    assert (
        sum(
            event.event_name == "document_pipeline.rag.vector_write.completed"
            for event in events
        )
        == 1
    )


@pytest.mark.parametrize(
    ("markdown", "blocks", "index_statements", "expected_message"),
    [
        (None, canonical_ocr_payload("Theorem 1."), True, "OCR markdown"),
        (" \n\t", canonical_ocr_payload("Theorem 1."), False, "OCR markdown"),
        ("Theorem 1.", None, True, "OCR blocks"),
    ],
)
async def test_rag_input_load_precondition_failures_record_stage_failure(
    session_factory,
    markdown,
    blocks,
    index_statements,
    expected_message,
) -> None:
    document_id = uuid4()
    fence = await _seed_document(
        session_factory,
        document_id=document_id,
        markdown=markdown,
        blocks=blocks,
        index_statements=index_statements,
    )

    service = _rag_service(
        session_factory,
        embedding_model_name="test-embedding-model",
    )

    with pytest.raises(ValueError, match=expected_message):
        await service.run_rag_chunking(
            config=RAGChunkingConfig(max_chars=120),
            fence=fence,
        )

    events = await _events_for_document(session_factory, document_id)
    event_by_type = {event.event_name: event for event in events}
    failed = event_by_type["document_pipeline.rag.input_load.failed"]
    assert failed.level == "error"
    assert failed.status == "failed"
    assert failed.error_type == "ValueError"
    assert failed.error_message is None
    assert failed.fields["stage"] == "input_load"
    assert "document_pipeline.rag.chunking.started" not in event_by_type
    assert "document_pipeline.rag.embedding.started" not in event_by_type
    assert "document_pipeline.rag.vector_write.started" not in event_by_type

    async with session_factory() as session:
        chunk = await session.scalar(
            select(DocumentChunk).where(DocumentChunk.document_id == document_id)
        )
    assert chunk is None


async def test_rag_input_load_trusts_persisted_ocr_blocks_without_provider_reparse(
    session_factory,
    monkeypatch,
) -> None:
    document_id = uuid4()
    source_text = "Theorem 1. A compact statement."
    fence = await _seed_document(
        session_factory,
        document_id=document_id,
        markdown=source_text,
        blocks=_provider_rejected_persisted_blocks(source_text),
        index_statements=True,
    )

    def fail_provider_parse(payload):
        raise AssertionError("persisted OCR blocks should not be provider-parsed")

    monkeypatch.setattr(
        "doc_processing.layout.artifacts.ocr_blocks.parse_external_ocr_blocks_payload",
        fail_provider_parse,
    )
    monkeypatch.setattr(
        "app.rag.indexing.run_rag_chunking",
        lambda **kwargs: _rag_chunking_result(config=kwargs["config"]),
    )
    service = _rag_service(
        session_factory,
        embedding_model_name="test-embedding-model",
    )

    result = await service.run_rag_chunking(
        config=RAGChunkingConfig(max_chars=120),
        fence=fence,
    )

    assert result.chunk_count == 2
    events = await _events_for_document(session_factory, document_id)
    event_by_type = {event.event_name: event for event in events}
    assert "document_pipeline.rag.input_load.started" in event_by_type
    assert "document_pipeline.rag.input_load.completed" in event_by_type
    assert "document_pipeline.rag.chunking.started" in event_by_type
    assert not [event for event in events if event.status == "failed"]

    async with session_factory() as session:
        chunks = (
            await session.scalars(
                select(DocumentChunk).where(DocumentChunk.document_id == document_id)
            )
        ).all()
    assert [chunk.chunk_id for chunk in chunks] == ["chunk_001", "chunk_002"]


async def test_rag_input_load_rejects_unopenable_source_pdf_before_chunking(
    session_factory,
) -> None:
    document_id = uuid4()
    fence = await _seed_document(
        session_factory,
        document_id=document_id,
        source_pdf=b"not a readable PDF",
        include_pdf_line_index=False,
    )

    service = _rag_service(
        session_factory,
        embedding_model_name="test-embedding-model",
    )

    with pytest.raises(DocumentPdfLineIndexUnavailableError, match="retry OCR"):
        await service.run_rag_chunking(
            config=RAGChunkingConfig(max_chars=120),
            fence=fence,
        )

    events = await _events_for_document(session_factory, document_id)
    event_by_type = {event.event_name: event for event in events}
    assert "document_pipeline.rag.input_load.started" in event_by_type
    failed = event_by_type["document_pipeline.rag.input_load.failed"]
    assert failed.error_type == "DocumentPdfLineIndexUnavailableError"
    assert failed.error_message is None
    assert "document_pipeline.rag.chunking.started" not in event_by_type

    async with session_factory() as session:
        chunk = await session.scalar(
            select(DocumentChunk).where(DocumentChunk.document_id == document_id)
        )
    assert chunk is None


async def test_rag_input_load_missing_document_records_skipped_not_failed(
    session_factory,
) -> None:
    document_id = uuid4()
    service = _rag_service(
        session_factory,
        embedding_model_name="test-embedding-model",
    )

    recorder = PipelineStageRecorder(
        DiagnosticRecorder(),
        detail=service.settings.pipeline_diagnostic_detail,
        document_id=document_id,
        correlation=CorrelationSnapshot(),
        pipeline_phase="rag",
        event_name_prefix="document_pipeline.rag",
    )
    with pytest.raises(DocumentPipelineDocumentMissing):
        await service._load_indexing_input_observed(
            document_id=document_id,
            recorder=recorder,
        )

    events = await _events_for_document(session_factory, document_id)
    event_by_type = {event.event_name: event for event in events}
    skipped = event_by_type["document_pipeline.rag.input_load.skipped"]
    assert skipped.level == "info"
    assert skipped.status == "skipped"
    assert skipped.error_type is None
    assert skipped.error_message is None
    assert skipped.fields["missing_document"] is True
    assert not [event for event in events if event.level == "error"]
    assert not [event for event in events if event.status == "failed"]


async def test_rag_vector_write_missing_document_records_skipped_not_failed(
    session_factory,
    monkeypatch,
) -> None:
    document_id = uuid4()
    fence = await _seed_document(session_factory, document_id=document_id)
    monkeypatch.setattr(
        "app.rag.indexing.run_rag_chunking",
        lambda **kwargs: _rag_chunking_result(config=kwargs["config"]),
    )

    class _MissingDocumentRepository:
        def __init__(self, session) -> None:
            pass

        async def store_rag_result(
            self,
            *,
            result,
        ) -> None:
            raise DocumentPipelineDocumentMissing(
                f"Document {result.document_id} was not found."
            )

    monkeypatch.setattr("app.rag.indexing.RAGRepository", _MissingDocumentRepository)
    service = _rag_service(
        session_factory,
        embedding_model_name="test-embedding-model",
    )

    with pytest.raises(DocumentPipelineDocumentMissing):
        await service.run_rag_chunking(
            config=RAGChunkingConfig(max_chars=120),
            fence=fence,
        )

    events = await _events_for_document(session_factory, document_id)
    event_by_type = {event.event_name: event for event in events}
    skipped = event_by_type["document_pipeline.rag.vector_write.skipped"]
    assert skipped.level == "info"
    assert skipped.status == "skipped"
    assert skipped.error_type is None
    assert skipped.error_message is None
    assert skipped.fields["missing_document"] is True
    assert skipped.fields["vector_write_count"] == 2
    assert not [
        event
        for event in events
        if event.event_name.startswith("document_pipeline.rag.")
        and event.status == "failed"
    ]


async def test_rag_vector_write_stale_source_records_skipped_not_failed(
    session_factory,
    monkeypatch,
) -> None:
    document_id = uuid4()
    fence = await _seed_document(session_factory, document_id=document_id)
    monkeypatch.setattr(
        "app.rag.indexing.run_rag_chunking",
        lambda **kwargs: _rag_chunking_result(config=kwargs["config"]),
    )

    class _StaleSourceRepository:
        def __init__(self, session) -> None:
            pass

        async def store_rag_result(
            self,
            *,
            result,
        ) -> None:
            raise RAGIndexingSourceStaleError("older source snapshot")

    monkeypatch.setattr("app.rag.indexing.RAGRepository", _StaleSourceRepository)
    service = _rag_service(
        session_factory,
        embedding_model_name="test-embedding-model",
    )

    with pytest.raises(RAGIndexingSourceStaleError, match="older source snapshot"):
        await service.run_rag_chunking(
            config=RAGChunkingConfig(max_chars=120),
            fence=fence,
        )

    events = await _events_for_document(session_factory, document_id)
    event_by_type = {event.event_name: event for event in events}
    skipped = event_by_type["document_pipeline.rag.vector_write.skipped"]
    assert skipped.level == "info"
    assert skipped.status == "skipped"
    assert skipped.error_type is None
    assert skipped.error_message is None
    assert skipped.fields["stale_source"] is True
    assert skipped.fields["vector_write_count"] == 2
    assert not [
        event
        for event in events
        if event.event_name.startswith("document_pipeline.rag.")
        and event.status == "failed"
    ]


async def test_rag_vector_write_failure_records_stage_error(
    session_factory,
    monkeypatch,
) -> None:
    document_id = uuid4()
    fence = await _seed_document(session_factory, document_id=document_id)
    monkeypatch.setattr(
        "app.rag.indexing.run_rag_chunking",
        lambda **kwargs: _rag_chunking_result(config=kwargs["config"]),
    )

    class _FailingRepository:
        def __init__(self, session) -> None:
            pass

        async def store_rag_result(
            self,
            *,
            result,
        ) -> None:
            raise RuntimeError("vector write failed")

    monkeypatch.setattr("app.rag.indexing.RAGRepository", _FailingRepository)
    service = _rag_service(
        session_factory,
        embedding_model_name="test-embedding-model",
    )

    with pytest.raises(RuntimeError, match="vector write failed"):
        await service.run_rag_chunking(
            config=RAGChunkingConfig(max_chars=120),
            fence=fence,
        )

    events = await _events_for_document(session_factory, document_id)
    failed = next(
        event
        for event in events
        if event.event_name == "document_pipeline.rag.vector_write.failed"
    )
    assert failed.level == "error"
    assert failed.status == "failed"
    assert failed.error_type == "RuntimeError"
    assert failed.error_message is None
    assert failed.fields["stage"] == "vector_write"
    assert failed.error_type == "RuntimeError"


async def _seed_document(
    session_factory,
    *,
    document_id: UUID,
    markdown: str | None = "Theorem 1. A compact statement.",
    blocks: object = _DEFAULT_BLOCKS,
    index_statements: bool = True,
    source_pdf: bytes | None = None,
    include_pdf_line_index: bool = True,
    claim_work: bool = True,
) -> RAGExecutionFence:
    if blocks is _DEFAULT_BLOCKS:
        blocks = canonical_ocr_payload(markdown or "Theorem 1.")
    source_pdf = source_pdf if source_pdf is not None else default_ocr_source_pdf()
    admission_pdf = default_ocr_source_pdf()
    async with session_factory() as session:
        session.add(
            Document(
                id=document_id,
                title="Doc",
                original_filename="doc.pdf",
                file_size=15,
                checksum_sha256="a" * 64,
                status=DocumentStatus.statements_ready,
            )
        )
        artifact = DocumentArtifact(
            document_id=document_id,
            source_pdf=admission_pdf,
            ocr_markdown=markdown if markdown and markdown.strip() else "Admission OCR",
            ocr_blocks_json=(
                blocks if blocks is not None else canonical_ocr_payload("Admission OCR")
            ),
            ocr_revision=1,
        )
        artifact.pdf_line_index_json = build_pdf_line_index(admission_pdf).to_payload()
        artifact.pdf_line_index_version = PDF_LINE_INDEX_VERSION
        session.add(artifact)
        await session.flush()
        if index_statements:
            statement = markdown or "Theorem 1."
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
                                "statement": statement,
                                "markdown_start_offset": 0,
                                "markdown_end_offset": len(statement),
                                "pdf_regions": [],
                            }
                        ],
                    }
                ),
                ocr_markdown=markdown or "Theorem 1.",
            )
        repository = _work_repository(session)
        document = await session.get(Document, document_id)
        assert document is not None
        admission = await repository.admit_prepared_handoff(
            document_id,
            expected_generation_id=document.pipeline_generation_id,
        )
        assert admission is not None
        # Admission requires complete prepared input. Corrupt it only after the
        # fence exists so these tests exercise service rejection without adding
        # a production authority bypass.
        artifact.source_pdf = source_pdf
        artifact.ocr_markdown = markdown
        artifact.ocr_blocks_json = blocks
        if not include_pdf_line_index:
            await session.execute(
                update(DocumentArtifact)
                .where(DocumentArtifact.document_id == document_id)
                .values(
                    pdf_line_index_json=null(),
                    pdf_line_index_version=None,
                )
            )
        if claim_work:
            assert await repository.claim(
                document_id,
                run_token=admission.run_token,
                expected_generation_id=admission.pipeline_generation_id,
            )
        await session.commit()
    return RAGExecutionFence(
        document_id=document_id,
        pipeline_generation_id=admission.pipeline_generation_id,
        run_token=admission.run_token,
    )


def _rag_chunking_result(
    *,
    config: RAGChunkingConfig,
) -> RAGChunkBuildResult:
    return RAGChunkBuildResult(
        chunker=RagChunkerSnapshot(
            version="test",
            config=config,
        ),
        statement_span_validation=RagStatementSpanValidationSnapshot(
            match_kind_counts=RagStatementSpanMatchCounts(
                exact=0,
                compact_whitespace=0,
                fuzzy=0,
                partial=0,
                mismatch=0,
                invalid_offsets=0,
            ),
            skipped_examples=(),
        ),
        chunks=(
            {
                "chunk_id": "chunk_001",
                "text": "First persisted chunk.",
                "search_text": "first persisted chunk",
                "pdf_regions": [],
                "line_regions": [],
            },
            {
                "chunk_id": "chunk_002",
                "text": "Second persisted chunk.",
                "search_text": "second persisted chunk",
                "pdf_regions": [],
                "line_regions": [],
                "oversized": True,
            },
        ),
    )


def _provider_rejected_persisted_blocks(content: str) -> OcrBlocksPayload:
    block = dict(canonical_ocr_block(content))
    block["persisted_app_metadata"] = {"trusted_artifact": True}
    return cast(OcrBlocksPayload, [[block]])


async def _events_for_document(
    session_factory,
    document_id: UUID,
) -> list[DiagnosticEvent]:
    del session_factory
    return [
        event
        for event in diagnostic_events
        if event.correlation.document_id == document_id
    ]
