from __future__ import annotations

import hashlib
from typing import cast
from uuid import UUID, uuid4

import pytest
from sqlalchemy import select

from app.core.config import PipelineDiagnosticDetail, Settings, get_settings
from app.document_pipeline.state import DocumentPipelineDocumentMissing
from app.documents.enums import DocumentStatus
from app.documents.models import Document, DocumentArtifact
from app.documents.repositories.artifacts import DocumentPdfLineIndexUnavailableError
from app.observability.models import ObservabilityEvent
from app.observability.contracts import CorrelationSnapshot
from app.observability.diagnostics import DiagnosticRecorder
from app.observability.stage_recorder import PipelineStageRecorder
from app.rag.drafts import RagSourceSnapshot
from app.rag.indexing import RAGIndexingService
from app.rag.models import DocumentChunk
from app.rag.ownership import (
    RAGExecutionFence,
    RAGLeasePolicy,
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
from doc_processing.retrieval.contracts import (
    RAGChunkingConfig,
    RagChunkerSnapshot,
    RagStatementSpanMatchCounts,
    RagStatementSpanValidationSnapshot,
)
from doc_processing.retrieval.rag_chunking import RAGChunkBuildResult
from tests.app.factories import default_ocr_source_pdf
from tests.app.rag.embedding_runtime import StubEmbeddingRuntime
from tests.ocr_fixtures import canonical_ocr_block, canonical_ocr_payload


_DEFAULT_BLOCKS = object()


def _rag_service(
    session_factory,
    *,
    embedding_model_name: str,
    embed_texts=None,
    diagnostic_detail: PipelineDiagnosticDetail = PipelineDiagnosticDetail.VERBOSE,
) -> RAGIndexingService:
    settings = Settings(
        _env_file=None,
        embedding_model_name=embedding_model_name,
        pipeline_diagnostic_detail=diagnostic_detail,
        diagnostic_event_persistence_enabled=True,
    )
    return RAGIndexingService(
        session_factory,
        settings=settings,
        lease_policy=RAGLeasePolicy.from_settings(settings),
        embedding_runtime=StubEmbeddingRuntime(embed_texts=embed_texts),
    )


def _work_repository(session) -> RAGWorkRepository:
    return RAGWorkRepository(
        session,
        RAGLeasePolicy.from_settings(get_settings()),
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
        ocr_markdown_sha256="a" * 64,
        ocr_blocks_sha256="b" * 64,
        source_pdf_sha256="c" * 64,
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
    assert result.source == RagSourceSnapshot(
        ocr_markdown_sha256="a" * 64,
        ocr_blocks_sha256="b" * 64,
        source_pdf_sha256="c" * 64,
    )
    layout_context = captured_chunker_kwargs["layout_context"]
    assert getattr(layout_context, "bbox_index", None) is not None

    events = await _events_for_document(session_factory, document_id)
    event_by_type = {event.event_type: event for event in events}

    for stage in ("input_load", "chunking", "embedding", "vector_write"):
        assert f"document_pipeline.rag.{stage}.started" in event_by_type
        assert f"document_pipeline.rag.{stage}.completed" in event_by_type

    chunking_completed = event_by_type["document_pipeline.rag.chunking.completed"]
    assert chunking_completed.duration_ms is not None
    assert chunking_completed.payload_json["stage"] == "chunking"
    assert chunking_completed.status == "completed"
    assert chunking_completed.payload_json["chunk_count"] == 2
    assert chunking_completed.payload_json["oversized_chunk_count"] == 1

    embedding_started = event_by_type["document_pipeline.rag.embedding.started"]
    embedding_completed = event_by_type["document_pipeline.rag.embedding.completed"]
    assert embedding_started.payload_json["chunk_count"] == 2
    assert embedding_started.payload_json["embedding_model"] == "test-embedding-model"
    assert embedding_started.payload_json["embedding_device"] == "cpu"
    assert embedding_started.payload_json["embedding_backend"] == "torch"
    assert embedding_started.payload_json["embedding_batch_size"] == 32
    assert embedding_completed.payload_json["embedding_count"] == 2
    assert embedding_completed.payload_json["embedding_model"] == "test-embedding-model"
    assert embedding_completed.payload_json["embedding_device"] == "cpu"
    assert embedding_completed.payload_json["embedding_backend"] == "torch"
    assert embedding_completed.payload_json["embedding_batch_size"] == 32

    vector_completed = event_by_type["document_pipeline.rag.vector_write.completed"]
    assert vector_completed.payload_json["chunk_count"] == 2
    assert vector_completed.payload_json["embedding_count"] == 2
    assert vector_completed.payload_json["vector_write_count"] == 2
    assert vector_completed.payload_json["upsert_count"] == 2

    assert all(event.correlation_json["pipeline_phase"] == "rag" for event in events)
    assert all(
        event.correlation_json["document_id"] == str(document_id) for event in events
    )
    assert not [event for event in events if event.status == "failed"]
    assert any(
        '"event":"document_pipeline.rag.chunking.completed"' in record.message
        and '"chunk_count":2' in record.message
        for record in caplog.records
    )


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
    event_by_type = {event.event_type: event for event in events}
    assert executed_configs == [("injected-model", "cpu", "torch", 32, True)]
    assert (
        event_by_type["document_pipeline.rag.embedding.started"].payload_json[
            "embedding_model"
        ]
        == executed_configs[0][0]
    )
    assert (
        event_by_type["document_pipeline.rag.embedding.completed"].payload_json[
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
    event_by_type = {event.event_type: event for event in events}
    assert diagnostic_flags == [False]
    assert not [event for event in events if event.status == "started"]
    for stage in ("input_load", "chunking", "embedding", "vector_write"):
        assert f"document_pipeline.rag.{stage}.completed" in event_by_type
    input_payload = event_by_type[
        "document_pipeline.rag.input_load.completed"
    ].payload_json
    assert input_payload["ocr_layout_cache_hit"] is False
    assert "ocr_layout_database_hydration_ms" not in input_payload
    assert (
        event_by_type["document_pipeline.rag.embedding.completed"].payload_json[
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
    original_report_progress = service._report_indexing_progress
    progress_updates: list[tuple[int, int]] = []

    async def track_progress(*, completed, total, fence):
        progress_updates.append((completed, total))
        await original_report_progress(completed=completed, total=total, fence=fence)

    monkeypatch.setattr(service, "_report_indexing_progress", track_progress)

    await service.run_rag_chunking(
        config=RAGChunkingConfig(max_chars=120),
        fence=fence,
    )

    assert diagnostic_flags == [False]
    assert progress_updates == [(0, 2), (2, 2)]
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
    event_by_type = {event.event_type: event for event in events}
    failed = event_by_type["document_pipeline.rag.input_load.failed"]
    assert failed.level == "error"
    assert failed.status == "failed"
    assert failed.error_type == "ValueError"
    assert failed.error_message is None
    assert failed.payload_json["stage"] == "input_load"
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
    event_by_type = {event.event_type: event for event in events}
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
    event_by_type = {event.event_type: event for event in events}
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
        DiagnosticRecorder(session_factory, service.settings),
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
    event_by_type = {event.event_type: event for event in events}
    skipped = event_by_type["document_pipeline.rag.input_load.skipped"]
    assert skipped.level == "info"
    assert skipped.status == "skipped"
    assert skipped.error_type is None
    assert skipped.error_message is None
    assert skipped.payload_json["missing_document"] is True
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
    event_by_type = {event.event_type: event for event in events}
    skipped = event_by_type["document_pipeline.rag.vector_write.skipped"]
    assert skipped.level == "info"
    assert skipped.status == "skipped"
    assert skipped.error_type is None
    assert skipped.error_message is None
    assert skipped.payload_json["missing_document"] is True
    assert skipped.payload_json["vector_write_count"] == 2
    assert not [
        event
        for event in events
        if event.event_type.startswith("document_pipeline.rag.")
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
    event_by_type = {event.event_type: event for event in events}
    skipped = event_by_type["document_pipeline.rag.vector_write.skipped"]
    assert skipped.level == "info"
    assert skipped.status == "skipped"
    assert skipped.error_type is None
    assert skipped.error_message is None
    assert skipped.payload_json["stale_source"] is True
    assert skipped.payload_json["vector_write_count"] == 2
    assert not [
        event
        for event in events
        if event.event_type.startswith("document_pipeline.rag.")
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
        if event.event_type == "document_pipeline.rag.vector_write.failed"
    )
    assert failed.level == "error"
    assert failed.status == "failed"
    assert failed.error_type == "RuntimeError"
    assert failed.error_message is None
    assert failed.payload_json["stage"] == "vector_write"
    assert failed.error_type == "RuntimeError"


async def _seed_document(
    session_factory,
    *,
    document_id: UUID,
    markdown: str | None = "Theorem 1. A compact statement.",
    blocks: object = _DEFAULT_BLOCKS,
    index_statements: bool = True,
    source_pdf: bytes | None = None,
    ocr_markdown_sha256: str | None = None,
    ocr_blocks_sha256: str | None = None,
    source_pdf_sha256: str | None = None,
    include_pdf_line_index: bool = True,
) -> RAGExecutionFence:
    if blocks is _DEFAULT_BLOCKS:
        blocks = canonical_ocr_payload(markdown or "Theorem 1.")
    source_pdf = source_pdf if source_pdf is not None else default_ocr_source_pdf()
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
        stored_source_pdf_sha256 = (
            source_pdf_sha256 or hashlib.sha256(source_pdf).hexdigest()
        )
        artifact = DocumentArtifact(
            document_id=document_id,
            source_pdf=source_pdf,
            ocr_markdown=markdown,
            ocr_markdown_sha256=ocr_markdown_sha256,
            ocr_blocks_json=blocks,
            ocr_blocks_sha256=ocr_blocks_sha256,
            source_pdf_sha256=stored_source_pdf_sha256,
        )
        if include_pdf_line_index:
            artifact.pdf_line_index_json = build_pdf_line_index(source_pdf).to_payload()
            artifact.pdf_line_index_version = PDF_LINE_INDEX_VERSION
            artifact.pdf_line_index_source_pdf_sha256 = stored_source_pdf_sha256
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
        admission = await repository.admit(
            document_id,
            request_id=None,
            allow_prepared_handoff=True,
            require_ready_artifact=False,
        )
        assert admission is not None
        assert await repository.claim(
            document_id,
            run_token=admission.run_token,
            owner_task_id="observability-test-owner",
        )
        await session.commit()
    return RAGExecutionFence(
        document_id=document_id,
        pipeline_generation_id=admission.pipeline_generation_id,
        run_token=admission.run_token,
        owner_task_id="observability-test-owner",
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
) -> list[ObservabilityEvent]:
    async with session_factory() as session:
        return (
            await session.scalars(
                select(ObservabilityEvent)
                .where(
                    ObservabilityEvent.correlation_json["document_id"].as_string()
                    == str(document_id)
                )
                .order_by(ObservabilityEvent.created_at, ObservabilityEvent.id)
            )
        ).all()
