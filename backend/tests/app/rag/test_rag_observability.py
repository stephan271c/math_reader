from __future__ import annotations

from typing import cast
from uuid import UUID, uuid4

import pytest
from sqlalchemy import select

from app.core.config import Settings
from app.document_pipeline.state import DocumentPipelineDocumentMissing
from app.documents.enums import DocumentStatus
from app.documents.models import Document, DocumentArtifact
from app.observability.models import ObservabilityEvent
from app.rag.drafts import (
    RagChunkDraft,
    RagChunkerSnapshot,
    RagIndexingResult,
    RagSourceSnapshot,
    RagStatementSpanMatchCounts,
    RagStatementSpanValidationSnapshot,
)
from app.rag.indexing import RAGIndexingService
from app.rag.models import DocumentChunk
from app.rag.repository import RAGIndexingSourceStaleError
from app.statement_index.repository import StatementIndexRepository
from app.statement_index.sanitization import AppResolvedStatements
from doc_processing.layout.bbox_index import OcrBlocksPayload
from doc_processing.layout.document_layout import DocumentLayoutSourcePdfError
from doc_processing.retrieval.contracts import RAGChunkingConfig
from tests.app.factories import default_ocr_source_pdf
from tests.ocr_fixtures import canonical_ocr_block, canonical_ocr_payload


_DEFAULT_BLOCKS = object()


async def test_rag_indexing_records_stage_events_with_counts_and_model(
    session_factory,
    monkeypatch,
) -> None:
    document_id = uuid4()
    await _seed_document(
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
        assert kwargs["document_id"] == document_id
        statement_records = kwargs["statement_records"]
        assert [record.statement_index for record in statement_records] == [0]
        assert statement_records[0].statement_text == "Theorem 1. A compact statement."
        return _rag_chunking_result(
            document_id=document_id,
            source=kwargs["source"],
            config=kwargs["config"],
        )

    def fake_embed_texts(texts, *, model_name):
        assert texts == ["First persisted chunk.", "Second persisted chunk."]
        assert model_name == "test-embedding-model"
        return [[0.1] * 1024, [0.0] * 1024]

    monkeypatch.setattr("app.rag.indexing.run_rag_chunking", fake_run_rag_chunking)
    monkeypatch.setattr("app.rag.indexing.embed_texts", fake_embed_texts)

    service = RAGIndexingService(
        session_factory,
        Settings(_env_file=None, embedding_model_name="test-embedding-model"),
    )
    result = await service.run_rag_chunking(
        document_id=document_id,
        config=config,
    )

    assert result.chunk_count == 2
    assert set(captured_chunker_kwargs) == {
        "document_id",
        "markdown_text",
        "statement_records",
        "layout_context",
        "source",
        "config",
    }
    assert captured_chunker_kwargs["markdown_text"] == (
        "Theorem 1. A compact statement."
    )
    assert captured_chunker_kwargs["config"] is config
    assert captured_chunker_kwargs["source"] == RagSourceSnapshot(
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
    assert chunking_completed.payload_json["status"] == "completed"
    assert chunking_completed.payload_json["chunk_count"] == 2
    assert chunking_completed.payload_json["oversized_chunk_count"] == 1

    embedding_started = event_by_type["document_pipeline.rag.embedding.started"]
    embedding_completed = event_by_type["document_pipeline.rag.embedding.completed"]
    assert embedding_started.payload_json["chunk_count"] == 2
    assert embedding_started.payload_json["embedding_model"] == "test-embedding-model"
    assert embedding_completed.payload_json["embedding_count"] == 2
    assert embedding_completed.payload_json["embedding_model"] == "test-embedding-model"

    vector_completed = event_by_type["document_pipeline.rag.vector_write.completed"]
    assert vector_completed.payload_json["chunk_count"] == 2
    assert vector_completed.payload_json["embedding_count"] == 2
    assert vector_completed.payload_json["vector_write_count"] == 2
    assert vector_completed.payload_json["upsert_count"] == 2

    assert all(event.pipeline_phase == "rag" for event in events)
    assert all(event.document_id == document_id for event in events)
    assert not [event for event in events if event.status == "failed"]


async def test_rag_embedding_observability_reports_executed_model(
    session_factory,
    monkeypatch,
) -> None:
    document_id = uuid4()
    await _seed_document(session_factory, document_id=document_id)
    monkeypatch.setattr(
        "app.rag.indexing.run_rag_chunking",
        lambda **kwargs: _rag_chunking_result(
            document_id=document_id,
            source=kwargs["source"],
            config=kwargs["config"],
        ),
    )
    executed_models: list[str] = []

    def fake_embed_texts(texts, *, model_name="global-model"):
        assert texts == ["First persisted chunk.", "Second persisted chunk."]
        executed_models.append(model_name)
        return [[0.1] * 1024, [0.0] * 1024]

    monkeypatch.setattr("app.rag.indexing.embed_texts", fake_embed_texts)
    service = RAGIndexingService(
        session_factory,
        Settings(_env_file=None, embedding_model_name="injected-model"),
    )

    await service.run_rag_chunking(
        document_id=document_id,
        config=RAGChunkingConfig(max_chars=120),
    )

    events = await _events_for_document(session_factory, document_id)
    event_by_type = {event.event_type: event for event in events}
    assert executed_models == ["injected-model"]
    assert (
        event_by_type["document_pipeline.rag.embedding.started"].payload_json[
            "embedding_model"
        ]
        == executed_models[0]
    )
    assert (
        event_by_type["document_pipeline.rag.embedding.completed"].payload_json[
            "embedding_model"
        ]
        == executed_models[0]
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
    await _seed_document(
        session_factory,
        document_id=document_id,
        markdown=markdown,
        blocks=blocks,
        index_statements=index_statements,
    )

    service = RAGIndexingService(
        session_factory,
        Settings(_env_file=None, embedding_model_name="test-embedding-model"),
    )

    with pytest.raises(ValueError, match=expected_message):
        await service.run_rag_chunking(
            document_id=document_id,
            config=RAGChunkingConfig(max_chars=120),
        )

    events = await _events_for_document(session_factory, document_id)
    event_by_type = {event.event_type: event for event in events}
    failed = event_by_type["document_pipeline.rag.input_load.failed"]
    assert failed.level == "error"
    assert failed.status == "failed"
    assert failed.error_type == "ValueError"
    assert expected_message in (failed.error_message or "")
    assert failed.payload_json["stage"] == "input_load"
    assert failed.payload_json["status"] == "failed"
    assert failed.payload_json["error_type"] == "ValueError"
    assert expected_message in failed.payload_json["error_message"]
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
    await _seed_document(
        session_factory,
        document_id=document_id,
        markdown=source_text,
        blocks=_provider_rejected_persisted_blocks(source_text),
        index_statements=True,
    )

    def fail_provider_parse(payload):
        raise AssertionError("persisted OCR blocks should not be provider-parsed")

    monkeypatch.setattr(
        "doc_processing.layout.bbox_index.parse_glm_ocr_blocks_payload",
        fail_provider_parse,
    )
    monkeypatch.setattr(
        "app.rag.indexing.run_rag_chunking",
        lambda **kwargs: _rag_chunking_result(
            document_id=document_id,
            source=kwargs["source"],
            config=kwargs["config"],
        ),
    )
    monkeypatch.setattr(
        "app.rag.indexing.embed_texts",
        lambda texts, *, model_name: [[0.1] * 1024, [0.0] * 1024],
    )

    service = RAGIndexingService(
        session_factory,
        Settings(_env_file=None, embedding_model_name="test-embedding-model"),
    )

    result = await service.run_rag_chunking(
        document_id=document_id,
        config=RAGChunkingConfig(max_chars=120),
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
    await _seed_document(
        session_factory,
        document_id=document_id,
        source_pdf=b"not a readable PDF",
    )

    service = RAGIndexingService(
        session_factory,
        Settings(_env_file=None, embedding_model_name="test-embedding-model"),
    )

    with pytest.raises(DocumentLayoutSourcePdfError, match="opened as a PDF"):
        await service.run_rag_chunking(
            document_id=document_id,
            config=RAGChunkingConfig(max_chars=120),
        )

    events = await _events_for_document(session_factory, document_id)
    event_by_type = {event.event_type: event for event in events}
    assert "document_pipeline.rag.input_load.started" in event_by_type
    failed = event_by_type["document_pipeline.rag.input_load.failed"]
    assert failed.error_type == "DocumentLayoutSourcePdfError"
    assert failed.payload_json["error_type"] == "DocumentLayoutSourcePdfError"
    assert "opened as a PDF" in failed.payload_json["error_message"]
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
    service = RAGIndexingService(
        session_factory,
        Settings(_env_file=None, embedding_model_name="test-embedding-model"),
    )

    with pytest.raises(DocumentPipelineDocumentMissing):
        await service.run_rag_chunking(
            document_id=document_id,
            config=RAGChunkingConfig(max_chars=120),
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
    await _seed_document(session_factory, document_id=document_id)
    monkeypatch.setattr(
        "app.rag.indexing.run_rag_chunking",
        lambda **kwargs: _rag_chunking_result(
            document_id=document_id,
            source=kwargs["source"],
            config=kwargs["config"],
        ),
    )
    monkeypatch.setattr(
        "app.rag.indexing.embed_texts",
        lambda texts, *, model_name: [[0.1] * 1024, [0.0] * 1024],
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
    service = RAGIndexingService(
        session_factory,
        Settings(_env_file=None, embedding_model_name="test-embedding-model"),
    )

    with pytest.raises(DocumentPipelineDocumentMissing):
        await service.run_rag_chunking(
            document_id=document_id,
            config=RAGChunkingConfig(max_chars=120),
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
    await _seed_document(session_factory, document_id=document_id)
    monkeypatch.setattr(
        "app.rag.indexing.run_rag_chunking",
        lambda **kwargs: _rag_chunking_result(
            document_id=document_id,
            source=kwargs["source"],
            config=kwargs["config"],
        ),
    )
    monkeypatch.setattr(
        "app.rag.indexing.embed_texts",
        lambda texts, *, model_name: [[0.1] * 1024, [0.0] * 1024],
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
    service = RAGIndexingService(
        session_factory,
        Settings(_env_file=None, embedding_model_name="test-embedding-model"),
    )

    with pytest.raises(RAGIndexingSourceStaleError, match="older source snapshot"):
        await service.run_rag_chunking(
            document_id=document_id,
            config=RAGChunkingConfig(max_chars=120),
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
    await _seed_document(session_factory, document_id=document_id)
    monkeypatch.setattr(
        "app.rag.indexing.run_rag_chunking",
        lambda **kwargs: _rag_chunking_result(
            document_id=document_id,
            source=kwargs["source"],
            config=kwargs["config"],
        ),
    )
    monkeypatch.setattr(
        "app.rag.indexing.embed_texts",
        lambda texts, *, model_name: [[0.1] * 1024, [0.0] * 1024],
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
    service = RAGIndexingService(
        session_factory,
        Settings(_env_file=None, embedding_model_name="test-embedding-model"),
    )

    with pytest.raises(RuntimeError, match="vector write failed"):
        await service.run_rag_chunking(
            document_id=document_id,
            config=RAGChunkingConfig(max_chars=120),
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
    assert failed.error_message == "vector write failed"
    assert failed.payload_json["stage"] == "vector_write"
    assert failed.payload_json["error_type"] == "RuntimeError"


async def test_rag_observability_db_failure_does_not_break_indexing(
    session_factory,
    monkeypatch,
) -> None:
    document_id = uuid4()
    await _seed_document(session_factory, document_id=document_id)
    monkeypatch.setattr(
        "app.rag.indexing.run_rag_chunking",
        lambda **kwargs: _rag_chunking_result(
            document_id=document_id,
            source=kwargs["source"],
            config=kwargs["config"],
        ),
    )
    monkeypatch.setattr(
        "app.rag.indexing.embed_texts",
        lambda texts, *, model_name: [[0.1] * 1024, [0.0] * 1024],
    )

    async def fail_record_event(self, **kwargs):
        raise RuntimeError("db logging failed")

    monkeypatch.setattr(
        "app.observability.repository.ObservabilityRepository.record_event",
        fail_record_event,
    )
    service = RAGIndexingService(
        session_factory,
        Settings(_env_file=None, embedding_model_name="test-embedding-model"),
    )

    await service.run_rag_chunking(
        document_id=document_id,
        config=RAGChunkingConfig(max_chars=120),
    )

    async with session_factory() as session:
        document = await session.get(Document, document_id)
        chunks = (
            await session.scalars(
                select(DocumentChunk)
                .where(DocumentChunk.document_id == document_id)
                .order_by(DocumentChunk.chunk_id)
            )
        ).all()

    assert document is not None
    assert document.status == DocumentStatus.indexed
    assert [chunk.chunk_id for chunk in chunks] == ["chunk_001", "chunk_002"]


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
) -> None:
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
        session.add(
            DocumentArtifact(
                document_id=document_id,
                source_pdf=source_pdf,
                ocr_markdown=markdown,
                ocr_markdown_sha256=ocr_markdown_sha256,
                ocr_blocks_json=blocks,
                ocr_blocks_sha256=ocr_blocks_sha256,
                source_pdf_sha256=source_pdf_sha256,
            )
        )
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
        await session.commit()


def _rag_chunking_result(
    *,
    document_id: UUID,
    source: RagSourceSnapshot,
    config: RAGChunkingConfig,
) -> RagIndexingResult:
    return RagIndexingResult(
        document_id=document_id,
        source=source,
        chunker=RagChunkerSnapshot(
            version="test",
            max_chars=config.max_chars,
            min_chunk_chars=config.min_chunk_chars,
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
        chunks=[
            RagChunkDraft(
                chunk_id="chunk_001",
                text="First persisted chunk.",
                search_text="first persisted chunk",
                pdf_regions=[],
                line_regions=[],
            ),
            RagChunkDraft(
                chunk_id="chunk_002",
                text="Second persisted chunk.",
                search_text="second persisted chunk",
                pdf_regions=[],
                line_regions=[],
                oversized=True,
            ),
        ],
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
                .where(ObservabilityEvent.document_id == document_id)
                .order_by(ObservabilityEvent.created_at, ObservabilityEvent.id)
            )
        ).all()
