from __future__ import annotations

import asyncio
from uuid import uuid4

import pytest
from sqlalchemy import delete, event, select

from app.core.config import Settings, get_settings
from app.document_pipeline.state import DocumentPipelineStateService
from app.documents.enums import DocumentStatus, RAGIndexingState
from app.documents.models import Document, DocumentArtifact
from app.rag.drafts import (
    RagChunkDraft,
    RagIndexingResult,
)
from app.rag.indexing import RAGIndexingService
from app.rag.models import DocumentChunk
from app.rag.ownership import (
    RAGAuthorityInvariantError,
    RAGExecutionFence,
    RAGOwnershipLostError,
    RAGWorkRepository,
    rag_embedding_plan_key,
)
from app.rag.repository import (
    RAGCheckpointRepository,
    RAGIndexingCheckpointMismatchError,
)
from app.observability.models import ObservabilityEvent
from app.statement_index.models import DocumentStatement
from app.statement_index.location_evidence import (
    LocationEvidenceAtom,
    StatementLocationEvidence,
)
from app.statement_index.repository import StatementIndexRepository
from doc_processing.layout.artifacts.ocr_content import CanonicalOcrContent
from doc_processing.layout.artifacts.pdf_line_index import build_pdf_line_index
from doc_processing.selection.alignment_source import AlignmentSourceSnapshot
from doc_processing.text_spans import TextSpan
from doc_processing.retrieval.contracts import (
    RAGChunkingConfig,
    RagChunkerSnapshot,
    RagStatementSpanMatchCounts,
    RagStatementSpanValidationSnapshot,
)
from doc_processing.retrieval.rag_chunking import RAGChunkBuildResult
from tests.app.document_pipeline.document_seed_helpers import seed_ocr_ready_document
from tests.app.factories import default_ocr_source_pdf
from tests.app.rag.embedding_runtime import StubEmbeddingRuntime
from tests.ocr_fixtures import canonical_ocr_payload
from tests.rag_fixtures import rag_chunking_source_fixture


_EMPTY_STATEMENT_SPAN_VALIDATION = RagStatementSpanValidationSnapshot(
    match_kind_counts=RagStatementSpanMatchCounts(
        exact=0,
        compact_whitespace=0,
        fuzzy=0,
        partial=0,
        mismatch=0,
        invalid_offsets=0,
    ),
    skipped_examples=(),
)


def _work_repository(session) -> RAGWorkRepository:
    return RAGWorkRepository(session)


def _checkpoint_repository(session) -> RAGCheckpointRepository:
    return RAGCheckpointRepository(session)


def _rag_service(
    session_factory,
    *,
    embed_texts=None,
    persist_diagnostics: bool = False,
) -> RAGIndexingService:
    settings = get_settings()
    if persist_diagnostics:
        settings = settings.model_copy(
            update={"diagnostic_event_persistence_enabled": True}
        )
    return RAGIndexingService(
        session_factory,
        settings=settings,
        embedding_runtime=StubEmbeddingRuntime(embed_texts=embed_texts),
    )


def _chunking_result(
    *,
    config: RAGChunkingConfig,
    chunks: list[dict[str, object]],
) -> RAGChunkBuildResult:
    return RAGChunkBuildResult(
        chunker=RagChunkerSnapshot(
            version="test",
            config=config,
        ),
        statement_span_validation=_EMPTY_STATEMENT_SPAN_VALIDATION,
        chunks=tuple(chunks),
    )


def _checkpoint_result(document_id, *, chunk_count: int = 5) -> RagIndexingResult:
    return RagIndexingResult(
        document_id=document_id,
        ocr_revision=1,
        chunker=RagChunkerSnapshot(
            version="test",
            config=RAGChunkingConfig(max_chars=120, min_chunk_chars=0),
        ),
        statement_span_validation=_EMPTY_STATEMENT_SPAN_VALIDATION,
        chunks=tuple(
            RagChunkDraft(
                chunk_id=f"chunk_{index:03d}",
                text=f"Chunk {index}",
                search_text=f"chunk {index}",
                pdf_regions=(),
                line_regions=(),
            )
            for index in range(chunk_count)
        ),
    )


async def _claim_fence(
    session_factory,
    document_id,
) -> RAGExecutionFence:
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        token = uuid4()
        document.status = DocumentStatus.chunks_pending
        document.rag_indexing_state = RAGIndexingState.queued
        document.rag_indexing_run_token = token
        assert await _work_repository(session).claim(
            document_id,
            run_token=token,
            expected_generation_id=document.pipeline_generation_id,
        )
        generation_id = document.pipeline_generation_id
        await session.commit()
    return RAGExecutionFence(
        document_id=document_id,
        run_token=token,
        pipeline_generation_id=generation_id,
    )


async def _claim_plan(
    session_factory,
    fence: RAGExecutionFence,
    result: RagIndexingResult,
) -> None:
    async with session_factory() as session:
        await _work_repository(session).claim_embedding_plan(
            fence=fence,
            plan_key=rag_embedding_plan_key(
                result,
                model_name=get_settings().embedding_model_name,
                backend=get_settings().embedding_backend,
                dimensions=get_settings().pgvector_dimensions,
            ),
        )
        await session.commit()


async def test_document_pipeline_service_stores_rag_chunks(
    session_factory, monkeypatch
) -> None:
    document_id = uuid4()
    source_fixture = rag_chunking_source_fixture()
    await seed_ocr_ready_document(
        session_factory,
        document_id=document_id,
        markdown=source_fixture.markdown,
        blocks=source_fixture.ocr_blocks,
        resolved_statements=source_fixture.resolved_statements,
        source_pdf=source_fixture.source_pdf,
    )

    service = _rag_service(session_factory, persist_diagnostics=True)
    config = RAGChunkingConfig(max_chars=120, min_chunk_chars=20)
    fence = await _claim_fence(session_factory, document_id)
    result = await service.run_rag_chunking(
        config=config,
        fence=fence,
    )

    assert result.chunk_count == 2
    assert result.chunker.config is config
    assert result.to_manifest_metadata()["chunk_count"] == 2

    async with session_factory() as session:
        document = await session.get(Document, document_id)
        artifact = await session.scalar(
            select(DocumentArtifact).where(DocumentArtifact.document_id == document_id)
        )
        chunk_rows = list(
            (
                await session.scalars(
                    select(DocumentChunk)
                    .where(DocumentChunk.document_id == document_id)
                    .order_by(DocumentChunk.chunk_id)
                )
            ).all()
        )
        assert document is not None
        assert artifact is not None
        assert document.status == DocumentStatus.indexed
        expected_chunker_config = {
            "max_chars": 120,
            "min_chunk_chars": 20,
        }
        expected_manifest = {
            "document_id": str(document_id),
            "ocr_revision": artifact.ocr_revision,
            "chunker_version": "3",
            "chunker_config": expected_chunker_config,
            "chunk_count": 2,
            "oversized_chunk_count": 0,
            "statement_span_validation": {
                "accepted_count": 1,
                "skipped_count": 0,
                "match_kind_counts": {
                    "exact": 1,
                    "compact_whitespace": 0,
                    "fuzzy": 0,
                    "partial": 0,
                    "mismatch": 0,
                    "invalid_offsets": 0,
                },
                "skipped_examples": [],
            },
            "location_atoms": {
                "canonical_atom_count": 1,
                "best_effort_atom_count": 0,
                "statement_atom_count": 1,
                "proof_atom_count": 0,
                "multi_atom_row_count": 0,
                "oversized_contiguous_atom_count": 0,
                "protected_gap_chars_avoided": 0,
                "size_distribution": {
                    "up_to_100": 1,
                    "from_101_to_500": 0,
                    "from_501_to_1000": 0,
                    "from_1001_to_4000": 0,
                    "over_4000": 0,
                },
            },
        }
        assert artifact.rag_manifest_json == expected_manifest
        assert [row.chunk_id for row in chunk_rows] == ["chunk_001", "chunk_002"]
        assert [row.text for row in chunk_rows] == [
            "# Section\n\nIntroductory text before the theorem statement.",
            (
                "Theorem 1. For every epsilon there exists delta.\n\n"
                "Closing paragraph after the theorem statement."
            ),
        ]
        assert [row.search_text for row in chunk_rows] == [
            "section introductory text before the theorem statement",
            (
                "theorem 1 for every epsilon there exists delta closing paragraph "
                "after the theorem statement"
            ),
        ]
        intro_chunk, statement_chunk = chunk_rows
        assert intro_chunk.statement_indices_json == []
        assert intro_chunk.pdf_regions_json == []
        assert intro_chunk.line_regions_json == []

        assert statement_chunk.statement_indices_json == [3]
        assert statement_chunk.markdown_start_line == 5
        assert statement_chunk.markdown_end_line == 7
        assert statement_chunk.markdown_start_offset == 60
        assert statement_chunk.markdown_end_offset == 156
        assert statement_chunk.source_offsets == {"start": 60, "end": 156}
        assert statement_chunk.page_indices_json == [0]
        assert statement_chunk.page_start_index == 0
        assert statement_chunk.page_end_index == 0
        assert statement_chunk.pdf_regions_json == [source_fixture.expected_pdf_region]
        assert statement_chunk.line_regions_json == [
            source_fixture.expected_line_region
        ]
        input_load_event = await session.scalar(
            select(ObservabilityEvent).where(
                ObservabilityEvent.correlation_json["document_id"].as_string()
                == str(document_id),
                ObservabilityEvent.event_type
                == "document_pipeline.rag.input_load.completed",
            )
        )
        assert input_load_event is not None
        assert input_load_event.payload_json["alignment_mode"] == "dynamic"
        assert (
            input_load_event.payload_json["alignment_fallback_reason"]
            == "alignment_unavailable"
        )
        assert input_load_event.payload_json["ocr_layout_cache_hit"] is False
        for field_name in (
            "ocr_layout_database_hydration_ms",
            "ocr_layout_alignment_hydration_ms",
            "ocr_layout_context_construction_ms",
            "ocr_layout_cache_build_duration_ms",
            "ocr_layout_cache_entry_count",
            "ocr_layout_cache_eviction_count",
        ):
            assert field_name not in input_load_event.payload_json


async def test_rag_chunking_allows_empty_statement_rows(
    session_factory, app_factory, monkeypatch
) -> None:
    """Empty statement indexes catch result-only RAG success without persisted rows."""
    statement = "Text with no extracted statements."
    document_id = await app_factory.create_ocr_ready_document(
        ocr_markdown=statement,
        ocr_blocks_json=canonical_ocr_payload(statement),
    )

    def fake_run_rag_chunking(**kwargs):
        assert kwargs["statement_records"] == []
        assert "resolved_payload" not in kwargs
        return _chunking_result(
            config=kwargs["config"],
            chunks=[
                {
                    "chunk_id": "chunk_001",
                    "text": "Chunk without statement attachments.",
                    "search_text": "chunk without statement attachments",
                    "pdf_regions": [],
                    "line_regions": [],
                    "statement_indices": [],
                }
            ],
        )

    monkeypatch.setattr("app.rag.indexing.run_rag_chunking", fake_run_rag_chunking)
    service = _rag_service(session_factory)
    fence = await _claim_fence(session_factory, document_id)
    result = await service.run_rag_chunking(
        config=RAGChunkingConfig(max_chars=120),
        fence=fence,
    )

    assert result.chunk_count == 1

    async with session_factory() as session:
        document = await session.get(Document, document_id)
        artifact = await session.get(DocumentArtifact, document_id)
        chunk_rows = list(
            (
                await session.scalars(
                    select(DocumentChunk).where(
                        DocumentChunk.document_id == document_id
                    )
                )
            ).all()
        )
        statement_rows = list(
            (
                await session.scalars(
                    select(DocumentStatement).where(
                        DocumentStatement.document_id == document_id
                    )
                )
            ).all()
        )

    assert document is not None
    assert artifact is not None
    assert document.status == DocumentStatus.indexed
    assert artifact.rag_manifest_json["chunk_count"] == 1
    assert len(chunk_rows) == 1
    assert chunk_rows[0].text == "Chunk without statement attachments."
    assert chunk_rows[0].statement_indices_json == []
    assert statement_rows == []


async def test_result_document_mismatch_fails_before_checkpoint_or_final_write(
    session_factory,
    app_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document_id = await app_factory.create_ocr_ready_document(
        ocr_markdown="A retained OCR block.",
        ocr_blocks_json=canonical_ocr_payload("A retained OCR block."),
    )
    other_document_id = uuid4()
    fence = await _claim_fence(session_factory, document_id)
    service = _rag_service(session_factory)

    async def mismatched_result(**_kwargs):
        return _checkpoint_result(other_document_id, chunk_count=1)

    monkeypatch.setattr(service, "_build_rag_result_observed", mismatched_result)

    with pytest.raises(
        RAGAuthorityInvariantError,
        match=rf"{other_document_id}.*{document_id}",
    ):
        await service.run_rag_chunking(
            config=RAGChunkingConfig(max_chars=120),
            fence=fence,
        )

    async with session_factory() as session:
        document = await session.get(Document, document_id)
        chunks = list(
            await session.scalars(
                select(DocumentChunk).where(
                    DocumentChunk.document_id.in_([document_id, other_document_id])
                )
            )
        )
    assert document is not None
    assert document.rag_indexing_state == RAGIndexingState.active
    assert document.rag_embedding_plan_key is None
    assert chunks == []


async def test_rag_indexing_releases_session_during_chunking_and_embedding(
    session_factory,
    monkeypatch,
) -> None:
    document_id = uuid4()
    statement = "Theorem 1. Session boundaries stay short."
    resolved = {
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
        "summary": {},
    }
    ocr_blocks = canonical_ocr_payload(statement)
    await seed_ocr_ready_document(
        session_factory,
        document_id=document_id,
        markdown=statement,
        blocks=ocr_blocks,
        resolved_statements=resolved,
        source_pdf=default_ocr_source_pdf(),
    )

    class _TrackedSessionContext:
        def __init__(self, session_context, tracker) -> None:
            self._session_context = session_context
            self._tracker = tracker

        async def __aenter__(self):
            session = await self._session_context.__aenter__()
            self._tracker.active_count += 1
            return session

        async def __aexit__(self, *exc_info):
            try:
                return await self._session_context.__aexit__(*exc_info)
            finally:
                self._tracker.active_count -= 1

    class _TrackedSessionFactory:
        def __init__(self, factory) -> None:
            self._factory = factory
            self.active_count = 0

        def __call__(self):
            return _TrackedSessionContext(self._factory(), self)

    tracked_session_factory = _TrackedSessionFactory(session_factory)
    observed_active_counts: list[int] = []

    def fake_run_rag_chunking(**kwargs):
        observed_active_counts.append(tracked_session_factory.active_count)
        assert kwargs["markdown_text"] == statement
        assert "resolved_payload" not in kwargs
        statement_records = kwargs["statement_records"]
        assert [record.statement_index for record in statement_records] == [0]
        assert statement_records[0].statement_text == statement
        assert "ocr_blocks" not in kwargs
        assert "source_pdf" not in kwargs
        assert kwargs["layout_context"].bbox_index is not None
        return _chunking_result(
            config=kwargs["config"],
            chunks=[
                {
                    "chunk_id": "chunk_001",
                    "text": "Persisted chunk text.",
                    "search_text": "persisted chunk text",
                    "pdf_regions": [],
                    "line_regions": [],
                }
            ],
        )

    def fake_embed_texts(texts, **kwargs):
        observed_active_counts.append(tracked_session_factory.active_count)
        assert texts == ["Persisted chunk text."]
        return [[0.2] * 1024]

    monkeypatch.setattr("app.rag.indexing.run_rag_chunking", fake_run_rag_chunking)
    service = _rag_service(
        tracked_session_factory,
        embed_texts=fake_embed_texts,
    )
    fence = await _claim_fence(session_factory, document_id)
    result = await service.run_rag_chunking(
        config=RAGChunkingConfig(max_chars=120),
        fence=fence,
    )

    assert result.chunk_count == 1
    assert observed_active_counts == [0, 0]
    assert tracked_session_factory.active_count == 0

    async with session_factory() as session:
        document = await session.get(Document, document_id)
        artifact = await session.get(DocumentArtifact, document_id)
        chunk = await session.scalar(
            select(DocumentChunk).where(DocumentChunk.document_id == document_id)
        )

    assert document is not None
    assert artifact is not None
    assert chunk is not None
    assert document.status == DocumentStatus.indexed
    assert artifact.rag_manifest_json == result.to_manifest_metadata()
    assert chunk.text == "Persisted chunk text."


async def test_rag_embedding_persists_progress_after_each_batch(
    session_factory,
    app_factory,
) -> None:
    document_id = await app_factory.create_document(
        status=DocumentStatus.indexing_pending
    )
    fence = await _claim_fence(session_factory, document_id)
    result = _checkpoint_result(document_id)
    await _claim_plan(session_factory, fence, result)
    embedded_batches: list[list[str]] = []

    def fake_embed_texts(texts, **kwargs):
        assert kwargs["batch_size"] == 2
        embedded_batches.append(texts)
        return [[float(index), 1.0] for index, _text in enumerate(texts)]

    settings = Settings(
        _env_file=None,
        embedding_batch_size=2,
        pgvector_dimensions=2,
    )
    service = RAGIndexingService(
        session_factory,
        settings=settings,
        embedding_runtime=StubEmbeddingRuntime(embed_texts=fake_embed_texts),
    )
    embedded_result = await service._embed_chunks(
        result,
        embedding_model="test-model",
        embedding_device="cpu",
        embedding_backend="torch",
        embedding_batch_size=2,
        collect_diagnostics=False,
        fence=fence,
    )

    assert embedded_batches == [
        ["Chunk 0", "Chunk 1"],
        ["Chunk 2", "Chunk 3"],
        ["Chunk 4"],
    ]
    assert len(embedded_result.chunks) == 5
    async with session_factory() as session:
        document = await session.get(Document, document_id)
    assert document is not None
    assert document.processing_progress_json == {
        "phase": "embedding",
        "completed": 5,
        "total": 5,
        "unit": "chunks",
        "message": None,
    }


async def test_rag_embedding_resumes_from_persisted_chunk_vectors(
    session_factory,
    app_factory,
    monkeypatch,
) -> None:
    document_id = await app_factory.create_document(
        status=DocumentStatus.indexing_pending
    )
    fence = await _claim_fence(session_factory, document_id)
    result = _checkpoint_result(document_id)
    await _claim_plan(session_factory, fence, result)
    settings = Settings(
        _env_file=None,
        embedding_batch_size=2,
        pgvector_dimensions=2,
    )
    first_run_batches: list[list[str]] = []

    def interrupted_embed_texts(texts, **_kwargs):
        first_run_batches.append(texts)
        if len(first_run_batches) == 2:
            raise RuntimeError("worker interrupted")
        return [[1.0, 0.0] for _text in texts]

    with pytest.raises(RuntimeError, match="worker interrupted"):
        await RAGIndexingService(
            session_factory,
            settings=settings,
            embedding_runtime=StubEmbeddingRuntime(embed_texts=interrupted_embed_texts),
        )._embed_chunks(
            result,
            embedding_model="test-model",
            embedding_device="cpu",
            embedding_backend="torch",
            embedding_batch_size=2,
            collect_diagnostics=False,
            fence=fence,
        )

    async with session_factory() as session:
        checkpoint_rows = list(
            (
                await session.scalars(
                    select(DocumentChunk)
                    .where(DocumentChunk.document_id == document_id)
                    .order_by(DocumentChunk.chunk_id)
                )
            ).all()
        )
        document = await session.get(Document, document_id)
    assert first_run_batches == [["Chunk 0", "Chunk 1"], ["Chunk 2", "Chunk 3"]]
    assert [row.embedding is not None for row in checkpoint_rows] == [
        True,
        True,
        False,
        False,
        False,
    ]
    assert document is not None
    assert document.processing_progress_json == {
        "phase": "embedding",
        "completed": 2,
        "total": 5,
        "unit": "chunks",
        "message": None,
    }

    resumed_batches: list[list[str]] = []

    def resumed_embed_texts(texts, **_kwargs):
        resumed_batches.append(texts)
        return [[0.0, 1.0] for _text in texts]

    await _claim_plan(session_factory, fence, result)
    embedded_result = await RAGIndexingService(
        session_factory,
        settings=settings,
        embedding_runtime=StubEmbeddingRuntime(embed_texts=resumed_embed_texts),
    )._embed_chunks(
        result,
        embedding_model="test-model",
        embedding_device="cpu",
        embedding_backend="torch",
        embedding_batch_size=2,
        collect_diagnostics=False,
        fence=fence,
    )

    assert resumed_batches == [["Chunk 2", "Chunk 3"], ["Chunk 4"]]
    assert len(embedded_result.chunks) == 5
    async with session_factory() as session:
        remaining = list(
            (
                await session.scalars(
                    select(DocumentChunk).where(
                        DocumentChunk.document_id == document_id,
                        DocumentChunk.embedding.is_(None),
                    )
                )
            ).all()
        )
    assert remaining == []

    await _claim_plan(session_factory, fence, result)
    complete_result = await RAGIndexingService(
        session_factory,
        settings=settings,
        embedding_runtime=StubEmbeddingRuntime(
            embed_texts=lambda *_args, **_kwargs: pytest.fail(
                "a complete matching checkpoint must not be embedded again"
            )
        ),
    )._embed_chunks(
        result,
        embedding_model="test-model",
        embedding_device="cpu",
        embedding_backend="torch",
        embedding_batch_size=2,
        collect_diagnostics=False,
        fence=fence,
    )
    assert len(complete_result.chunks) == 5


@pytest.mark.parametrize("mismatch", ["missing", "unexpected"])
async def test_checkpoint_chunk_identity_mismatch_is_rejected(
    session_factory,
    app_factory,
    mismatch: str,
) -> None:
    document_id = await app_factory.create_document(
        status=DocumentStatus.indexing_pending
    )
    fence = await _claim_fence(session_factory, document_id)
    result = _checkpoint_result(document_id, chunk_count=2)
    await _claim_plan(session_factory, fence, result)
    async with session_factory() as session:
        await _checkpoint_repository(session).load_or_create_chunk_embeddings(
            result=result,
            fence=fence,
        )
        await session.commit()

    async with session_factory() as session:
        if mismatch == "missing":
            await session.execute(
                delete(DocumentChunk).where(
                    DocumentChunk.document_id == document_id,
                    DocumentChunk.chunk_id == "chunk_001",
                )
            )
        else:
            session.add(
                DocumentChunk(
                    document_id=document_id,
                    chunk_id="unexpected",
                    text="Unexpected checkpoint",
                    search_text="unexpected checkpoint",
                )
            )
        await session.commit()

    async with session_factory() as session:
        await _work_repository(session).claim_embedding_plan(
            fence=fence,
            plan_key=rag_embedding_plan_key(
                result,
                model_name=get_settings().embedding_model_name,
                backend=get_settings().embedding_backend,
                dimensions=get_settings().pgvector_dimensions,
            ),
        )
        with pytest.raises(
            RAGIndexingCheckpointMismatchError,
            match=rf"{document_id}.*current indexing plan",
        ):
            await _checkpoint_repository(session).load_or_create_chunk_embeddings(
                result=result,
                fence=fence,
            )


async def test_checkpoint_resume_selects_only_identity_and_embedding(
    session_factory,
    app_factory,
) -> None:
    document_id = await app_factory.create_document(
        status=DocumentStatus.indexing_pending
    )
    fence = await _claim_fence(session_factory, document_id)
    result = _checkpoint_result(document_id, chunk_count=2)
    await _claim_plan(session_factory, fence, result)
    async with session_factory() as session:
        await _checkpoint_repository(session).load_or_create_chunk_embeddings(
            result=result,
            fence=fence,
        )
        await session.commit()

    selected_statements: list[str] = []

    def capture_statement(
        connection, cursor, statement, parameters, context, executemany
    ) -> None:
        del connection, cursor, parameters, context, executemany
        if statement.lstrip().upper().startswith("SELECT") and (
            "FROM document_chunks" in statement
        ):
            selected_statements.append(statement)

    async with session_factory() as session:
        assert session.bind is not None
        event.listen(
            session.bind.sync_engine, "before_cursor_execute", capture_statement
        )
        try:
            await _work_repository(session).claim_embedding_plan(
                fence=fence,
                plan_key=rag_embedding_plan_key(
                    result,
                    model_name=get_settings().embedding_model_name,
                    backend=get_settings().embedding_backend,
                    dimensions=get_settings().pgvector_dimensions,
                ),
            )
            embeddings = await RAGCheckpointRepository(
                session
            ).load_or_create_chunk_embeddings(
                result=result,
                fence=fence,
            )
        finally:
            event.remove(
                session.bind.sync_engine,
                "before_cursor_execute",
                capture_statement,
            )

    assert embeddings == {"chunk_000": None, "chunk_001": None}
    assert len(selected_statements) == 1
    selected_sql = selected_statements[0]
    assert "document_chunks.chunk_id" in selected_sql
    assert "document_chunks.embedding" in selected_sql
    for unneeded_column in (
        "document_chunks.text",
        "document_chunks.search_text",
        "document_chunks.source_offsets",
        "document_chunks.markdown_start_offset",
        "document_chunks.markdown_end_offset",
        "document_chunks.markdown_start_line",
        "document_chunks.markdown_end_line",
        "document_chunks.page_start_index",
        "document_chunks.page_end_index",
        "document_chunks.page_indices_json",
        "document_chunks.pdf_regions_json",
        "document_chunks.line_regions_json",
        "document_chunks.statement_indices_json",
        "document_chunks.math_spans_json",
        "document_chunks.is_oversized",
    ):
        assert unneeded_column not in selected_sql


async def test_existing_checkpoint_hydration_preserves_committed_progress_until_batch(
    session_factory,
    app_factory,
) -> None:
    document_id = await app_factory.create_document(
        status=DocumentStatus.indexing_pending
    )
    fence = await _claim_fence(session_factory, document_id)
    result = _checkpoint_result(document_id, chunk_count=2)
    await _claim_plan(session_factory, fence, result)
    persisted_progress = {
        "phase": "embedding",
        "completed": 0,
        "total": 2,
        "unit": "chunks",
        "message": None,
    }
    async with session_factory() as session:
        repository = _checkpoint_repository(session)
        await repository.load_or_create_chunk_embeddings(result=result, fence=fence)
        chunk = await session.scalar(
            select(DocumentChunk).where(DocumentChunk.chunk_id == "chunk_000")
        )
        document = await session.get(Document, document_id)
        assert chunk is not None
        assert document is not None
        chunk.embedding = [1.0] * get_settings().pgvector_dimensions
        document.processing_progress_json = persisted_progress
        await session.commit()

    async with session_factory() as session:
        embeddings = await _checkpoint_repository(
            session
        ).load_or_create_chunk_embeddings(result=result, fence=fence)
        document = await session.get(Document, document_id)
        assert document is not None
        assert embeddings["chunk_000"] is not None
        assert embeddings["chunk_001"] is None
        assert document.processing_progress_json == persisted_progress
        await session.commit()

    async with session_factory() as session:
        await _checkpoint_repository(session).store_chunk_embeddings(
            embeddings={
                "chunk_001": [2.0] * get_settings().pgvector_dimensions,
            },
            fence=fence,
            completed=2,
            total=2,
            expected_dimensions=get_settings().pgvector_dimensions,
        )
        await session.commit()

    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        assert document.processing_progress_json == {
            "phase": "embedding",
            "completed": 2,
            "total": 2,
            "unit": "chunks",
            "message": None,
        }


async def test_duplicate_embedding_batch_accepts_already_committed_checkpoints(
    session_factory,
    app_factory,
) -> None:
    document_id = await app_factory.create_document(
        status=DocumentStatus.indexing_pending
    )
    fence = await _claim_fence(session_factory, document_id)
    result = _checkpoint_result(document_id, chunk_count=2)
    await _claim_plan(session_factory, fence, result)

    embeddings = {
        "chunk_000": [1.0] * get_settings().pgvector_dimensions,
        "chunk_001": [2.0] * get_settings().pgvector_dimensions,
    }
    async with session_factory() as session:
        repository = _checkpoint_repository(session)
        await repository.load_or_create_chunk_embeddings(result=result, fence=fence)
        await repository.store_chunk_embeddings(
            embeddings=embeddings,
            fence=fence,
            completed=2,
            total=2,
            expected_dimensions=get_settings().pgvector_dimensions,
        )
        await session.commit()

    async with session_factory() as session:
        await _checkpoint_repository(session).store_chunk_embeddings(
            embeddings=embeddings,
            fence=fence,
            completed=2,
            total=2,
            expected_dimensions=get_settings().pgvector_dimensions,
        )
        await session.commit()

    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        assert document.processing_progress_json == {
            "phase": "embedding",
            "completed": 2,
            "total": 2,
            "unit": "chunks",
            "message": None,
        }


async def test_rag_statement_source_query_selects_only_consumed_columns(
    session_factory,
) -> None:
    document_id = uuid4()
    async with session_factory() as session:
        session.add(
            Document(
                id=document_id,
                title="Doc",
                original_filename="doc.pdf",
                file_size=10,
                checksum_sha256="a" * 64,
                status=DocumentStatus.statements_ready,
            )
        )
        session.add_all(
            [
                DocumentStatement(
                    document_id=document_id,
                    statement_index=0,
                    statement_type="Theorem",
                    author_label="2",
                    system_number="1",
                    statement_text="Later theorem.",
                    markdown_start_offset=20,
                    markdown_end_offset=34,
                    markdown_start_line=2,
                    markdown_end_line=2,
                    page_start_index=9,
                    page_end_index=9,
                    page_indices_json=[9],
                    pdf_regions_json=[{"page_index": 1, "bbox_2d": [1, 2, 3, 4]}],
                    line_regions_json=[
                        {
                            "page_index": 1,
                            "block_index": 2,
                            "line_index": 3,
                            "bbox_2d": [1, 2, 3, 4],
                        }
                    ],
                    statement_location_json=StatementLocationEvidence(
                        atoms=(
                            LocationEvidenceAtom(
                                source_kind="statement",
                                span=TextSpan(20, 34),
                                method="exact_raw",
                                start_evidence="raw_exact",
                                end_evidence="raw_exact",
                                canonical=True,
                                atomic_chunk_protection=True,
                            ),
                        )
                    ).to_payload(),
                    proof_markdown_start_offset=35,
                    proof_markdown_end_offset=40,
                    proof_markdown_start_line=3,
                    proof_markdown_end_line=3,
                    proof_page_start_index=9,
                    proof_page_end_index=9,
                    proof_page_indices_json=[9],
                    proof_pdf_regions_json=[{"page_index": 1, "bbox_2d": [5, 6, 7, 8]}],
                    proof_line_regions_json=[
                        {
                            "page_index": 1,
                            "block_index": 2,
                            "line_index": 4,
                            "bbox_2d": [5, 6, 7, 8],
                        }
                    ],
                    equations=["unused"],
                    references=[1],
                    used_by=[3],
                ),
                DocumentStatement(
                    document_id=document_id,
                    statement_index=1,
                    statement_type="Lemma",
                    author_label=None,
                    system_number="1",
                    statement_text="Earlier lemma.",
                    pdf_regions_json=[],
                    proof_pdf_regions_json=[],
                    statement_location_json=StatementLocationEvidence(
                        atoms=(
                            LocationEvidenceAtom(
                                source_kind="statement",
                                span=TextSpan(0, 14),
                                method="weak_interval",
                                start_evidence="matched_interval",
                                end_evidence="matched_interval",
                                atomic_chunk_protection=True,
                            ),
                        )
                    ).to_payload(),
                ),
            ]
        )
        await session.commit()

    statements: list[str] = []

    def capture_statement(
        connection, cursor, statement, parameters, context, executemany
    ) -> None:
        del connection, cursor, parameters, context, executemany
        if statement.lstrip().upper().startswith("SELECT") and (
            "FROM document_statements" in statement
        ):
            statements.append(statement)

    async with session_factory() as session:
        assert session.bind is not None
        event.listen(
            session.bind.sync_engine, "before_cursor_execute", capture_statement
        )
        try:
            records = await StatementIndexRepository(
                session
            ).list_rag_sources_by_document(document_id=document_id)
        finally:
            event.remove(
                session.bind.sync_engine,
                "before_cursor_execute",
                capture_statement,
            )

    assert [record.statement_index for record in records] == [0, 1]
    assert records[0].proof_markdown_start_offset == 35
    assert records[0].proof_pdf_regions[0].bbox_2d == (5.0, 6.0, 7.0, 8.0)
    assert records[0].statement_location is not None
    assert records[0].statement_location.atoms[0].atomic_chunk_protection is True
    assert records[0].line_regions[0].bbox_2d == (1.0, 2.0, 3.0, 4.0)
    assert records[1].markdown_start_offset is None
    assert records[1].statement_location is not None
    assert records[1].statement_location.atoms[0].atomic_chunk_protection is True
    assert len(statements) == 1
    selected_sql = statements[0]
    assert "document_statement_labels" not in selected_sql
    for unused_column in (
        "proof_text",
        "markdown_start_line",
        "page_indices_json",
        "proof_page_indices_json",
        "equations",
        "references",
        "used_by",
    ):
        assert unused_column not in selected_sql


async def test_source_replacement_rejects_stale_fence_before_rag_write(
    session_factory,
) -> None:
    document_id = uuid4()
    await seed_ocr_ready_document(
        session_factory,
        document_id=document_id,
        markdown="Old OCR source.",
        blocks=canonical_ocr_payload("Old OCR source."),
        source_pdf=default_ocr_source_pdf(),
    )
    fence = await _claim_fence(session_factory, document_id)

    result = RagIndexingResult(
        document_id=document_id,
        ocr_revision=1,
        chunker=RagChunkerSnapshot(
            version="test",
            config=RAGChunkingConfig(max_chars=120, min_chunk_chars=0),
        ),
        statement_span_validation=_EMPTY_STATEMENT_SPAN_VALIDATION,
        chunks=[
            RagChunkDraft(
                chunk_id="stale_chunk",
                text="Stale chunk text.",
                search_text="stale chunk text",
                pdf_regions=[],
                line_regions=[],
            )
        ],
    )
    stale_result = result.with_embeddings(
        [[0.1] * 1024],
        expected_dimensions=1024,
    )
    async with session_factory() as checkpoint_session:
        checkpoint_session.add(
            DocumentChunk(
                document_id=document_id,
                chunk_id="stale_chunk",
                text="Stale chunk text.",
                search_text="stale chunk text",
                embedding=[0.1] * 1024,
            )
        )
        await checkpoint_session.commit()
    replacement_pdf = default_ocr_source_pdf()
    replacement_source = AlignmentSourceSnapshot(
        pipeline_generation_id=fence.pipeline_generation_id,
        content=CanonicalOcrContent(
            markdown="New OCR source.",
            blocks=canonical_ocr_payload("New OCR source."),
        ),
    )
    service = _rag_service(session_factory)

    async with session_factory() as replacement_session:
        document = await replacement_session.get(Document, document_id)
        assert document is not None
        await DocumentPipelineStateService(replacement_session).store_ocr_success(
            document_id=document_id,
            expected_generation_id=document.pipeline_generation_id,
            source=replacement_source,
            pdf_line_index=build_pdf_line_index(replacement_pdf),
        )

        stale_persistence = asyncio.create_task(
            service._publish_index(
                result=stale_result,
                fence=fence,
            )
        )
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(asyncio.shield(stale_persistence), timeout=0.1)

        await replacement_session.commit()

    with pytest.raises(RAGOwnershipLostError):
        await asyncio.wait_for(stale_persistence, timeout=5)

    async with session_factory() as session:
        document = await session.get(Document, document_id)
        artifact = await session.get(DocumentArtifact, document_id)
        chunks = list(
            (
                await session.scalars(
                    select(DocumentChunk).where(
                        DocumentChunk.document_id == document_id
                    )
                )
            ).all()
        )

    assert document is not None
    assert artifact is not None
    assert document.status == DocumentStatus.ocr_ready
    assert artifact.rag_manifest_json is None
    assert artifact.ocr_markdown == replacement_source.content.markdown
    assert chunks == []
