from __future__ import annotations

import asyncio
from uuid import uuid4

import pytest
from sqlalchemy import event, select

from app.document_pipeline.state import DocumentPipelineStateService
from app.documents.enums import DocumentStatus
from app.documents.models import Document, DocumentArtifact
from app.rag.drafts import (
    RagChunkDraft,
    RagIndexingResult,
    RagSourceSnapshot,
)
from app.rag.indexing import RAGIndexingService
from app.rag.models import DocumentChunk
from app.rag.repository import RAGIndexingSourceStaleError
from app.observability.models import ObservabilityEvent
from app.statement_index.models import DocumentStatement
from app.statement_index.repository import StatementIndexRepository
from doc_processing.layout.ocr_content import CanonicalOcrContent
from doc_processing.layout.pdf_line_index import build_pdf_line_index
from doc_processing.selection.source_hashes import AlignmentSourceSnapshot
from doc_processing.retrieval.contracts import (
    RAGChunkingConfig,
    RagChunkerSnapshot,
    RagStatementSpanMatchCounts,
    RagStatementSpanValidationSnapshot,
)
from doc_processing.retrieval.rag_chunking import RAGChunkBuildResult
from tests.app.document_pipeline.document_seed_helpers import seed_ocr_ready_document
from tests.app.factories import default_ocr_source_pdf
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

    monkeypatch.setattr(
        "app.rag.indexing.embed_texts",
        lambda texts, *, model_name: [[0.1] * 1024 for _ in texts],
    )

    service = RAGIndexingService(session_factory)
    config = RAGChunkingConfig(max_chars=120, min_chunk_chars=20)
    result = await service.run_rag_chunking(
        document_id=document_id,
        config=config,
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
            "chunker_version": "2",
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
            "source_hashes": {
                "ocr_markdown_sha256": artifact.ocr_markdown_sha256,
                "ocr_blocks_sha256": artifact.ocr_blocks_sha256,
                "source_pdf_sha256": artifact.source_pdf_sha256,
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
                ObservabilityEvent.document_id == document_id,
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
    monkeypatch.setattr(
        "app.rag.indexing.embed_texts",
        lambda texts, *, model_name: [[0.1] * 1024 for _ in texts],
    )

    service = RAGIndexingService(session_factory)
    result = await service.run_rag_chunking(
        document_id=document_id,
        config=RAGChunkingConfig(max_chars=120),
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

    def fake_embed_texts(texts, *, model_name):
        observed_active_counts.append(tracked_session_factory.active_count)
        assert texts == ["Persisted chunk text."]
        return [[0.2] * 1024]

    monkeypatch.setattr("app.rag.indexing.run_rag_chunking", fake_run_rag_chunking)
    monkeypatch.setattr("app.rag.indexing.embed_texts", fake_embed_texts)

    service = RAGIndexingService(tracked_session_factory)
    result = await service.run_rag_chunking(
        document_id=document_id,
        config=RAGChunkingConfig(max_chars=120),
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
                        {"page_index": 1, "block_index": 2, "line_index": 3}
                    ],
                    proof_markdown_start_offset=35,
                    proof_markdown_end_offset=40,
                    proof_markdown_start_line=3,
                    proof_markdown_end_line=3,
                    proof_page_start_index=9,
                    proof_page_end_index=9,
                    proof_page_indices_json=[9],
                    proof_pdf_regions_json=[{"page_index": 1, "bbox_2d": [5, 6, 7, 8]}],
                    proof_line_regions_json=[
                        {"page_index": 1, "block_index": 2, "line_index": 4}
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
                    markdown_start_offset=0,
                    markdown_end_offset=14,
                    markdown_start_line=1,
                    markdown_end_line=1,
                    pdf_regions_json=[],
                    proof_pdf_regions_json=[],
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

    assert [record.statement_index for record in records] == [1, 0]
    assert records[1].proof_markdown_start_offset == 35
    assert records[1].proof_pdf_regions[0].bbox_2d == (5.0, 6.0, 7.0, 8.0)
    assert len(statements) == 1
    selected_sql = statements[0]
    assert "document_statement_labels" not in selected_sql
    for unused_column in (
        "proof_text",
        "markdown_start_line",
        "page_indices_json",
        "line_regions_json",
        "proof_page_indices_json",
        "proof_line_regions_json",
        "equations",
        "references",
        "used_by",
    ):
        assert unused_column not in selected_sql


async def test_source_replacement_serializes_with_rag_write_and_rejects_stale_result(
    session_factory,
) -> None:
    document_id = uuid4()
    old_source = RagSourceSnapshot(
        ocr_markdown_sha256=None,
        ocr_blocks_sha256=None,
        source_pdf_sha256=None,
    )
    await seed_ocr_ready_document(
        session_factory,
        document_id=document_id,
        markdown="Old OCR source.",
        blocks=canonical_ocr_payload("Old OCR source."),
        source_pdf=default_ocr_source_pdf(),
    )
    async with session_factory() as session:
        document = await session.get(Document, document_id)
        assert document is not None
        document.status = DocumentStatus.indexing_pending
        await session.commit()

    result = RagIndexingResult(
        document_id=document_id,
        source=old_source,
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
    replacement_source = AlignmentSourceSnapshot(
        content=CanonicalOcrContent.from_admitted(
            markdown="New OCR source.",
            blocks=canonical_ocr_payload("New OCR source."),
        ),
        source_pdf=default_ocr_source_pdf(),
    )
    service = RAGIndexingService(session_factory)

    async with session_factory() as replacement_session:
        await DocumentPipelineStateService(replacement_session).store_ocr_success(
            document_id=document_id,
            source=replacement_source,
            pdf_line_index=build_pdf_line_index(replacement_source.source_pdf),
        )

        stale_persistence = asyncio.create_task(
            service._persist_chunks_mark_indexed_and_commit(
                result=stale_result,
            )
        )
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(asyncio.shield(stale_persistence), timeout=0.1)

        await replacement_session.commit()

    with pytest.raises(RAGIndexingSourceStaleError, match="current OCR source hashes"):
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
    assert artifact.ocr_markdown_sha256 == (
        replacement_source.source_hashes.ocr_markdown_sha256
    )
    assert chunks == []
