from __future__ import annotations

from uuid import UUID, uuid4

import pytest
from sqlalchemy import event, select

from app.core.config import get_settings
from app.document_pipeline.state import DocumentPipelineDocumentMissing
from app.documents.enums import DocumentStatus
from app.documents.models import Document, DocumentArtifact
from app.rag.drafts import (
    RagChunkDraft,
    RagEmbeddedIndexingResult,
    RagIndexingResult,
    RagSourceSnapshot,
)
from app.rag.models import DocumentChunk
from app.rag.repository import RAGIndexingSourceStaleError, RAGRepository
from app.rag.retrieval_results import retrieval_result_from_persisted_chunk
from doc_processing.retrieval.contracts import (
    RAGChunkingConfig,
    RagChunkerSnapshot,
    RagStatementSpanMatchCounts,
    RagStatementSpanValidationSnapshot,
)


_EMBEDDING_DIMENSIONS = get_settings().pgvector_dimensions
_NULL_SOURCE = RagSourceSnapshot(
    ocr_markdown_sha256=None,
    ocr_blocks_sha256=None,
    source_pdf_sha256=None,
)
_CHUNKER = RagChunkerSnapshot(
    version="test",
    config=RAGChunkingConfig(max_chars=120, min_chunk_chars=0),
)
_STATEMENT_SPAN_VALIDATION = RagStatementSpanValidationSnapshot(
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


def _document(
    document_id: UUID,
    *,
    status: DocumentStatus = DocumentStatus.indexed,
) -> Document:
    return Document(
        id=document_id,
        title="Doc",
        original_filename="doc.pdf",
        file_size=10,
        checksum_sha256="d" * 64,
        status=status,
    )


def _ocr_artifact(
    document_id: UUID,
    *,
    source: RagSourceSnapshot = _NULL_SOURCE,
    **overrides,
) -> DocumentArtifact:
    payload = {
        "document_id": document_id,
        "source_pdf": b"%PDF-1.4 source",
        "ocr_markdown": "OCR markdown",
        "ocr_blocks_json": [],
        "ocr_markdown_sha256": source.ocr_markdown_sha256,
        "ocr_blocks_sha256": source.ocr_blocks_sha256,
        "source_pdf_sha256": source.source_pdf_sha256,
        **overrides,
    }
    return DocumentArtifact(**payload)


def _chunk(
    chunk_id: str = "chunk_001",
    **overrides,
) -> RagChunkDraft:
    payload = {
        "chunk_id": chunk_id,
        "text": f"Text for {chunk_id}.",
        "search_text": f"search text for {chunk_id}",
        "pdf_regions": [],
        "line_regions": [],
        **overrides,
    }
    return RagChunkDraft(**payload)


def _indexing_result(
    document_id: UUID,
    *,
    chunks: list[RagChunkDraft] | None = None,
    source: RagSourceSnapshot = _NULL_SOURCE,
) -> RagEmbeddedIndexingResult:
    resolved_chunks = [_chunk()] if chunks is None else chunks
    result = RagIndexingResult(
        document_id=document_id,
        source=source,
        chunker=_CHUNKER,
        statement_span_validation=_STATEMENT_SPAN_VALIDATION,
        chunks=resolved_chunks,
    )
    return result.with_embeddings(
        [[0.1] * _EMBEDDING_DIMENSIONS for _ in resolved_chunks],
        expected_dimensions=_EMBEDDING_DIMENSIONS,
    )


async def test_store_rag_result_does_not_update_document_lifecycle_status(
    session_factory,
) -> None:
    document_id = uuid4()

    async with session_factory() as session:
        session.add(_document(document_id, status=DocumentStatus.indexing_pending))
        session.add(_ocr_artifact(document_id))
        await RAGRepository(session).store_rag_result(
            result=_indexing_result(document_id),
        )
        await session.commit()

    async with session_factory() as session:
        document = await session.get(Document, document_id)

    assert document is not None
    assert document.status == DocumentStatus.indexing_pending


async def test_store_rag_result_updates_manifest_without_artifact_reload(
    session_factory,
) -> None:
    document_id = uuid4()
    statements: list[str] = []

    def capture_statement(
        connection, cursor, statement, parameters, context, executemany
    ) -> None:
        del connection, cursor, parameters, context, executemany
        statements.append(statement)

    async with session_factory() as session:
        session.add(_document(document_id))
        session.add(_ocr_artifact(document_id))
        await session.commit()

        assert session.bind is not None
        event.listen(
            session.bind.sync_engine, "before_cursor_execute", capture_statement
        )
        try:
            stored = await RAGRepository(session).store_rag_result(
                result=_indexing_result(document_id),
            )
        finally:
            event.remove(
                session.bind.sync_engine,
                "before_cursor_execute",
                capture_statement,
            )

    normalized = [statement.lower() for statement in statements]
    artifact_updates = [
        statement
        for statement in normalized
        if statement.startswith("update document_artifacts")
    ]
    assert stored is None
    assert len(artifact_updates) == 1
    assert "rag_manifest_json" in artifact_updates[0]
    assert not any(
        statement.startswith("select") and "document_artifacts" in statement
        for statement in normalized
    )


async def test_typed_result_round_trips_exact_persisted_and_retrieval_fields(
    session_factory,
) -> None:
    document_id = uuid4()
    source = RagSourceSnapshot(
        ocr_markdown_sha256="a" * 64,
        ocr_blocks_sha256="b" * 64,
        source_pdf_sha256="c" * 64,
    )
    chunk = _chunk(
        text="The rendered inequality α ≤ beta appears here.",
        search_text="chunker\x00 supplied retrieval text",
        source_offsets={"start": 10, "end": 40},
        markdown_start_offset=10,
        markdown_end_offset=40,
        markdown_start_line=3,
        markdown_end_line=5,
        page_start_index=1,
        page_end_index=2,
        page_indices=[2, 1, 2],
        pdf_regions=[
            {"page_index": 2, "bbox_2d": [5, 6, 7, 8]},
            {"page_index": 2, "bbox_2d": [5, 6, 7, 8]},
        ],
        line_regions=[
            {"page_index": 2, "bbox_2d": [1, 2, 3, 4]},
            {"page_index": 2, "block_index": 4, "line_index": 5},
        ],
        statement_indices=[7, 3, 7],
        math_spans=["inline_math", "inline_math"],
        oversized=True,
    )
    result = _indexing_result(
        document_id,
        chunks=[chunk],
        source=source,
    )
    assert result.chunks[0].search_text == "chunker supplied retrieval text"

    async with session_factory() as session:
        session.add(_document(document_id))
        session.add(_ocr_artifact(document_id, source=source))
        await RAGRepository(session).store_rag_result(
            result=result,
        )
        await session.commit()

    async with session_factory() as session:
        artifact = await session.get(DocumentArtifact, document_id)
        persisted = await session.scalar(
            select(DocumentChunk).where(DocumentChunk.document_id == document_id)
        )

    assert artifact is not None
    assert persisted is not None
    assert artifact.rag_manifest_json == result.to_manifest_metadata()
    assert persisted.search_text == result.chunks[0].search_text
    assert persisted.source_offsets == {"start": 10, "end": 40}
    assert (
        persisted.markdown_start_offset,
        persisted.markdown_end_offset,
        persisted.markdown_start_line,
        persisted.markdown_end_line,
        persisted.page_start_index,
        persisted.page_end_index,
    ) == (10, 40, 3, 5, 1, 2)
    assert persisted.page_indices_json == [2, 1, 2]
    assert persisted.statement_indices_json == [7, 3, 7]
    assert persisted.math_spans_json == ["inline_math", "inline_math"]
    assert persisted.pdf_regions_json == [
        {"page_index": 2, "bbox_2d": [5.0, 6.0, 7.0, 8.0]},
        {"page_index": 2, "bbox_2d": [5.0, 6.0, 7.0, 8.0]},
    ]
    assert persisted.line_regions_json == [
        {"page_index": 2, "bbox_2d": [1.0, 2.0, 3.0, 4.0]},
        {"page_index": 2, "bbox_2d": None, "block_index": 4, "line_index": 5},
    ]
    assert list(persisted.embedding) == [0.1] * _EMBEDDING_DIMENSIONS

    hydrated = retrieval_result_from_persisted_chunk(persisted, score=0.25)
    assert hydrated.page_indices == [2, 1, 2]
    assert hydrated.statement_indices == [7, 3, 7]
    assert hydrated.math_spans == ["inline_math", "inline_math"]
    assert [region.to_payload() for region in hydrated.pdf_regions] == [
        {"page_index": 2, "bbox_2d": [5.0, 6.0, 7.0, 8.0]},
        {"page_index": 2, "bbox_2d": [5.0, 6.0, 7.0, 8.0]},
    ]
    assert [region.to_payload() for region in hydrated.line_regions] == [
        {"page_index": 2, "bbox_2d": [1.0, 2.0, 3.0, 4.0]},
        {"page_index": 2, "bbox_2d": None, "block_index": 4, "line_index": 5},
    ]


async def test_store_rag_result_requires_document_before_writes(
    session_factory,
) -> None:
    document_id = uuid4()
    async with session_factory() as session:
        with pytest.raises(DocumentPipelineDocumentMissing, match="was not found"):
            await RAGRepository(session).store_rag_result(
                result=_indexing_result(document_id),
            )


@pytest.mark.parametrize(
    "artifact_overrides",
    [
        None,
        {"ocr_markdown": ""},
        {"ocr_blocks_json": None},
        {"source_pdf": None},
    ],
)
async def test_store_rag_result_requires_complete_ocr_artifact_before_writes(
    session_factory,
    artifact_overrides: dict[str, object] | None,
) -> None:
    document_id = uuid4()

    async with session_factory() as session:
        session.add(_document(document_id))
        if artifact_overrides is not None:
            session.add(_ocr_artifact(document_id, **artifact_overrides))
        await session.flush()

        with pytest.raises(ValueError):
            await RAGRepository(session).store_rag_result(
                result=_indexing_result(document_id),
            )

        chunks = (
            await session.scalars(
                select(DocumentChunk).where(DocumentChunk.document_id == document_id)
            )
        ).all()

    assert chunks == []


async def test_empty_current_result_updates_manifest_and_removes_old_chunks(
    session_factory,
) -> None:
    document_id = uuid4()

    async with session_factory() as session:
        session.add(_document(document_id))
        session.add(
            _ocr_artifact(
                document_id,
                rag_manifest_json={"chunk_count": 99},
            )
        )
        session.add(
            DocumentChunk(
                document_id=document_id,
                chunk_id="old",
                text="Old.",
                search_text="old",
            )
        )
        await RAGRepository(session).store_rag_result(
            result=_indexing_result(document_id, chunks=[]),
        )
        await session.commit()

    async with session_factory() as session:
        artifact = await session.get(DocumentArtifact, document_id)
        chunks = (
            await session.scalars(
                select(DocumentChunk).where(DocumentChunk.document_id == document_id)
            )
        ).all()

    assert artifact is not None
    assert (
        artifact.rag_manifest_json
        == _indexing_result(document_id, chunks=[]).to_manifest_metadata()
    )
    assert chunks == []


@pytest.mark.parametrize(
    "field_name",
    ["ocr_markdown_sha256", "ocr_blocks_sha256", "source_pdf_sha256"],
)
@pytest.mark.parametrize(
    ("expected_value", "current_value"),
    [
        (None, "a" * 64),
        ("a" * 64, None),
        ("a" * 64, "b" * 64),
    ],
)
async def test_empty_stale_result_preserves_old_manifest_and_chunks(
    session_factory,
    field_name: str,
    expected_value: str | None,
    current_value: str | None,
) -> None:
    document_id = uuid4()
    expected_payload = {
        "ocr_markdown_sha256": None,
        "ocr_blocks_sha256": None,
        "source_pdf_sha256": None,
    }
    current_payload = dict(expected_payload)
    expected_payload[field_name] = expected_value
    current_payload[field_name] = current_value
    expected = RagSourceSnapshot(**expected_payload)
    current = RagSourceSnapshot(**current_payload)

    async with session_factory() as session:
        session.add(_document(document_id))
        session.add(
            _ocr_artifact(
                document_id,
                source=current,
                rag_manifest_json={"chunk_count": 99},
            )
        )
        session.add(
            DocumentChunk(
                document_id=document_id,
                chunk_id="old",
                text="Old.",
                search_text="old",
            )
        )
        await session.flush()

        with pytest.raises(RAGIndexingSourceStaleError):
            await RAGRepository(session).store_rag_result(
                result=_indexing_result(document_id, chunks=[], source=expected),
            )

        artifact = await session.get(DocumentArtifact, document_id)
        chunks = (
            await session.scalars(
                select(DocumentChunk).where(DocumentChunk.document_id == document_id)
            )
        ).all()

    assert artifact is not None
    assert artifact.rag_manifest_json == {"chunk_count": 99}
    assert [chunk.chunk_id for chunk in chunks] == ["old"]


async def test_nonempty_stale_result_preserves_old_manifest_and_chunks(
    session_factory,
) -> None:
    document_id = uuid4()
    expected = RagSourceSnapshot(
        ocr_markdown_sha256="a" * 64,
        ocr_blocks_sha256=None,
        source_pdf_sha256=None,
    )

    async with session_factory() as session:
        session.add(_document(document_id))
        session.add(
            _ocr_artifact(
                document_id,
                rag_manifest_json={"chunk_count": 99},
            )
        )
        session.add(
            DocumentChunk(
                document_id=document_id,
                chunk_id="old",
                text="Old.",
                search_text="old",
            )
        )
        await session.flush()

        with pytest.raises(RAGIndexingSourceStaleError):
            await RAGRepository(session).store_rag_result(
                result=_indexing_result(document_id, source=expected),
            )

        artifact = await session.get(DocumentArtifact, document_id)
        chunks = (
            await session.scalars(
                select(DocumentChunk).where(DocumentChunk.document_id == document_id)
            )
        ).all()

    assert artifact is not None
    assert artifact.rag_manifest_json == {"chunk_count": 99}
    assert [chunk.chunk_id for chunk in chunks] == ["old"]
