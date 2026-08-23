from __future__ import annotations

from uuid import UUID, uuid4

import pytest
from sqlalchemy import event, select

from app.core.config import get_settings
from app.documents.enums import DocumentStatus, RAGIndexingState
from app.documents.alignment.reader import AlignmentInvariantError
from app.documents.models import Document, DocumentAlignmentPage, DocumentArtifact
from doc_processing.layout.artifacts.pdf_line_index import PDF_LINE_INDEX_VERSION
from app.rag.drafts import (
    RagChunkDraft,
    RagEmbeddedIndexingResult,
    RagIndexingResult,
)
from app.rag.models import DocumentChunk
from app.rag.ownership import RAGCheckpointFence
from app.rag.repository import (
    RAGIndexingCheckpointMismatchError,
    RAGIndexingSourceStaleError,
    RAGRepository,
    _document_chunk_from_draft,
)
from app.rag.retrieval_results import retrieval_result_from_persisted_chunk
from app.rag.chunking.contracts import (
    RAGChunkingConfig,
    RagChunkerSnapshot,
    RagStatementSpanMatchCounts,
    RagStatementSpanValidationSnapshot,
)


_EMBEDDING_DIMENSIONS = get_settings().pgvector_dimensions
_GENERATION_ID = UUID("00000000-0000-4000-8000-000000000001")
_RUN_TOKEN = UUID("00000000-0000-4000-8000-000000000002")
_PLAN_KEY = "a" * 64
_OCR_MARKDOWN = "OCR markdown" + (" extended" * 20)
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
        status=status,
        pipeline_generation_id=_GENERATION_ID,
        rag_indexing_state=RAGIndexingState.active,
        rag_indexing_run_token=_RUN_TOKEN,
        rag_embedding_plan_key=_PLAN_KEY,
    )


def _ocr_artifact(
    document_id: UUID,
    **overrides,
) -> DocumentArtifact:
    payload = {
        "document_id": document_id,
        "source_pdf": b"%PDF-1.4 source",
        "ocr_markdown": _OCR_MARKDOWN,
        "ocr_blocks_json": [],
        "pdf_line_index_json": {
            "pages": [{"page_index": 0, "width": 100.0, "height": 100.0}],
            "lines": [
                {
                    "page_index": 0,
                    "block_index": 0,
                    "line_index": 0,
                    "global_line_index": 0,
                    "bbox_2d": [1.0, 2.0, 90.0, 20.0],
                    "text": _OCR_MARKDOWN,
                    "norm": "ocr markdown extended",
                }
            ],
        },
        "pdf_line_index_version": PDF_LINE_INDEX_VERSION,
        "ocr_revision": 1,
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
        "markdown_start_offset": 0,
        "markdown_end_offset": 12,
        **overrides,
    }
    return RagChunkDraft(**payload)


def _indexing_result(
    document_id: UUID,
    *,
    chunks: list[RagChunkDraft] | None = None,
    ocr_revision: int = 1,
    embeddings: list[list[float]] | None = None,
) -> RagEmbeddedIndexingResult:
    resolved_chunks = [_chunk()] if chunks is None else chunks
    result = RagIndexingResult(
        document_id=document_id,
        ocr_revision=ocr_revision,
        chunker=_CHUNKER,
        statement_span_validation=_STATEMENT_SPAN_VALIDATION,
        chunks=resolved_chunks,
    )
    return result.with_embeddings(
        embeddings or [[0.1] * _EMBEDDING_DIMENSIONS for _ in resolved_chunks],
        expected_dimensions=_EMBEDDING_DIMENSIONS,
    )


def _fence(document_id: UUID) -> RAGCheckpointFence:
    return RAGCheckpointFence(
        document_id=document_id,
        pipeline_generation_id=_GENERATION_ID,
        run_token=_RUN_TOKEN,
        embedding_plan_key=_PLAN_KEY,
    )


def _seed_completed_checkpoints(session, result: RagEmbeddedIndexingResult) -> None:
    max_end = max(chunk.markdown_end_offset for chunk in result.chunks)
    session.add(
        DocumentAlignmentPage(
            document_id=result.document_id,
            page_index=0,
            alignment_version=10,
            pipeline_generation_id=_GENERATION_ID,
            ocr_revision=result.ocr_revision,
            alignment_build_id=uuid4(),
            alignment_json={
                "version": 6,
                "mappings": [
                    {
                        "markdown_start": 0,
                        "markdown_end": max_end,
                        "global_pdf_line_index": 0,
                    }
                ],
            },
        )
    )
    for chunk in result.chunks:
        session.add(
            _document_chunk_from_draft(
                document_id=result.document_id,
                chunk=chunk,
                embedding=list(chunk.embedding),
                fence=_fence(result.document_id),
            )
        )


async def test_store_rag_result_does_not_update_document_lifecycle_status(
    session_factory,
) -> None:
    document_id = uuid4()

    async with session_factory() as session:
        session.add(_document(document_id, status=DocumentStatus.indexing_pending))
        session.add(_ocr_artifact(document_id))
        result = _indexing_result(document_id)
        _seed_completed_checkpoints(session, result)
        await RAGRepository(session).store_rag_result(
            result=result,
            fence=_fence(document_id),
        )
        await session.commit()

    async with session_factory() as session:
        document = await session.get(Document, document_id)

    assert document is not None
    assert document.status == DocumentStatus.indexing_pending


async def test_store_rag_result_rejects_chunk_without_drawable_current_geometry(
    session_factory,
) -> None:
    document_id = uuid4()
    result = _indexing_result(
        document_id,
        chunks=[
            _chunk("chunk_001", markdown_start_offset=0, markdown_end_offset=10),
            _chunk("chunk_002", markdown_start_offset=10, markdown_end_offset=20),
        ],
    )
    async with session_factory() as session:
        session.add(_document(document_id, status=DocumentStatus.indexing_pending))
        session.add(_ocr_artifact(document_id))
        _seed_completed_checkpoints(session, result)
        await session.flush()
        page = await session.get(
            DocumentAlignmentPage,
            {"document_id": document_id, "page_index": 0},
        )
        assert page is not None
        page.alignment_json = {
            "version": 6,
            "mappings": [
                {
                    "markdown_start": 0,
                    "markdown_end": 10,
                    "global_pdf_line_index": 0,
                }
            ],
        }

        with pytest.raises(AlignmentInvariantError, match="drawable geometry"):
            await RAGRepository(session).store_rag_result(
                result=result,
                fence=_fence(document_id),
            )

        document = await session.get(Document, document_id)
        chunks = list(
            await session.scalars(
                select(DocumentChunk)
                .where(DocumentChunk.document_id == document_id)
                .order_by(DocumentChunk.chunk_id)
            )
        )

    assert document is not None
    assert document.status == DocumentStatus.indexing_pending
    assert [chunk.chunk_id for chunk in chunks] == ["chunk_001", "chunk_002"]


async def test_store_rag_result_locks_narrow_source_projection_without_manifest_write(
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
        result = _indexing_result(document_id)
        _seed_completed_checkpoints(session, result)
        await session.commit()

        assert session.bind is not None
        event.listen(
            session.bind.sync_engine, "before_cursor_execute", capture_statement
        )
        try:
            stored = await RAGRepository(session).store_rag_result(
                result=result,
                fence=_fence(document_id),
            )
        finally:
            event.remove(
                session.bind.sync_engine,
                "before_cursor_execute",
                capture_statement,
            )

    normalized = [statement.lower() for statement in statements]
    assert stored is None
    assert not any(
        statement.startswith("update document_artifacts") for statement in normalized
    )
    source_validation_selects = [
        statement
        for statement in normalized
        if statement.startswith("select")
        and "document_artifacts" in statement
        and "length(document_artifacts.source_pdf)" in statement
    ]
    assert len(source_validation_selects) == 1
    assert "document_artifacts.source_pdf," not in source_validation_selects[0]
    assert "ocr_markdown as ocr_markdown" not in source_validation_selects[0]


async def test_typed_result_round_trips_exact_persisted_and_retrieval_fields(
    session_factory,
) -> None:
    document_id = uuid4()
    chunk = _chunk(
        text="The rendered inequality α ≤ beta appears here.",
        search_text="chunker\x00 supplied retrieval text",
        markdown_start_offset=10,
        markdown_end_offset=40,
        statement_part_memberships=[
            {"statement_index": 3, "parts": ["proof"]},
            {"statement_index": 7, "parts": ["statement", "proof"]},
        ],
    )
    result = _indexing_result(
        document_id,
        chunks=[chunk],
    )
    assert result.chunks[0].search_text == "chunker supplied retrieval text"

    async with session_factory() as session:
        session.add(_document(document_id))
        session.add(_ocr_artifact(document_id))
        _seed_completed_checkpoints(session, result)
        await RAGRepository(session).store_rag_result(
            result=result,
            fence=_fence(document_id),
        )
        await session.commit()

    async with session_factory() as session:
        persisted = await session.scalar(
            select(DocumentChunk).where(DocumentChunk.document_id == document_id)
        )

    assert persisted is not None
    assert persisted.search_text == result.chunks[0].search_text
    assert (persisted.markdown_start_offset, persisted.markdown_end_offset) == (10, 40)
    assert persisted.statement_part_memberships_json == [
        {"statement_index": 3, "parts": ["proof"]},
        {"statement_index": 7, "parts": ["statement", "proof"]},
    ]
    assert list(persisted.embedding) == [0.1] * _EMBEDDING_DIMENSIONS

    hydrated = retrieval_result_from_persisted_chunk(persisted, score=0.25)
    assert hydrated.page_indices == []
    assert hydrated.statement_indices == [3, 7]
    assert [
        membership.model_dump(mode="json") for membership in hydrated.statement_parts
    ] == [
        {"statement_index": 3, "parts": ["proof"]},
        {"statement_index": 7, "parts": ["statement", "proof"]},
    ]
    assert hydrated.math_spans == []
    assert hydrated.pdf_regions == []
    assert hydrated.line_regions == []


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
        result = _indexing_result(document_id)
        _seed_completed_checkpoints(session, result)
        await session.flush()

        with pytest.raises(ValueError):
            await RAGRepository(session).store_rag_result(
                result=result,
                fence=_fence(document_id),
            )

        chunks = (
            await session.scalars(
                select(DocumentChunk).where(DocumentChunk.document_id == document_id)
            )
        ).all()

    assert [chunk.chunk_id for chunk in chunks] == ["chunk_001"]


async def test_store_rag_result_rejects_checkpoint_plan_mismatch(
    session_factory,
) -> None:
    document_id = uuid4()

    async with session_factory() as session:
        session.add(_document(document_id))
        session.add(_ocr_artifact(document_id))
        session.add(
            DocumentChunk(
                document_id=document_id,
                chunk_id="old",
                text="Old.",
                search_text="old",
                markdown_start_offset=0,
                markdown_end_offset=4,
                statement_part_memberships_json=[],
            )
        )
        await session.flush()
        with pytest.raises(RAGIndexingCheckpointMismatchError):
            await RAGRepository(session).store_rag_result(
                result=_indexing_result(document_id, chunks=[]),
                fence=_fence(document_id),
            )
        chunks = (
            await session.scalars(
                select(DocumentChunk).where(DocumentChunk.document_id == document_id)
            )
        ).all()

    assert [chunk.chunk_id for chunk in chunks] == ["old"]


@pytest.mark.parametrize("mismatch", ["text", "search_text", "membership", "embedding"])
async def test_store_rag_result_rejects_same_id_stale_checkpoint_content(
    session_factory,
    mismatch: str,
) -> None:
    document_id = uuid4()
    checkpoint_overrides: dict[str, object] = {}
    final_overrides: dict[str, object] = {}
    if mismatch == "text":
        checkpoint_overrides["text"] = "Checkpoint text."
        final_overrides["text"] = "Different final text."
    elif mismatch == "search_text":
        checkpoint_overrides["search_text"] = "checkpoint search"
        final_overrides["search_text"] = "different final search"
    elif mismatch == "membership":
        checkpoint_overrides["statement_part_memberships"] = [
            {"statement_index": 1, "parts": ["statement"]}
        ]
        final_overrides["statement_part_memberships"] = [
            {"statement_index": 1, "parts": ["proof"]}
        ]

    checkpoint_result = _indexing_result(
        document_id,
        chunks=[_chunk(**checkpoint_overrides)],
    )
    final_result = _indexing_result(
        document_id,
        chunks=[_chunk(**final_overrides)],
        embeddings=(
            [[0.9] * _EMBEDDING_DIMENSIONS] if mismatch == "embedding" else None
        ),
    )

    async with session_factory() as session:
        session.add(_document(document_id))
        session.add(_ocr_artifact(document_id))
        _seed_completed_checkpoints(session, checkpoint_result)
        await session.flush()

        with pytest.raises(RAGIndexingCheckpointMismatchError):
            await RAGRepository(session).store_rag_result(
                result=final_result,
                fence=_fence(document_id),
            )

        checkpoint = await session.scalar(
            select(DocumentChunk).where(DocumentChunk.document_id == document_id)
        )

    assert checkpoint is not None
    assert checkpoint.text == checkpoint_result.chunks[0].text


@pytest.mark.parametrize(
    ("expected_revision", "current_revision"),
    [
        (1, 2),
        (2, 1),
    ],
)
async def test_empty_stale_result_preserves_existing_chunks(
    session_factory,
    expected_revision: int,
    current_revision: int,
) -> None:
    document_id = uuid4()

    async with session_factory() as session:
        session.add(_document(document_id))
        session.add(
            _ocr_artifact(
                document_id,
                ocr_revision=current_revision,
            )
        )
        await session.flush()

        with pytest.raises(RAGIndexingSourceStaleError):
            await RAGRepository(session).store_rag_result(
                result=_indexing_result(
                    document_id,
                    chunks=[],
                    ocr_revision=expected_revision,
                ),
                fence=_fence(document_id),
            )

        chunks = (
            await session.scalars(
                select(DocumentChunk).where(DocumentChunk.document_id == document_id)
            )
        ).all()

    assert chunks == []


async def test_nonempty_stale_result_preserves_checkpoint_chunks(
    session_factory,
) -> None:
    document_id = uuid4()
    async with session_factory() as session:
        session.add(_document(document_id))
        session.add(_ocr_artifact(document_id))
        result = _indexing_result(document_id, ocr_revision=2)
        _seed_completed_checkpoints(session, result)
        await session.flush()

        with pytest.raises(RAGIndexingSourceStaleError):
            await RAGRepository(session).store_rag_result(
                result=result,
                fence=_fence(document_id),
            )

        chunks = (
            await session.scalars(
                select(DocumentChunk).where(DocumentChunk.document_id == document_id)
            )
        ).all()

    assert [chunk.chunk_id for chunk in chunks] == ["chunk_001"]
