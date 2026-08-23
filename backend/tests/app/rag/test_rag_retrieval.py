from __future__ import annotations

from uuid import uuid4

import pytest
from sqlalchemy import create_engine
from sqlalchemy.dialects import postgresql
from sqlalchemy.engine import Engine
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.schema import CreateIndex

from app.core.config import Settings
from app.documents.enums import DocumentStatus
from app.documents.models import Document, DocumentAlignmentPage, DocumentArtifact
from app.rag.retrieval import (
    MAX_RETRIEVAL_LIMIT,
    RetrievalDatabaseBoundaryError,
    RetrievalService,
    _rrf_candidate_limit,
    resolve_current_retrieval_geometry,
)
from app.rag.models import (
    DOCUMENT_CHUNK_SEARCH_TEXT_BM25_INDEX_NAME,
    DocumentChunk,
)
from app.rag.retrieval_results import retrieval_result_from_persisted_chunk
from doc_processing.layout.artifacts.pdf_line_index import (
    PDF_LINE_INDEX_VERSION,
    build_pdf_line_index,
)
from tests.alignment_fixtures import alignment_source_fixture
from tests.app.rag.chunk_helpers import persisted_chunk
from tests.app.rag.embedding_runtime import StubEmbeddingRuntime


def _retrieval_service(session, *, embed_query=None) -> RetrievalService:
    return RetrievalService(
        session,
        settings=Settings(_env_file=None),
        embedding_runtime=StubEmbeddingRuntime(embed_query=embed_query),
    )


async def test_retrieval_returns_no_results_for_blank_query(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    embed_calls = 0

    def track_embed(query: str) -> list[float]:
        nonlocal embed_calls
        embed_calls += 1
        return [1.0, 0.0]

    session = _CapturedPostgresSession()

    results = await _retrieval_service(session, embed_query=track_embed).retrieve(
        query="   ",
        project_id=uuid4(),
        limit=3,
    )

    assert results == []
    assert embed_calls == 0
    assert session.statements == []


@pytest.mark.parametrize("limit", [0, -1, True, 1.5, "2", 21])
async def test_retrieval_rejects_invalid_limit_before_embedding_or_sql(
    monkeypatch: pytest.MonkeyPatch,
    limit: object,
) -> None:
    embed_calls = 0

    def track_embed(query: str) -> list[float]:
        nonlocal embed_calls
        embed_calls += 1
        return [1.0, 0.0]

    session = _CapturedPostgresSession()

    with pytest.raises(ValueError, match="integer from 1 to 20"):
        await _retrieval_service(session, embed_query=track_embed).retrieve(
            query="query",
            project_id=uuid4(),
            limit=limit,  # type: ignore[arg-type]
        )

    assert embed_calls == 0
    assert session.statements == []


def test_max_retrieval_limit_bounds_each_rrf_candidate_channel() -> None:
    assert _rrf_candidate_limit(MAX_RETRIEVAL_LIMIT) == 250


async def test_retrieval_rejects_non_postgres_before_blank_query_or_embedding(
    session_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    embed_calls = 0

    def embed_query_forbidden(query: str) -> list[float]:
        nonlocal embed_calls
        embed_calls += 1
        raise AssertionError(f"embed_query should not be called for {query!r}")

    async with session_factory() as session:
        with pytest.raises(
            RetrievalDatabaseBoundaryError,
            match="requires PostgreSQL/pgvector",
        ):
            await _retrieval_service(
                session,
                embed_query=embed_query_forbidden,
            ).retrieve(
                query="   ",
                project_id=uuid4(),
                limit=3,
            )

    assert embed_calls == 0


def test_retrieval_service_rejects_non_async_session() -> None:
    with pytest.raises(TypeError, match="AsyncSession"):
        _retrieval_service(object())  # type: ignore[arg-type]


def test_retrieval_service_rejects_unbound_async_session() -> None:
    with pytest.raises(RetrievalDatabaseBoundaryError, match="bound Engine"):
        _retrieval_service(AsyncSession())


def test_retrieval_service_rejects_unsupported_bind_shape() -> None:
    class _UnsupportedBindSession(AsyncSession):
        def get_bind(self, *args, **kwargs):
            del args, kwargs
            return object()

    with pytest.raises(RetrievalDatabaseBoundaryError, match="Engine or Connection"):
        _retrieval_service(_UnsupportedBindSession())


def test_document_chunk_declares_production_bm25_index() -> None:
    index = next(
        index
        for index in DocumentChunk.__table__.indexes
        if index.name == DOCUMENT_CHUNK_SEARCH_TEXT_BM25_INDEX_NAME
    )

    ddl = str(CreateIndex(index).compile(dialect=postgresql.dialect()))

    assert ddl == (
        "CREATE INDEX ix_document_chunks_search_text_english_bm25 "
        "ON document_chunks USING bm25 (search_text) "
        "WITH (text_config = 'english')"
    )


async def test_retrieval_sets_transaction_local_hnsw_settings() -> None:
    session = _CapturedPostgresSession()

    await _retrieval_service(session).retrieve(
        query="semantic query",
        project_id=uuid4(),
        document_id=uuid4(),
        limit=3,
    )

    rendered_statements = [str(statement) for statement in session.statements]
    assert rendered_statements[:2] == [
        "SET LOCAL hnsw.ef_search = 200",
        "SET LOCAL hnsw.iterative_scan = strict_order",
    ]
    assert len(session.statements) == 3


async def test_retrieval_pg_hydrates_selected_canonical_row(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document_id = uuid4()
    chunk = persisted_chunk(
        document_id,
        "chunk-canonical-pg",
        [0.1, 0.2],
    )
    session = _CapturedPostgresSession(rows=[(chunk, 0.25)])

    async def leave_geometry_unresolved(results, *, session) -> None:
        del results, session

    monkeypatch.setattr(
        "app.rag.retrieval.resolve_current_retrieval_geometry",
        leave_geometry_unresolved,
    )

    results = await _retrieval_service(session).retrieve(
        query="semantic query",
        project_id=uuid4(),
        limit=3,
    )

    assert [result.chunk_id for result in results] == ["chunk-canonical-pg"]
    assert results[0].page_indices == []


async def test_retrieval_geometry_tracks_current_alignment_without_chunk_rewrite(
    session_factory,
) -> None:
    fixture = alignment_source_fixture("First mapped.\nSecond mapped.")
    line_index = build_pdf_line_index(fixture.source_pdf)
    assert len(line_index.lines) >= 2
    generation = uuid4()
    build_id = uuid4()
    async with session_factory() as session:
        document = Document(
            pipeline_generation_id=generation,
            title="Current RAG geometry",
            original_filename="current-rag-geometry.pdf",
            file_size=len(fixture.source_pdf),
            checksum_sha256="a" * 64,
            status=DocumentStatus.indexed,
        )
        session.add(document)
        await session.flush()
        session.add(
            DocumentArtifact(
                document_id=document.id,
                source_pdf=fixture.source_pdf,
                ocr_markdown=fixture.markdown_text,
                ocr_blocks_json=fixture.ocr_blocks,
                pdf_line_index_json=line_index.to_payload(),
                pdf_line_index_version=PDF_LINE_INDEX_VERSION,
                ocr_revision=1,
            )
        )
        session.add(
            DocumentAlignmentPage(
                document_id=document.id,
                page_index=0,
                alignment_version=10,
                pipeline_generation_id=generation,
                ocr_revision=1,
                alignment_build_id=build_id,
                alignment_json={
                    "version": 6,
                    "mappings": [
                        {
                            "markdown_start": 0,
                            "markdown_end": len(fixture.markdown_text),
                            "global_pdf_line_index": line_index.lines[
                                0
                            ].global_line_index,
                        }
                    ],
                },
            )
        )
        chunk = persisted_chunk(
            document.id,
            "chunk-current-geometry",
            [0.1, 0.2],
            text=fixture.markdown_text,
        )
        session.add(chunk)
        await session.commit()
        document_id = document.id
        chunk_id = chunk.id

    async with session_factory() as session:
        chunk = await session.get(DocumentChunk, chunk_id)
        assert chunk is not None
        first = retrieval_result_from_persisted_chunk(chunk, score=1.0)
        await resolve_current_retrieval_geometry([first], session=session)
        first_bbox = first.line_regions[0].bbox_2d
        assert first.markdown_start_line == 1
        assert first.markdown_end_line == 2

    async with session_factory() as session:
        alignment = await session.get(
            DocumentAlignmentPage,
            {"document_id": document_id, "page_index": 0},
        )
        assert alignment is not None
        alignment.alignment_build_id = uuid4()
        alignment.alignment_json = {
            "version": 6,
            "mappings": [
                {
                    "markdown_start": 0,
                    "markdown_end": len(fixture.markdown_text),
                    "global_pdf_line_index": line_index.lines[1].global_line_index,
                }
            ],
        }
        await session.commit()

    async with session_factory() as session:
        chunk = await session.get(DocumentChunk, chunk_id)
        assert chunk is not None
        assert not hasattr(chunk, "line_regions_json")
        second = retrieval_result_from_persisted_chunk(chunk, score=1.0)
        await resolve_current_retrieval_geometry([second], session=session)

    assert first_bbox != second.line_regions[0].bbox_2d
    assert second.markdown_start_line == 1
    assert second.markdown_end_line == 2
    assert (
        second.line_regions[0].global_line_index
        == line_index.lines[1].global_line_index
    )


class _Rows:
    def __init__(self, rows=None) -> None:
        self._rows = rows or []

    def all(self):
        return self._rows


class _CapturedPostgresSession(AsyncSession):
    def __init__(self, rows=None) -> None:
        super().__init__()
        self.statements: list[object] = []
        self._bind = create_engine("postgresql+psycopg://example/test")
        self._rows = rows or []

    def get_bind(self, *args, **kwargs) -> Engine:
        del args, kwargs
        return self._bind

    async def execute(self, stmt, *args, **kwargs):
        del args, kwargs
        self.statements.append(stmt)
        if "SELECT" in str(stmt):
            return _Rows(self._rows)
        return None
