from __future__ import annotations

from uuid import uuid4

import pytest
from sqlalchemy import create_engine
from sqlalchemy.dialects import postgresql
from sqlalchemy.engine import Engine
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.schema import CreateIndex

from app.core.config import Settings
from app.rag import repository as rag_repository
from app.rag import retrieval_results as retrieval_results_module
from app.rag.retrieval import (
    MAX_RETRIEVAL_LIMIT,
    RetrievalDatabaseBoundaryError,
    RetrievalService,
    _rrf_candidate_limit,
)
from app.rag.models import (
    DOCUMENT_CHUNK_SEARCH_TEXT_BM25_INDEX_NAME,
    DocumentChunk,
)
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


async def test_retrieval_pg_query_uses_project_join_inner_product_and_hnsw_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = _CapturedPostgresSession()

    await _retrieval_service(session).retrieve(
        query=r'"\alpha \leq beta" OR \mathbb{R} -\gamma',
        project_id=uuid4(),
        document_id=uuid4(),
        limit=3,
    )

    rendered_statements = [str(statement) for statement in session.statements]
    assert rendered_statements[:2] == [
        "SET LOCAL hnsw.ef_search = 200",
        "SET LOCAL hnsw.iterative_scan = strict_order",
    ]

    compiled_query = session.statements[-1].compile(dialect=postgresql.dialect())
    compiled = str(compiled_query)
    string_params = {
        value for value in compiled_query.params.values() if isinstance(value, str)
    }
    assert "<#>" in compiled
    assert "<=>" not in compiled
    assert "<@>" in compiled
    assert (
        "to_bm25query(%(normalized_query)s, "
        f"'{DOCUMENT_CHUNK_SEARCH_TEXT_BM25_INDEX_NAME}')"
    ) in compiled
    assert DOCUMENT_CHUNK_SEARCH_TEXT_BM25_INDEX_NAME not in string_params
    assert "MATERIALIZED" in compiled
    assert "keyword_candidates.score < 0.0" in compiled
    assert "document_chunks.document_id = ANY (array((SELECT" in compiled
    keyword_candidate_sql = compiled.split(
        "keyword_candidates AS MATERIALIZED", maxsplit=1
    )[1].split("keyword_search AS", maxsplit=1)[0]
    assert "document_chunks.id ASC" in keyword_candidate_sql
    assert "JOIN project_documents" not in keyword_candidate_sql
    assert (
        "ORDER BY keyword_candidates.score ASC, keyword_candidates.chunk_pk ASC"
    ) in compiled
    assert "websearch_to_tsquery" not in compiled
    assert "to_tsvector" not in compiled
    assert "ts_rank_cd" not in compiled
    assert "@@" not in compiled
    assert "alpha le beta set_real gamma" in string_params
    assert "real numbers" not in string_params
    assert "r real set_real" not in string_params
    assert "document_chunks.search_text" in compiled
    assert "document_chunks.search_text IS NOT NULL" not in compiled
    assert "coalesce(document_chunks.search_text, document_chunks.text)" not in compiled
    assert "FULL OUTER JOIN" in compiled
    assert "project_documents" in compiled
    assert compiled.count("project_documents.project_id =") == 2
    assert compiled.count("documents.status =") == 2
    # The semantic scope predicate, BM25 authorization-array predicate, and
    # exact BM25 document scope are all present independently.
    assert compiled.count("document_chunks.document_id =") == 3
    assert "document_artifacts" not in compiled
    assert "IS NOT DISTINCT FROM" not in compiled


async def test_retrieval_pg_empty_normalized_keyword_query_uses_typed_null_rank(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    session = _CapturedPostgresSession()

    await _retrieval_service(session).retrieve(
        query="!!!",
        project_id=uuid4(),
        limit=3,
    )

    compiled = str(session.statements[-1].compile(dialect=postgresql.dialect()))
    assert "to_bm25query" not in compiled
    assert "<@>" not in compiled
    assert "FULL OUTER JOIN" in compiled
    assert "CAST(NULL AS INTEGER)" in compiled


async def test_retrieval_pg_hydrates_selected_canonical_row(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document_id = uuid4()
    chunk = persisted_chunk(
        document_id,
        "chunk-canonical-pg",
        [0.1, 0.2],
        page_indices_json=[2, 1, 2],
    )
    session = _CapturedPostgresSession(rows=[(chunk, 0.25)])

    results = await _retrieval_service(session).retrieve(
        query="semantic query",
        project_id=uuid4(),
        limit=3,
    )

    assert [result.chunk_id for result in results] == ["chunk-canonical-pg"]
    assert results[0].page_indices == [2, 1, 2]


def test_duplicate_persistence_and_retrieval_validators_are_removed() -> None:
    assert not hasattr(rag_repository, "_validate_persistable_chunks")
    assert not hasattr(
        retrieval_results_module,
        "validate_persisted_chunk_contract",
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
