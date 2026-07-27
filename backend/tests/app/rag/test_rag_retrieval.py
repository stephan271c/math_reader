from __future__ import annotations

from uuid import uuid4

import pytest
from sqlalchemy import create_engine
from sqlalchemy.dialects import postgresql
from sqlalchemy.engine import Engine
from sqlalchemy.ext.asyncio import AsyncSession

from app.rag import repository as rag_repository
from app.rag import retrieval_results as retrieval_results_module
from app.rag.retrieval import RetrievalDatabaseBoundaryError, RetrievalService
from tests.app.rag.chunk_helpers import persisted_chunk


async def test_retrieval_returns_no_results_for_blank_query(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    embed_calls = 0

    def track_embed(query: str) -> list[float]:
        nonlocal embed_calls
        embed_calls += 1
        return [1.0, 0.0]

    monkeypatch.setattr("app.rag.retrieval.embed_query", track_embed)
    session = _CapturedPostgresSession()

    results = await RetrievalService(session).retrieve(
        query="   ",
        project_id=uuid4(),
        limit=3,
    )

    assert results == []
    assert embed_calls == 0
    assert session.statements == []


@pytest.mark.parametrize("limit", [0, -1, True, 1.5, "2"])
async def test_retrieval_rejects_invalid_limit_before_embedding_or_sql(
    monkeypatch: pytest.MonkeyPatch,
    limit: object,
) -> None:
    embed_calls = 0

    def track_embed(query: str) -> list[float]:
        nonlocal embed_calls
        embed_calls += 1
        return [1.0, 0.0]

    monkeypatch.setattr("app.rag.retrieval.embed_query", track_embed)
    session = _CapturedPostgresSession()

    with pytest.raises(ValueError, match="positive integer"):
        await RetrievalService(session).retrieve(
            query="query",
            project_id=uuid4(),
            limit=limit,  # type: ignore[arg-type]
        )

    assert embed_calls == 0
    assert session.statements == []


async def test_retrieval_rejects_non_postgres_before_blank_query_or_embedding(
    session_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    embed_calls = 0

    def embed_query_forbidden(query: str) -> list[float]:
        nonlocal embed_calls
        embed_calls += 1
        raise AssertionError(f"embed_query should not be called for {query!r}")

    monkeypatch.setattr("app.rag.retrieval.embed_query", embed_query_forbidden)

    async with session_factory() as session:
        with pytest.raises(
            RetrievalDatabaseBoundaryError,
            match="requires PostgreSQL/pgvector",
        ):
            await RetrievalService(session).retrieve(
                query="   ",
                project_id=uuid4(),
                limit=3,
            )

    assert embed_calls == 0


def test_retrieval_service_rejects_non_async_session() -> None:
    with pytest.raises(TypeError, match="AsyncSession"):
        RetrievalService(object())  # type: ignore[arg-type]


def test_retrieval_service_rejects_unbound_async_session() -> None:
    with pytest.raises(RetrievalDatabaseBoundaryError, match="bound Engine"):
        RetrievalService(AsyncSession())


def test_retrieval_service_rejects_unsupported_bind_shape() -> None:
    class _UnsupportedBindSession(AsyncSession):
        def get_bind(self, *args, **kwargs):
            del args, kwargs
            return object()

    with pytest.raises(RetrievalDatabaseBoundaryError, match="Engine or Connection"):
        RetrievalService(_UnsupportedBindSession())


async def test_retrieval_pg_query_uses_project_join_inner_product_and_hnsw_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("app.rag.retrieval.embed_query", lambda query: [0.1, 0.2])
    session = _CapturedPostgresSession()

    await RetrievalService(session).retrieve(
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
    assert "websearch_to_tsquery" in compiled
    assert '"alpha le beta" OR real -gamma' in string_params
    assert "real numbers" not in string_params
    assert "r real reals real_numbers" not in string_params
    assert "document_chunks.search_text" in compiled
    assert "coalesce(document_chunks.search_text, document_chunks.text)" not in compiled
    assert "ts_rank_cd" in compiled
    assert "FULL OUTER JOIN" in compiled
    assert "project_documents" in compiled
    assert "project_documents.project_id" in compiled
    assert "document_chunks.document_id" in compiled
    assert "document_artifacts" not in compiled
    assert "IS NOT DISTINCT FROM" not in compiled


async def test_retrieval_pg_empty_normalized_keyword_query_uses_typed_null_rank(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("app.rag.retrieval.embed_query", lambda query: [0.1, 0.2])
    session = _CapturedPostgresSession()

    await RetrievalService(session).retrieve(
        query="!!!",
        project_id=uuid4(),
        limit=3,
    )

    compiled = str(session.statements[-1].compile(dialect=postgresql.dialect()))
    assert "websearch_to_tsquery" not in compiled
    assert "ts_rank_cd" not in compiled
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
    monkeypatch.setattr("app.rag.retrieval.embed_query", lambda query: [0.1, 0.2])
    session = _CapturedPostgresSession(rows=[(chunk, 0.25)])

    results = await RetrievalService(session).retrieve(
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
