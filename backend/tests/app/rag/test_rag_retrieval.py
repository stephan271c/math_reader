from __future__ import annotations

from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest
from sqlalchemy.dialects import postgresql

from app.documents.enums import DocumentStatus
from app.documents.models import Document
from app.projects.models import Project, ProjectDocument
from app.rag.models import DocumentChunk
from app.rag.retrieval import RetrievalService
from doc_processing.retrieval.search_normalization import normalize_search_text


async def test_retrieval_fallback_searches_project_documents_only(
    session_factory,
    monkeypatch,
) -> None:
    project_id = uuid4()
    lower_document_id = uuid4()
    higher_document_id = uuid4()
    unlinked_document_id = uuid4()
    monkeypatch.setattr("app.rag.retrieval.embed_query", lambda query: [1.0, 0.0])

    async with session_factory() as session:
        session.add(Project(id=project_id, name="Retrieval Project"))
        session.add_all(
            [
                _document(lower_document_id, checksum_char="a"),
                _document(higher_document_id, checksum_char="b"),
                _document(unlinked_document_id, checksum_char="c"),
                ProjectDocument(
                    project_id=project_id,
                    document_id=lower_document_id,
                ),
                ProjectDocument(
                    project_id=project_id,
                    document_id=higher_document_id,
                ),
            ]
        )
        session.add_all(
            [
                _chunk(lower_document_id, "chunk-lower", [0.5, 0.0]),
                _chunk(higher_document_id, "chunk-higher", [2.0, 0.0]),
                _chunk(unlinked_document_id, "chunk-unlinked", [10.0, 0.0]),
            ]
        )
        await session.commit()

    async with session_factory() as session:
        results = await RetrievalService(session).retrieve(
            query="ranking query",
            project_id=project_id,
            limit=3,
        )

    assert [result.chunk_id for result in results] == ["chunk-higher", "chunk-lower"]
    assert [result.score for result in results] == [
        pytest.approx(1.0 / 61.0),
        pytest.approx(1.0 / 62.0),
    ]

    async with session_factory() as session:
        results = await RetrievalService(session).retrieve(
            query="ranking query",
            project_id=project_id,
            document_id=lower_document_id,
            limit=3,
        )

    assert [result.chunk_id for result in results] == ["chunk-lower"]
    assert [result.score for result in results] == [pytest.approx(1.0 / 61.0)]


async def test_retrieval_returns_no_results_for_blank_query(
    session_factory,
) -> None:
    async with session_factory() as session:
        results = await RetrievalService(session).retrieve(
            query="   ",
            project_id=uuid4(),
            limit=3,
        )

    assert results == []


async def test_retrieval_pg_query_uses_project_join_inner_product_and_hnsw_settings(
    monkeypatch,
) -> None:
    captured = {"statements": []}
    monkeypatch.setattr("app.rag.retrieval.embed_query", lambda query: [0.1, 0.2])

    class _Rows:
        def all(self):
            return []

    class _FakeSession:
        bind = SimpleNamespace(url="postgresql+asyncpg://example/test")

        async def execute(self, stmt):
            captured["statements"].append(stmt)
            if "SELECT" in str(stmt):
                return _Rows()
            return None

    await RetrievalService(_FakeSession()).retrieve(
        query=r'"\alpha \leq beta" OR \mathbb{R} -\gamma',
        project_id=uuid4(),
        document_id=uuid4(),
        limit=3,
    )

    rendered_statements = [str(statement) for statement in captured["statements"]]
    assert rendered_statements[:2] == [
        "SET LOCAL hnsw.ef_search = 200",
        "SET LOCAL hnsw.iterative_scan = strict_order",
    ]

    compiled = str(captured["statements"][-1].compile(dialect=postgresql.dialect()))
    params = captured["statements"][-1].compile(dialect=postgresql.dialect()).params
    string_params = {value for value in params.values() if isinstance(value, str)}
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


async def test_retrieval_pg_empty_normalized_keyword_query_uses_typed_null_rank(
    monkeypatch,
) -> None:
    captured = {"statements": []}
    monkeypatch.setattr("app.rag.retrieval.embed_query", lambda query: [0.1, 0.2])

    class _Rows:
        def all(self):
            return []

    class _FakeSession:
        bind = SimpleNamespace(url="postgresql+asyncpg://example/test")

        async def execute(self, stmt):
            captured["statements"].append(stmt)
            if "SELECT" in str(stmt):
                return _Rows()
            return None

    await RetrievalService(_FakeSession()).retrieve(
        query="!!!",
        project_id=uuid4(),
        limit=3,
    )

    compiled = str(captured["statements"][-1].compile(dialect=postgresql.dialect()))
    assert "websearch_to_tsquery" not in compiled
    assert "ts_rank_cd" not in compiled
    assert "FULL OUTER JOIN" in compiled
    assert "CAST(NULL AS INTEGER)" in compiled


def _document(document_id: UUID, *, checksum_char: str) -> Document:
    return Document(
        id=document_id,
        title=f"Doc {checksum_char}",
        original_filename=f"{checksum_char}.pdf",
        content_type="application/pdf",
        file_size=10,
        checksum_sha256=checksum_char * 64,
        status=DocumentStatus.indexed,
    )


def _chunk(
    document_id: UUID,
    chunk_id: str,
    embedding: list[float],
    *,
    text: str | None = None,
    **kwargs,
) -> DocumentChunk:
    chunk_text = text or f"Text for {chunk_id}."
    kwargs.setdefault("search_text", normalize_search_text(chunk_text))
    kwargs.setdefault("pdf_regions_json", [])
    kwargs.setdefault("line_regions_json", [])
    return DocumentChunk(
        document_id=document_id,
        chunk_id=chunk_id,
        text=chunk_text,
        embedding=embedding,
        **kwargs,
    )
