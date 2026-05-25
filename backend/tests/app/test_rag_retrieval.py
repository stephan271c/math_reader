from __future__ import annotations

from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest
from sqlalchemy.dialects import postgresql

from app.documents.enums import DocumentStatus
from app.documents.models import Document
from app.projects.models import Project, ProjectDocument
from app.rag.models import DocumentChunk
from app.rag.retrieval import RetrievalService, _normalize_hnsw_iterative_scan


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


async def test_retrieval_fallback_rrf_promotes_keyword_matches(
    session_factory,
    monkeypatch,
) -> None:
    project_id = uuid4()
    semantic_document_id = uuid4()
    keyword_document_id = uuid4()
    unlinked_document_id = uuid4()
    monkeypatch.setattr("app.rag.retrieval.embed_query", lambda query: [1.0, 0.0])

    async with session_factory() as session:
        session.add(Project(id=project_id, name="Hybrid Retrieval Project"))
        session.add_all(
            [
                _document(semantic_document_id, checksum_char="j"),
                _document(keyword_document_id, checksum_char="k"),
                _document(unlinked_document_id, checksum_char="l"),
                ProjectDocument(
                    project_id=project_id,
                    document_id=semantic_document_id,
                ),
                ProjectDocument(
                    project_id=project_id,
                    document_id=keyword_document_id,
                ),
            ]
        )
        session.add_all(
            [
                _chunk(
                    semantic_document_id,
                    "semantic-only",
                    [10.0, 0.0],
                    text="A semantically close chunk without the requested term.",
                ),
                _chunk(
                    keyword_document_id,
                    "keyword-match",
                    [0.1, 0.0],
                    text="The exact needle term appears here.",
                ),
                _chunk(
                    unlinked_document_id,
                    "unlinked-keyword-match",
                    [100.0, 0.0],
                    text="The exact needle term appears in an unlinked document.",
                ),
            ]
        )
        await session.commit()

    async with session_factory() as session:
        results = await RetrievalService(session).retrieve(
            query="needle",
            project_id=project_id,
            limit=2,
        )

    assert [result.chunk_id for result in results] == [
        "keyword-match",
        "semantic-only",
    ]


async def test_retrieval_fallback_can_restrict_to_one_project_document(
    session_factory,
    monkeypatch,
) -> None:
    project_id = uuid4()
    selected_document_id = uuid4()
    other_document_id = uuid4()
    monkeypatch.setattr("app.rag.retrieval.embed_query", lambda query: [1.0, 0.0])

    async with session_factory() as session:
        session.add(Project(id=project_id, name="Single PDF Retrieval"))
        session.add_all(
            [
                _document(selected_document_id, checksum_char="d"),
                _document(other_document_id, checksum_char="e"),
                ProjectDocument(
                    project_id=project_id,
                    document_id=selected_document_id,
                ),
                ProjectDocument(
                    project_id=project_id,
                    document_id=other_document_id,
                ),
            ]
        )
        session.add_all(
            [
                _chunk(selected_document_id, "chunk-selected", [0.5, 0.0]),
                _chunk(other_document_id, "chunk-other", [2.0, 0.0]),
            ]
        )
        await session.commit()

    async with session_factory() as session:
        results = await RetrievalService(session).retrieve(
            query="ranking query",
            project_id=project_id,
            document_id=selected_document_id,
            limit=3,
        )

    assert [result.chunk_id for result in results] == ["chunk-selected"]
    assert [result.score for result in results] == [pytest.approx(1.0 / 61.0)]


async def test_retrieval_fallback_returns_explicit_citation_fields(
    session_factory,
    monkeypatch,
) -> None:
    project_id = uuid4()
    document_id = uuid4()
    monkeypatch.setattr("app.rag.retrieval.embed_query", lambda query: [1.0, 0.0])

    async with session_factory() as session:
        session.add(Project(id=project_id, name="Citation Retrieval Project"))
        session.add(_document(document_id, checksum_char="m"))
        session.add(ProjectDocument(project_id=project_id, document_id=document_id))
        session.add(
            _chunk(
                document_id,
                "chunk-cited",
                [1.0, 0.0],
                markdown_start_offset=10,
                markdown_end_offset=40,
                markdown_start_line=3,
                markdown_end_line=5,
                page_indices_json=[1],
                pdf_regions_json=[
                    {
                        "page_index": 1,
                        "page_number": 2,
                        "bbox_2d": [1, 2, 3, 4],
                        "x0": 1,
                        "y0": 2,
                        "x1": 3,
                        "y1": 4,
                        "source": "ocr_block",
                    }
                ],
                line_regions_json=[
                    {
                        "page_index": 1,
                        "page_number": 2,
                        "bbox_2d": [5, 6, 7, 8],
                        "x0": 5,
                        "y0": 6,
                        "x1": 7,
                        "y1": 8,
                        "source": "alignment",
                    }
                ],
                statement_indices_json=[7],
                math_spans_json=["inline_math"],
            )
        )
        await session.commit()

    async with session_factory() as session:
        results = await RetrievalService(session).retrieve(
            query="citation",
            project_id=project_id,
            limit=1,
        )

    assert len(results) == 1
    result = results[0]
    assert result.markdown_start_offset == 10
    assert result.markdown_end_offset == 40
    assert result.markdown_start_line == 3
    assert result.markdown_end_line == 5
    assert result.page_indices == [1]
    assert result.pdf_regions == [{"page_index": 1, "bbox_2d": [1.0, 2.0, 3.0, 4.0]}]
    assert result.line_regions == [{"page_index": 1, "bbox_2d": [5.0, 6.0, 7.0, 8.0]}]
    assert result.statement_indices == [7]
    assert result.math_spans == ["inline_math"]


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
        query="operator query",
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
    assert "<#>" in compiled
    assert "<=>" not in compiled
    assert "websearch_to_tsquery" in compiled
    assert "ts_rank_cd" in compiled
    assert "FULL OUTER JOIN" in compiled
    assert "project_documents" in compiled
    assert "project_documents.project_id" in compiled
    assert "document_chunks.document_id" in compiled


def test_hnsw_iterative_scan_setting_is_whitelisted() -> None:
    assert _normalize_hnsw_iterative_scan("strict_order") == "strict_order"
    assert _normalize_hnsw_iterative_scan("relaxed_order") == "relaxed_order"
    assert _normalize_hnsw_iterative_scan("disabled") is None
    assert _normalize_hnsw_iterative_scan(None) is None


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
    return DocumentChunk(
        document_id=document_id,
        chunk_id=chunk_id,
        text=text or f"Text for {chunk_id}.",
        embedding=embedding,
        **kwargs,
    )
