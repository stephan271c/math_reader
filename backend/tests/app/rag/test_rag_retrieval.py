from __future__ import annotations

from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest
from sqlalchemy.dialects import postgresql

from app.documents.enums import DocumentStatus
from app.documents.models import Document
from app.projects.models import Project, ProjectDocument
from app.rag.models import DocumentChunk
from app.rag.retrieval import (
    RAGChunkContractError,
    RetrievalService,
    _normalize_hnsw_iterative_scan,
)
from app.region_geometry import AppLineRegion, AppPdfRegion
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


async def test_retrieval_fallback_matches_normalized_latex_and_unicode(
    session_factory,
    monkeypatch,
) -> None:
    project_id = uuid4()
    semantic_document_id = uuid4()
    keyword_document_id = uuid4()
    monkeypatch.setattr("app.rag.retrieval.embed_query", lambda query: [1.0, 0.0])

    async with session_factory() as session:
        session.add(Project(id=project_id, name="Math Retrieval Project"))
        session.add_all(
            [
                _document(semantic_document_id, checksum_char="n"),
                _document(keyword_document_id, checksum_char="o"),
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
                    text="A semantically close chunk without the math expression.",
                ),
                _chunk(
                    keyword_document_id,
                    "normalized-keyword-match",
                    [0.1, 0.0],
                    text="The rendered inequality α ≤ beta appears here.",
                ),
            ]
        )
        await session.commit()

    async with session_factory() as session:
        results = await RetrievalService(session).retrieve(
            query=r"\alpha \leq beta",
            project_id=project_id,
            limit=2,
        )

    assert [result.chunk_id for result in results] == [
        "normalized-keyword-match",
        "semantic-only",
    ]


@pytest.mark.parametrize(
    ("query", "chunk_text", "chunk_id"),
    [
        ("real numbers", "The set ℝ is complete.", "phrase-to-symbol-match"),
        ("ℝ", "Every real number has an additive inverse.", "symbol-to-phrase-match"),
        ("integers", "The integers form a ring.", "plural-plain-text-match"),
    ],
)
async def test_retrieval_fallback_matches_canonical_set_queries(
    session_factory,
    monkeypatch,
    query: str,
    chunk_text: str,
    chunk_id: str,
) -> None:
    project_id = uuid4()
    semantic_document_id = uuid4()
    keyword_document_id = uuid4()
    monkeypatch.setattr("app.rag.retrieval.embed_query", lambda query: [1.0, 0.0])

    async with session_factory() as session:
        session.add(Project(id=project_id, name="Set Retrieval Project"))
        session.add_all(
            [
                _document(semantic_document_id, checksum_char="p"),
                _document(keyword_document_id, checksum_char="q"),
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
                    text="A semantically close chunk without the requested set.",
                ),
                _chunk(
                    keyword_document_id,
                    chunk_id,
                    [0.1, 0.0],
                    text=chunk_text,
                ),
            ]
        )
        await session.commit()

    async with session_factory() as session:
        results = await RetrievalService(session).retrieve(
            query=query,
            project_id=project_id,
            limit=2,
        )

    assert [result.chunk_id for result in results] == [chunk_id, "semantic-only"]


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
    assert result.pdf_regions == [
        AppPdfRegion(page_index=1, bbox_2d=(1.0, 2.0, 3.0, 4.0))
    ]
    assert result.line_regions == [
        AppLineRegion(page_index=1, bbox_2d=(5.0, 6.0, 7.0, 8.0))
    ]
    assert result.statement_indices == [7]
    assert result.math_spans == ["inline_math"]


async def test_retrieval_raises_for_malformed_statement_indices_json(
    session_factory,
    monkeypatch,
) -> None:
    project_id = uuid4()
    document_id = uuid4()
    chunk_id = "chunk-bad-statement"
    monkeypatch.setattr("app.rag.retrieval.embed_query", lambda query: [1.0, 0.0])
    await _seed_retrievable_chunk(
        session_factory,
        project_id=project_id,
        document_id=document_id,
        checksum_char="r",
        chunk=_chunk(
            document_id,
            chunk_id,
            [1.0, 0.0],
            statement_indices_json=["7"],
        ),
    )

    async with session_factory() as session:
        with pytest.raises(RAGChunkContractError) as exc_info:
            await RetrievalService(session).retrieve(
                query="contract",
                project_id=project_id,
                limit=1,
            )

    message = str(exc_info.value)
    assert "statement_indices_json" in message
    assert chunk_id in message


async def test_retrieval_raises_for_malformed_pdf_regions_json(
    session_factory,
    monkeypatch,
) -> None:
    project_id = uuid4()
    document_id = uuid4()
    chunk_id = "chunk-bad-pdf-regions"
    monkeypatch.setattr("app.rag.retrieval.embed_query", lambda query: [1.0, 0.0])
    await _seed_retrievable_chunk(
        session_factory,
        project_id=project_id,
        document_id=document_id,
        checksum_char="v",
        chunk=_chunk(
            document_id,
            chunk_id,
            [1.0, 0.0],
            pdf_regions_json={"bad": 1},
        ),
    )

    async with session_factory() as session:
        with pytest.raises(RAGChunkContractError) as exc_info:
            await RetrievalService(session).retrieve(
                query="contract",
                project_id=project_id,
                limit=1,
            )

    message = str(exc_info.value)
    assert "pdf_regions_json" in message
    assert chunk_id in message


async def test_retrieval_raises_for_malformed_line_regions_json(
    session_factory,
    monkeypatch,
) -> None:
    project_id = uuid4()
    document_id = uuid4()
    chunk_id = "chunk-bad-line-regions"
    monkeypatch.setattr("app.rag.retrieval.embed_query", lambda query: [1.0, 0.0])
    await _seed_retrievable_chunk(
        session_factory,
        project_id=project_id,
        document_id=document_id,
        checksum_char="w",
        chunk=_chunk(
            document_id,
            chunk_id,
            [1.0, 0.0],
            line_regions_json=[{"page_index": 0, "line_index": 1}],
        ),
    )

    async with session_factory() as session:
        with pytest.raises(RAGChunkContractError) as exc_info:
            await RetrievalService(session).retrieve(
                query="contract",
                project_id=project_id,
                limit=1,
            )

    message = str(exc_info.value)
    assert "line_regions_json" in message
    assert chunk_id in message


async def test_retrieval_raises_for_non_list_page_indices_json(
    session_factory,
    monkeypatch,
) -> None:
    project_id = uuid4()
    document_id = uuid4()
    chunk_id = "chunk-bad-pages"
    monkeypatch.setattr("app.rag.retrieval.embed_query", lambda query: [1.0, 0.0])
    await _seed_retrievable_chunk(
        session_factory,
        project_id=project_id,
        document_id=document_id,
        checksum_char="s",
        chunk=_chunk(
            document_id,
            chunk_id,
            [1.0, 0.0],
            page_indices_json={"bad": 1},
        ),
    )

    async with session_factory() as session:
        with pytest.raises(RAGChunkContractError) as exc_info:
            await RetrievalService(session).retrieve(
                query="contract",
                project_id=project_id,
                limit=1,
            )

    message = str(exc_info.value)
    assert "page_indices_json" in message
    assert chunk_id in message


async def test_retrieval_raises_for_bool_in_page_indices_json(
    session_factory,
    monkeypatch,
) -> None:
    project_id = uuid4()
    document_id = uuid4()
    chunk_id = "chunk-bool-page"
    monkeypatch.setattr("app.rag.retrieval.embed_query", lambda query: [1.0, 0.0])
    await _seed_retrievable_chunk(
        session_factory,
        project_id=project_id,
        document_id=document_id,
        checksum_char="t",
        chunk=_chunk(
            document_id,
            chunk_id,
            [1.0, 0.0],
            page_indices_json=[True],
        ),
    )

    async with session_factory() as session:
        with pytest.raises(RAGChunkContractError) as exc_info:
            await RetrievalService(session).retrieve(
                query="contract",
                project_id=project_id,
                limit=1,
            )

    message = str(exc_info.value)
    assert "page_indices_json" in message
    assert chunk_id in message
    assert "strict integer" in message


async def test_retrieval_raises_for_malformed_math_spans_json(
    session_factory,
    monkeypatch,
) -> None:
    project_id = uuid4()
    document_id = uuid4()
    chunk_id = "chunk-bad-math-spans"
    monkeypatch.setattr("app.rag.retrieval.embed_query", lambda query: [1.0, 0.0])
    await _seed_retrievable_chunk(
        session_factory,
        project_id=project_id,
        document_id=document_id,
        checksum_char="u",
        chunk=_chunk(
            document_id,
            chunk_id,
            [1.0, 0.0],
            math_spans_json=["ok", 123],
        ),
    )

    async with session_factory() as session:
        with pytest.raises(RAGChunkContractError) as exc_info:
            await RetrievalService(session).retrieve(
                query="contract",
                project_id=project_id,
                limit=1,
            )

    message = str(exc_info.value)
    assert "math_spans_json" in message
    assert chunk_id in message


async def test_retrieval_fallback_raises_for_empty_persisted_search_text(
    session_factory,
    monkeypatch,
) -> None:
    project_id = uuid4()
    document_id = uuid4()
    chunk_id = "chunk-empty-search-text"
    monkeypatch.setattr("app.rag.retrieval.embed_query", lambda query: [1.0, 0.0])
    await _seed_retrievable_chunk(
        session_factory,
        project_id=project_id,
        document_id=document_id,
        checksum_char="v",
        chunk=_chunk(
            document_id,
            chunk_id,
            [1.0, 0.0],
            text="Fallback retrieval must not rebuild this rescue token.",
            search_text="",
        ),
    )

    async with session_factory() as session:
        with pytest.raises(RAGChunkContractError) as exc_info:
            await RetrievalService(session).retrieve(
                query="rescue",
                project_id=project_id,
                limit=1,
            )

    message = str(exc_info.value)
    assert "search_text" in message
    assert chunk_id in message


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


async def _seed_retrievable_chunk(
    session_factory,
    *,
    project_id: UUID,
    document_id: UUID,
    checksum_char: str,
    chunk: DocumentChunk,
) -> None:
    async with session_factory() as session:
        session.add(Project(id=project_id, name=f"Retrieval Project {checksum_char}"))
        session.add(_document(document_id, checksum_char=checksum_char))
        session.add(ProjectDocument(project_id=project_id, document_id=document_id))
        session.add(chunk)
        await session.commit()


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
