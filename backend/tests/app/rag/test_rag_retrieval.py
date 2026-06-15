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
    _required_search_text,
    _retrieval_result_from_chunk,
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

    async with session_factory() as session:
        results = await RetrievalService(session).retrieve(
            query="ranking query",
            project_id=project_id,
            document_id=lower_document_id,
            limit=3,
        )

    assert [result.chunk_id for result in results] == ["chunk-lower"]
    assert [result.score for result in results] == [pytest.approx(1.0 / 61.0)]


def test_retrieval_result_from_chunk_returns_explicit_citation_fields() -> None:
    document_id = uuid4()
    chunk = _chunk(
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

    result = _retrieval_result_from_chunk(chunk, score=1.0)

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


@pytest.mark.parametrize(
    ("field_name", "value", "message_fragment"),
    (
        ("statement_indices_json", ["7"], "strict integer"),
        ("pdf_regions_json", {"bad": 1}, "region geometry contract"),
        (
            "line_regions_json",
            [{"page_index": 0, "line_index": 1}],
            "region geometry contract",
        ),
        ("page_indices_json", {"bad": 1}, "list or None"),
        ("page_indices_json", [True], "strict integer"),
        ("math_spans_json", ["ok", 123], "must be a string"),
    ),
)
def test_retrieval_result_from_chunk_raises_for_malformed_persisted_payloads(
    field_name: str,
    value: object,
    message_fragment: str,
) -> None:
    document_id = uuid4()
    chunk_id = f"chunk-bad-{field_name}"
    chunk = _chunk(
        document_id,
        chunk_id,
        [1.0, 0.0],
        **{field_name: value},
    )

    with pytest.raises(RAGChunkContractError) as exc_info:
        _retrieval_result_from_chunk(chunk, score=1.0)

    message = str(exc_info.value)
    assert field_name in message
    assert chunk_id in message
    assert message_fragment in message


def test_required_search_text_rejects_empty_persisted_search_text() -> None:
    chunk_id = "chunk-empty-search-text"
    chunk = _chunk(
        uuid4(),
        chunk_id,
        [1.0, 0.0],
        text="Fallback retrieval must not rebuild this rescue token.",
        search_text="",
    )

    with pytest.raises(RAGChunkContractError) as exc_info:
        _required_search_text(chunk)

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
