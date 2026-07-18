from __future__ import annotations

from dataclasses import asdict
from uuid import UUID, uuid4

import pytest
from sqlalchemy import create_engine
from sqlalchemy.dialects import postgresql
from sqlalchemy.engine import Engine
from sqlalchemy.ext.asyncio import AsyncSession

from app.documents.enums import DocumentStatus
from app.documents.models import Document, DocumentArtifact
from app.projects.models import Project, ProjectDocument
from app.rag import repository as rag_repository
from app.rag import retrieval_results as retrieval_results_module
from app.rag.retrieval import RetrievalDatabaseBoundaryError, RetrievalService
from tests.app.rag.chunk_helpers import persisted_chunk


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
                _artifact(lower_document_id),
                _artifact(higher_document_id),
                _artifact(unlinked_document_id),
            ]
        )
        session.add_all(
            [
                persisted_chunk(lower_document_id, "chunk-lower", [0.5, 0.0]),
                persisted_chunk(higher_document_id, "chunk-higher", [2.0, 0.0]),
                persisted_chunk(unlinked_document_id, "chunk-unlinked", [10.0, 0.0]),
            ]
        )
        await session.commit()

    async with session_factory() as session:
        results = await RetrievalService(
            session,
            allow_non_postgres_fallback=True,
        ).retrieve(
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
        results = await RetrievalService(
            session,
            allow_non_postgres_fallback=True,
        ).retrieve(
            query="ranking query",
            project_id=project_id,
            document_id=lower_document_id,
            limit=3,
        )

    assert [result.chunk_id for result in results] == ["chunk-lower"]
    assert [result.score for result in results] == [pytest.approx(1.0 / 61.0)]


async def test_retrieval_fallback_limits_equal_similarity_by_document_and_chunk_id(
    session_factory,
    monkeypatch,
) -> None:
    project_id = uuid4()
    lower_document_id = UUID("00000000-0000-0000-0000-000000000001")
    higher_document_id = UUID("00000000-0000-0000-0000-000000000002")
    monkeypatch.setattr("app.rag.retrieval.embed_query", lambda query: [1.0, 0.0])

    async with session_factory() as session:
        session.add(Project(id=project_id, name="Retrieval Project"))
        session.add_all(
            [
                _document(lower_document_id, checksum_char="a"),
                _document(higher_document_id, checksum_char="b"),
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
                persisted_chunk(higher_document_id, "chunk-a", [1.0, 0.0]),
                persisted_chunk(lower_document_id, "chunk-b", [1.0, 0.0]),
                persisted_chunk(lower_document_id, "chunk-a", [1.0, 0.0]),
            ]
        )
        session.add_all([_artifact(lower_document_id), _artifact(higher_document_id)])
        await session.commit()

    async with session_factory() as session:
        results = await RetrievalService(
            session,
            allow_non_postgres_fallback=True,
        ).retrieve(
            query="unmatchedterm",
            project_id=project_id,
            limit=2,
        )

    assert [(result.document_id, result.chunk_id) for result in results] == [
        (lower_document_id, "chunk-a"),
        (lower_document_id, "chunk-b"),
    ]
    assert [result.score for result in results] == [
        pytest.approx(1.0 / 61.0),
        pytest.approx(1.0 / 62.0),
    ]


async def test_retrieval_returns_no_results_for_blank_query(
    session_factory,
    monkeypatch,
) -> None:
    embed_calls = 0

    def track_embed(query: str) -> list[float]:
        nonlocal embed_calls
        embed_calls += 1
        return [1.0, 0.0]

    async def execute_forbidden(*args, **kwargs):
        raise AssertionError("blank retrieval must not execute SQL")

    monkeypatch.setattr("app.rag.retrieval.embed_query", track_embed)
    async with session_factory() as session:
        monkeypatch.setattr(session, "execute", execute_forbidden)
        results = await RetrievalService(
            session,
            allow_non_postgres_fallback=True,
        ).retrieve(
            query="   ",
            project_id=uuid4(),
            limit=3,
        )

    assert results == []
    assert embed_calls == 0


async def test_retrieval_fallback_excludes_chunks_from_a_stale_source(
    session_factory,
    monkeypatch,
) -> None:
    project_id = uuid4()
    document_id = uuid4()
    monkeypatch.setattr("app.rag.retrieval.embed_query", lambda query: [1.0, 0.0])

    async with session_factory() as session:
        session.add(Project(id=project_id, name="Retrieval Project"))
        session.add(_document(document_id, checksum_char="a"))
        session.add(_artifact(document_id))
        session.add(ProjectDocument(project_id=project_id, document_id=document_id))
        session.add(
            persisted_chunk(
                document_id,
                "chunk-stale-source",
                [1.0, 0.0],
                source_ocr_markdown_sha256="a" * 64,
            )
        )
        session.add(
            persisted_chunk(
                document_id,
                "chunk-current-without-vector",
                None,  # type: ignore[arg-type]
            )
        )
        await session.commit()

    async with session_factory() as session:
        results = await RetrievalService(
            session,
            allow_non_postgres_fallback=True,
        ).retrieve(
            query="ranking query",
            project_id=project_id,
            limit=3,
        )

    assert results == []


@pytest.mark.parametrize("limit", [0, -1, True, 1.5, "2"])
async def test_retrieval_rejects_invalid_limit_before_embedding_or_sql(
    session_factory,
    monkeypatch,
    limit: object,
) -> None:
    embed_calls = 0

    def track_embed(query: str) -> list[float]:
        nonlocal embed_calls
        embed_calls += 1
        return [1.0, 0.0]

    async def execute_forbidden(*args, **kwargs):
        raise AssertionError("invalid retrieval limit must not execute SQL")

    monkeypatch.setattr("app.rag.retrieval.embed_query", track_embed)

    async with session_factory() as session:
        monkeypatch.setattr(session, "execute", execute_forbidden)
        with pytest.raises(ValueError, match="positive integer"):
            await RetrievalService(
                session,
                allow_non_postgres_fallback=True,
            ).retrieve(
                query="query",
                project_id=uuid4(),
                limit=limit,  # type: ignore[arg-type]
            )

    assert embed_calls == 0


async def test_retrieval_rejects_non_postgres_before_blank_query_or_embedding(
    session_factory,
    monkeypatch,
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
    monkeypatch,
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

    compiled = str(session.statements[-1].compile(dialect=postgresql.dialect()))
    params = session.statements[-1].compile(dialect=postgresql.dialect()).params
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
    assert "document_artifacts" in compiled
    assert compiled.count("IS NOT DISTINCT FROM") >= 6


async def test_retrieval_pg_empty_normalized_keyword_query_uses_typed_null_rank(
    monkeypatch,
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
    monkeypatch,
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


async def test_primary_and_fallback_share_exact_canonical_hydration(
    session_factory,
    monkeypatch,
) -> None:
    project_id = uuid4()
    document_id = uuid4()
    chunk_kwargs = {
        "text": "Canonical retrieval text.",
        "search_text": "canonical retrieval text",
        "markdown_start_offset": 10,
        "markdown_end_offset": 40,
        "markdown_start_line": 3,
        "markdown_end_line": 5,
        "page_indices_json": [2, 1, 2],
        "pdf_regions_json": [{"page_index": 2, "bbox_2d": [1.0, 2.0, 3.0, 4.0]}],
        "line_regions_json": [
            {"page_index": 2, "bbox_2d": None, "global_line_index": 7}
        ],
        "statement_indices_json": [7, 3, 7],
        "math_spans_json": ["x", "x"],
    }
    monkeypatch.setattr("app.rag.retrieval.embed_query", lambda query: [1.0, 0.0])

    async with session_factory() as session:
        session.add(Project(id=project_id, name="Retrieval Project"))
        session.add(_document(document_id, checksum_char="a"))
        session.add(_artifact(document_id))
        session.add(ProjectDocument(project_id=project_id, document_id=document_id))
        session.add(
            persisted_chunk(
                document_id,
                "chunk-canonical",
                [1.0, 0.0],
                **chunk_kwargs,
            )
        )
        await session.commit()

    async with session_factory() as session:
        fallback = await RetrievalService(
            session,
            allow_non_postgres_fallback=True,
        ).retrieve(query="canonical", project_id=project_id, limit=1)

    pg_chunk = persisted_chunk(
        document_id,
        "chunk-canonical",
        [1.0, 0.0],
        **chunk_kwargs,
    )
    primary = await RetrievalService(
        _CapturedPostgresSession(rows=[(pg_chunk, 0.25)])
    ).retrieve(query="canonical", project_id=project_id, limit=1)

    fallback_payload = asdict(fallback[0])
    primary_payload = asdict(primary[0])
    fallback_payload.pop("score")
    primary_payload.pop("score")
    assert fallback_payload == primary_payload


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


def _document(document_id: UUID, *, checksum_char: str) -> Document:
    return Document(
        id=document_id,
        title=f"Doc {checksum_char}",
        original_filename=f"{checksum_char}.pdf",
        file_size=10,
        checksum_sha256=checksum_char * 64,
        status=DocumentStatus.indexed,
    )


def _artifact(document_id: UUID) -> DocumentArtifact:
    return DocumentArtifact(
        document_id=document_id,
        source_pdf=b"%PDF-1.4 source",
        ocr_markdown="OCR markdown",
        ocr_blocks_json=[],
    )
