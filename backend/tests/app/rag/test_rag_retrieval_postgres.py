from __future__ import annotations

from uuid import UUID

import pytest
from sqlalchemy import select, text
from sqlalchemy.dialects import postgresql

from app.core.config import Settings
from app.documents.enums import DocumentStatus
from app.documents.models import Document
from app.projects.models import Project, ProjectDocument
from app.rag.models import (
    DOCUMENT_CHUNK_SEARCH_TEXT_BM25_INDEX_NAME,
    DocumentChunk,
)
from app.rag.retrieval import (
    RRF_K,
    RetrievalService,
    _build_keyword_search,
)
from doc_processing.retrieval.search_normalization import normalize_search_text
from tests.app.rag.embedding_runtime import StubEmbeddingRuntime


pytestmark = pytest.mark.postgres
_DIMENSIONS = 1024
_PLANNER_CANDIDATE_LIMIT = 60


@pytest.fixture(autouse=True)
def _isolate_postgres_ranking_from_geometry(monkeypatch: pytest.MonkeyPatch) -> None:
    async def leave_geometry_unresolved(results, *, session) -> None:
        del results, session

    monkeypatch.setattr(
        "app.rag.retrieval.resolve_current_retrieval_geometry",
        leave_geometry_unresolved,
    )


def _vector(first: float) -> list[float]:
    return [first, *([0.0] * (_DIMENSIONS - 1))]


def _retrieval_service(session) -> RetrievalService:
    return RetrievalService(
        session,
        settings=Settings(_env_file=None),
        embedding_runtime=StubEmbeddingRuntime(embed_query=lambda _query: _vector(1.0)),
    )


def _document(document_id: UUID, checksum_char: str) -> Document:
    return Document(
        id=document_id,
        title=f"Document {checksum_char}",
        original_filename=f"{checksum_char}.pdf",
        status=DocumentStatus.indexed,
    )


def _chunk(
    chunk_pk: str,
    document_id: UUID,
    chunk_id: str,
    *,
    embedding: float,
    search_text: str,
) -> DocumentChunk:
    return DocumentChunk(
        id=UUID(chunk_pk),
        document_id=document_id,
        chunk_id=chunk_id,
        text=f"Canonical text for {chunk_id}.",
        search_text=search_text,
        embedding=_vector(embedding),
        markdown_start_offset=0,
        markdown_end_offset=1,
        statement_part_memberships_json=[],
    )


async def _retrieve(
    postgres_session_factory,
    *,
    query: str,
    project_id: UUID,
    document_id: UUID | None = None,
    limit: int = 10,
):
    async with postgres_session_factory() as session:
        return await _retrieval_service(session).retrieve(
            query=query,
            project_id=project_id,
            document_id=document_id,
            limit=limit,
        )


async def _explain_keyword_candidates(
    session,
    *,
    project_id: UUID,
    document_id: UUID | None,
) -> str:
    keyword_search = _build_keyword_search(
        normalized_query="indexable",
        project_id=project_id,
        document_id=document_id,
        candidate_limit=_PLANNER_CANDIDATE_LIMIT,
    )
    production_statement = select(
        keyword_search.c.chunk_pk,
        keyword_search.c.rank,
    )
    compiled = production_statement.compile(
        dialect=postgresql.dialect(),
        compile_kwargs={"literal_binds": True},
    )
    rendered = str(compiled)
    bm25_score_sql = (
        "document_chunks.search_text <@> to_bm25query("
        f"'indexable', '{DOCUMENT_CHUNK_SEARCH_TEXT_BM25_INDEX_NAME}')"
    )
    assert "keyword_candidates AS MATERIALIZED" in rendered
    assert "project_documents.project_id =" in rendered
    candidate_order = rendered.split("ORDER BY ", maxsplit=1)[1].split(
        "\n LIMIT ", maxsplit=1
    )[0]
    assert bm25_score_sql in candidate_order
    assert candidate_order.index(bm25_score_sql) < candidate_order.index(
        "document_chunks.id ASC"
    )
    assert "keyword_candidates.score < 0.0" in rendered
    if document_id is not None:
        assert f"document_chunks.document_id = '{document_id}'" in rendered
    rows = (
        (await session.execute(text(f"EXPLAIN (COSTS OFF) {compiled}"))).scalars().all()
    )
    return "\n".join(str(row) for row in rows)


async def test_production_retrieval_query_ranks_and_scopes_real_pgvector_rows(
    postgres_session_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project_id = UUID("10000000-0000-0000-0000-000000000001")
    first_document_id = UUID("20000000-0000-0000-0000-000000000001")
    second_document_id = UUID("20000000-0000-0000-0000-000000000002")
    unlinked_document_id = UUID("20000000-0000-0000-0000-000000000003")
    async with postgres_session_factory() as session:
        session.add(Project(id=project_id, name="Postgres retrieval"))
        session.add_all(
            [
                _document(first_document_id, "a"),
                _document(second_document_id, "b"),
                _document(unlinked_document_id, "c"),
                ProjectDocument(
                    project_id=project_id,
                    original_filename=select(Document.original_filename)
                    .where(Document.id == first_document_id)
                    .scalar_subquery(),
                    document_id=first_document_id,
                ),
                ProjectDocument(
                    project_id=project_id,
                    original_filename=select(Document.original_filename)
                    .where(Document.id == second_document_id)
                    .scalar_subquery(),
                    document_id=second_document_id,
                ),
            ]
        )
        session.add_all(
            [
                _chunk(
                    "30000000-0000-0000-0000-000000000001",
                    first_document_id,
                    "fused",
                    embedding=0.9,
                    search_text="alpha target",
                ),
                _chunk(
                    "30000000-0000-0000-0000-000000000002",
                    first_document_id,
                    "keyword-only",
                    embedding=-1.0,
                    search_text="alpha target",
                ),
                _chunk(
                    "30000000-0000-0000-0000-000000000003",
                    first_document_id,
                    "semantic-only",
                    embedding=1.0,
                    search_text="geometry topology",
                ),
                _chunk(
                    "30000000-0000-0000-0000-000000000004",
                    second_document_id,
                    "tied-a",
                    embedding=0.5,
                    search_text="unrelated",
                ),
                _chunk(
                    "30000000-0000-0000-0000-000000000005",
                    second_document_id,
                    "tied-b",
                    embedding=0.5,
                    search_text="unrelated",
                ),
                _chunk(
                    "30000000-0000-0000-0000-000000000006",
                    unlinked_document_id,
                    "unlinked",
                    embedding=10.0,
                    search_text="alpha target " * 100,
                ),
            ]
        )
        await session.flush()
        await session.execute(
            text(
                """
                INSERT INTO document_chunks (
                    id,
                    document_id,
                    chunk_id,
                    text,
                    search_text,
                    markdown_start_offset,
                    markdown_end_offset,
                    statement_part_memberships_json,
                    embedding
                )
                SELECT
                    (
                        '36000000-0000-0000-' ||
                        lpad(to_hex(series), 4, '0') || '-' ||
                        lpad(to_hex(series), 12, '0')
                    )::uuid,
                    :document_id,
                    'semantic-distractor-' || series,
                    'Canonical semantic distractor ' || series,
                    'geometry topology distractor ' || series,
                    0,
                    1,
                    '[]'::json,
                    array_prepend(
                        0.8::real,
                        array_fill(0.0::real, ARRAY[1023])
                    )::vector
                FROM generate_series(1, 81) AS series
                """
            ),
            {"document_id": first_document_id},
        )
        await session.commit()

    results = await _retrieve(
        postgres_session_factory,
        query="alpha target",
        project_id=project_id,
        limit=3,
    )

    assert [result.chunk_id for result in results] == [
        "fused",
        "semantic-only",
        "keyword-only",
    ]
    assert [result.score for result in results] == pytest.approx(
        [
            1 / (RRF_K + 2) + 1 / (RRF_K + 1),
            1 / (RRF_K + 1),
            1 / (RRF_K + 2),
        ]
    )
    assert all(result.chunk_id != "unlinked" for result in results)

    # The two lexical matches have equal BM25 scores. Their canonical UUIDs
    # determine keyword ranks one and two, including across fresh sessions.
    # Eighty-one stronger semantic distractors keep keyword-only outside the
    # semantic candidate set, so its score is exactly one lexical contribution.
    for _ in range(3):
        repeated = await _retrieve(
            postgres_session_factory,
            query="alpha target",
            project_id=project_id,
            limit=3,
        )
        assert [result.chunk_id for result in repeated] == [
            "fused",
            "semantic-only",
            "keyword-only",
        ]

    scoped = await _retrieve(
        postgres_session_factory,
        query="alpha target",
        project_id=project_id,
        document_id=second_document_id,
        limit=5,
    )

    assert [result.chunk_id for result in scoped] == ["tied-a", "tied-b"]
    # pg_textsearch may surface nonmatches as signed zero after a selective
    # filter. Neither scoped nonmatch is allowed a lexical RRF contribution.
    assert [result.score for result in scoped] == pytest.approx(
        [1 / (RRF_K + 1), 1 / (RRF_K + 2)]
    )


async def test_retrieval_hides_chunks_until_indexed_status_is_published(
    postgres_session_factory,
) -> None:
    project_id = UUID("16000000-0000-0000-0000-000000000001")
    published_document_id = UUID("26000000-0000-0000-0000-000000000001")
    pending_document_id = UUID("26000000-0000-0000-0000-000000000002")
    pending_document = _document(pending_document_id, "l")
    pending_document.status = DocumentStatus.indexing_pending

    async with postgres_session_factory() as session:
        session.add(Project(id=project_id, name="RAG publication visibility"))
        session.add_all(
            [
                _document(published_document_id, "k"),
                pending_document,
                ProjectDocument(
                    project_id=project_id,
                    original_filename=select(Document.original_filename)
                    .where(Document.id == published_document_id)
                    .scalar_subquery(),
                    document_id=published_document_id,
                ),
                ProjectDocument(
                    project_id=project_id,
                    original_filename=select(Document.original_filename)
                    .where(Document.id == pending_document_id)
                    .scalar_subquery(),
                    document_id=pending_document_id,
                ),
                _chunk(
                    "37000000-0000-0000-0000-000000000001",
                    published_document_id,
                    "published",
                    embedding=0.1,
                    search_text="checkpoint visibility",
                ),
                _chunk(
                    "37000000-0000-0000-0000-000000000002",
                    pending_document_id,
                    "pending-checkpoint",
                    embedding=10.0,
                    search_text="checkpoint visibility",
                ),
            ]
        )
        await session.commit()

    results = await _retrieve(
        postgres_session_factory,
        query="checkpoint visibility",
        project_id=project_id,
        limit=10,
    )

    assert [result.chunk_id for result in results] == ["published"]


async def test_equal_bm25_scores_have_deterministic_uuid_membership_at_cutoff(
    postgres_session_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project_id = UUID("15000000-0000-0000-0000-000000000001")
    document_id = UUID("25000000-0000-0000-0000-000000000001")
    async with postgres_session_factory() as session:
        session.add(Project(id=project_id, name="BM25 deterministic cutoff"))
        session.add(_document(document_id, "j"))
        session.add(
            ProjectDocument(
                project_id=project_id,
                original_filename=select(Document.original_filename)
                .where(Document.id == document_id)
                .scalar_subquery(),
                document_id=document_id,
            )
        )
        await session.commit()

        equal_score_chunks = [
            _chunk(
                f"35000000-0000-0000-0000-{ordinal:012d}",
                document_id,
                f"tie-{ordinal:03d}",
                embedding=(1.0 if ordinal == 61 else 0.9 if ordinal == 1 else 0.5),
                search_text="cutoffterm",
            )
            for ordinal in range(1, 62)
        ]
        # Reverse insertion order so physical/index insertion order cannot
        # accidentally satisfy the canonical UUID membership contract.
        session.add_all(reversed(equal_score_chunks))
        await session.commit()

    # limit=1 produces the production candidate limit of 60. UUID 61 has
    # semantic rank one but is the one lexical tie excluded at the cutoff;
    # UUID 1 has semantic rank two and lexical rank one, so fusion must win.
    for _ in range(3):
        results = await _retrieve(
            postgres_session_factory,
            query="cutoffterm",
            project_id=project_id,
            limit=1,
        )
        assert [result.chunk_id for result in results] == ["tie-001"]
        assert results[0].score == pytest.approx(1 / (RRF_K + 2) + 1 / (RRF_K + 1))


async def test_production_bm25_terms_are_optional_for_detailed_queries(
    postgres_session_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project_id = UUID("12000000-0000-0000-0000-000000000001")
    document_id = UUID("22000000-0000-0000-0000-000000000001")
    async with postgres_session_factory() as session:
        session.add(Project(id=project_id, name="Optional BM25 terms"))
        session.add(_document(document_id, "e"))
        session.add(
            ProjectDocument(
                project_id=project_id,
                original_filename=select(Document.original_filename)
                .where(Document.id == document_id)
                .scalar_subquery(),
                document_id=document_id,
            )
        )
        session.add_all(
            [
                _chunk(
                    "32000000-0000-0000-0000-000000000001",
                    document_id,
                    "semantic-distractor",
                    embedding=1.0,
                    search_text="geometry topology",
                ),
                _chunk(
                    "32000000-0000-0000-0000-000000000002",
                    document_id,
                    "answer-bearing",
                    embedding=-1.0,
                    search_text="eigenvalue",
                ),
            ]
        )
        await session.commit()

    results = await _retrieve(
        postgres_session_factory,
        query=(
            "Which nonexistent hypothesis involving manifolds, curvature, and "
            "spectral sequences determines the eigenvalue?"
        ),
        project_id=project_id,
        limit=2,
    )

    assert [result.chunk_id for result in results] == [
        "answer-bearing",
        "semantic-distractor",
    ]
    assert [result.score for result in results] == pytest.approx(
        [1 / (RRF_K + 2) + 1 / (RRF_K + 1), 1 / (RRF_K + 1)]
    )


async def test_production_keyword_search_stems_english_and_matches_math_aliases(
    postgres_session_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project_id = UUID("11000000-0000-0000-0000-000000000001")
    document_id = UUID("21000000-0000-0000-0000-000000000001")
    async with postgres_session_factory() as session:
        session.add(Project(id=project_id, name="English and math retrieval"))
        session.add(_document(document_id, "d"))
        session.add(
            ProjectDocument(
                project_id=project_id,
                original_filename=select(Document.original_filename)
                .where(Document.id == document_id)
                .scalar_subquery(),
                document_id=document_id,
            )
        )
        session.add_all(
            [
                _chunk(
                    "31000000-0000-0000-0000-000000000001",
                    document_id,
                    "semantic-first",
                    embedding=1.0,
                    search_text="unrelated semantic candidate",
                ),
                _chunk(
                    "31000000-0000-0000-0000-000000000002",
                    document_id,
                    "stemmed-keyword",
                    embedding=-1.0,
                    search_text=normalize_search_text("compact groups"),
                ),
                _chunk(
                    "31000000-0000-0000-0000-000000000003",
                    document_id,
                    "math-keyword",
                    embedding=-2.0,
                    search_text=normalize_search_text(
                        r"The map $x \rightarrow y$ is defined over $\mathbb{R}$."
                    ),
                ),
            ]
        )
        await session.commit()

    stemmed = await _retrieve(
        postgres_session_factory,
        query="compact group",
        project_id=project_id,
        limit=3,
    )

    assert stemmed[0].chunk_id == "stemmed-keyword"

    for query in (
        r"x \rightarrow y over \mathbb{R}",
        "x → y over ℝ",
        "x -> y over the real numbers",
    ):
        math = await _retrieve(
            postgres_session_factory,
            query=query,
            project_id=project_id,
            limit=3,
        )
        assert math[0].chunk_id == "math-keyword"


async def test_bm25_index_tracks_insert_update_delete_and_document_cascade(
    postgres_session_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project_id = UUID("13000000-0000-0000-0000-000000000001")
    document_id = UUID("23000000-0000-0000-0000-000000000001")
    cascade_document_id = UUID("23000000-0000-0000-0000-000000000002")
    mutable_chunk_pk = "33000000-0000-0000-0000-000000000002"
    async with postgres_session_factory() as session:
        session.add(Project(id=project_id, name="BM25 mutation visibility"))
        session.add_all(
            [
                _document(document_id, "f"),
                _document(cascade_document_id, "g"),
                ProjectDocument(
                    project_id=project_id,
                    original_filename=select(Document.original_filename)
                    .where(Document.id == document_id)
                    .scalar_subquery(),
                    document_id=document_id,
                ),
                ProjectDocument(
                    project_id=project_id,
                    original_filename=select(Document.original_filename)
                    .where(Document.id == cascade_document_id)
                    .scalar_subquery(),
                    document_id=cascade_document_id,
                ),
                _chunk(
                    "33000000-0000-0000-0000-000000000001",
                    document_id,
                    "resident",
                    embedding=1.0,
                    search_text="stable resident text",
                ),
            ]
        )
        await session.commit()

        session.add(
            _chunk(
                mutable_chunk_pk,
                document_id,
                "mutable",
                embedding=-1.0,
                search_text="zirconium insertion",
            )
        )
        await session.commit()

    inserted = await _retrieve(
        postgres_session_factory,
        query="zirconium insertion",
        project_id=project_id,
        limit=3,
    )
    assert inserted[0].chunk_id == "mutable"
    assert inserted[0].score == pytest.approx(1 / (RRF_K + 2) + 1 / (RRF_K + 1))

    async with postgres_session_factory() as session:
        mutable = await session.get(DocumentChunk, UUID(mutable_chunk_pk))
        assert mutable is not None
        mutable.search_text = "yttrium replacement"
        await session.commit()

    old_term = await _retrieve(
        postgres_session_factory,
        query="zirconium insertion",
        project_id=project_id,
        limit=3,
    )
    assert next(
        result for result in old_term if result.chunk_id == "mutable"
    ).score == (pytest.approx(1 / (RRF_K + 2)))

    updated = await _retrieve(
        postgres_session_factory,
        query="yttrium replacement",
        project_id=project_id,
        limit=3,
    )
    assert updated[0].chunk_id == "mutable"
    assert updated[0].score == pytest.approx(1 / (RRF_K + 2) + 1 / (RRF_K + 1))

    async with postgres_session_factory() as session:
        mutable = await session.get(DocumentChunk, UUID(mutable_chunk_pk))
        assert mutable is not None
        await session.delete(mutable)
        session.add(
            _chunk(
                "33000000-0000-0000-0000-000000000003",
                cascade_document_id,
                "cascade",
                embedding=0.5,
                search_text="cobalt cascade",
            )
        )
        await session.commit()

    after_delete = await _retrieve(
        postgres_session_factory,
        query="yttrium replacement",
        project_id=project_id,
        limit=3,
    )
    assert all(result.chunk_id != "mutable" for result in after_delete)

    before_cascade = await _retrieve(
        postgres_session_factory,
        query="cobalt cascade",
        project_id=project_id,
        limit=3,
    )
    assert before_cascade[0].chunk_id == "cascade"

    async with postgres_session_factory() as session:
        # Exercise the database-owned ON DELETE CASCADE directly; ORM deletion
        # would first try to synchronize the composite-key membership row.
        await session.execute(
            text("DELETE FROM documents WHERE id = :document_id"),
            {"document_id": cascade_document_id},
        )
        await session.commit()

    after_cascade = await _retrieve(
        postgres_session_factory,
        query="cobalt cascade",
        project_id=project_id,
        limit=3,
    )
    assert all(result.chunk_id != "cascade" for result in after_cascade)


async def test_production_shaped_keyword_plans_use_bm25_index_at_both_scopes(
    postgres_session_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project_id = UUID("14000000-0000-0000-0000-000000000001")
    first_document_id = UUID("24000000-0000-0000-0000-000000000001")
    second_document_id = UUID("24000000-0000-0000-0000-000000000002")
    async with postgres_session_factory() as session:
        session.add(Project(id=project_id, name="BM25 explain contract"))
        session.add_all(
            [
                _document(first_document_id, "h"),
                _document(second_document_id, "i"),
                ProjectDocument(
                    project_id=project_id,
                    original_filename=select(Document.original_filename)
                    .where(Document.id == first_document_id)
                    .scalar_subquery(),
                    document_id=first_document_id,
                ),
                ProjectDocument(
                    project_id=project_id,
                    original_filename=select(Document.original_filename)
                    .where(Document.id == second_document_id)
                    .scalar_subquery(),
                    document_id=second_document_id,
                ),
                _chunk(
                    "34000000-0000-0000-0000-000000000001",
                    first_document_id,
                    "indexable-a",
                    embedding=1.0,
                    search_text="indexable alpha",
                ),
                _chunk(
                    "34000000-0000-0000-0000-000000000002",
                    second_document_id,
                    "indexable-b",
                    embedding=0.5,
                    search_text="indexable beta",
                ),
            ]
        )
        await session.commit()

        # A nontrivial controlled corpus prevents PostgreSQL from preferring a
        # tiny-table sequential scan that would say nothing about production
        # top-k behavior. Raw generation keeps this planner contract focused
        # and avoids constructing hundreds of large Python embedding lists.
        await session.execute(
            text(
                """
                INSERT INTO document_chunks (
                    id,
                    document_id,
                    chunk_id,
                    text,
                    search_text,
                    markdown_start_offset,
                    markdown_end_offset,
                    statement_part_memberships_json,
                    embedding
                )
                SELECT
                    (
                        '34000000-0000-0000-' ||
                        lpad(to_hex(series), 4, '0') || '-' ||
                        lpad(to_hex(series), 12, '0')
                    )::uuid,
                    :document_id,
                    'filler-' || series,
                    'Canonical filler ' || series,
                    CASE
                        WHEN series % 10 = 0 THEN 'indexable filler ' || series
                        ELSE 'unrelated filler ' || series
                    END,
                    0,
                    1,
                    '[]'::json,
                    array_fill(0.0::real, ARRAY[1024])::vector
                FROM generate_series(10, 1009) AS series
                """
            ),
            {"document_id": first_document_id},
        )
        await session.commit()
        await session.execute(text("ANALYZE document_chunks"))

        project_plan = await _explain_keyword_candidates(
            session,
            project_id=project_id,
            document_id=None,
        )
        document_plan = await _explain_keyword_candidates(
            session,
            project_id=project_id,
            document_id=first_document_id,
        )

    for plan in (project_plan, document_plan):
        assert (
            "Index Scan using "
            f"{DOCUMENT_CHUNK_SEARCH_TEXT_BM25_INDEX_NAME} on document_chunks"
        ) in plan
        assert "Order By: (search_text <@>" in plan
        assert "Seq Scan on document_chunks" not in plan
