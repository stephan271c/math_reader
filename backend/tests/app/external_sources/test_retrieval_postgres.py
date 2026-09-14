from __future__ import annotations

import pytest
from sqlalchemy import select, text
from sqlalchemy.dialects import postgresql
from sqlalchemy.ext.asyncio import async_sessionmaker

from app.core.config import Settings
from app.chat.agent.tool.external_sources import (
    external_source_read_impl,
    search_external_sources_impl,
)
from app.external_sources.chunking import build_external_source_chunks
from app.external_sources.models import (
    EXTERNAL_SOURCE_CHUNK_BM25_INDEX_NAME,
    EXTERNAL_SOURCE_CHUNK_HNSW_INDEX_NAME,
    ExternalSource,
)
from app.external_sources.parsing import parse_nlab_document, parse_stacks_document
from app.external_sources.repository import ExternalSourceRepository
from app.external_sources.retrieval import (
    ExternalSourceMatchKind,
    ExternalSourceRetrievalInvariantError,
    ExternalSourceRetrievalService,
    _build_keyword_search,
)
from app.external_sources.wikipedia_sync import wikipedia_article_to_document


pytestmark = pytest.mark.postgres
_PLANNER_CANDIDATE_LIMIT = 60


class _FixedEmbeddingRuntime:
    def __init__(self, vector: list[float]) -> None:
        self.vector = vector

    def embed_query(self, query: str) -> list[float]:
        assert query
        return self.vector

    def embed_texts(self, texts: list[str], **_: object) -> list[list[float]]:
        return [self.vector for _ in texts]


async def test_external_source_hnsw_index_exists(postgres_session_factory) -> None:
    async with postgres_session_factory() as session:
        indexes = set(
            await session.scalars(
                text(
                    "SELECT indexname FROM pg_indexes "
                    "WHERE tablename = 'external_source_search_chunks'"
                )
            )
        )
    assert EXTERNAL_SOURCE_CHUNK_HNSW_INDEX_NAME in indexes


async def test_production_shaped_external_source_plan_uses_bm25_index(
    postgres_session_factory,
) -> None:
    async with postgres_session_factory() as session:
        await session.execute(
            text(
                """
                INSERT INTO external_source_documents (
                    id, source, source_key, title, normalized_title,
                    canonical_url, markdown, content_hash, index_fingerprint
                ) VALUES (
                    '41000000-0000-4000-8000-000000000001', 'nlab',
                    'pages/explain/content.md', 'Explain corpus',
                    'explain corpus', 'https://ncatlab.org/nlab/show/Explain+corpus',
                    'Controlled planner corpus', :content_hash, 'explain-v1'
                )
                """
            ),
            {"content_hash": "4" * 64},
        )
        await session.execute(
            text(
                """
                INSERT INTO external_source_search_chunks (
                    id, document_id, chunk_key, represented_section_keys,
                    kind, heading_path, model_text, display_markdown, search_text,
                    start_offset, end_offset, embedding
                )
                SELECT
                    (
                        '42000000-0000-4000-' ||
                        lpad(to_hex(series), 4, '0') || '-' ||
                        lpad(to_hex(series), 12, '0')
                    )::uuid,
                    '41000000-0000-4000-8000-000000000001'::uuid,
                    'chunk-' || series, ARRAY[]::text[], 'passage',
                    ARRAY[]::text[], 'model text ' || series,
                    'display markdown ' || series,
                    CASE WHEN series % 10 = 0
                        THEN 'indexable external passage ' || series
                        ELSE 'unrelated external passage ' || series END,
                    0, 1, NULL
                FROM generate_series(1, 1000) AS series
                """
            )
        )
        await session.commit()
        await session.execute(text("ANALYZE external_source_search_chunks"))
        await session.execute(text("ANALYZE external_source_documents"))

        keyword_search = _build_keyword_search(
            normalized_query="indexable",
            source=ExternalSource.NLAB,
            candidate_limit=_PLANNER_CANDIDATE_LIMIT,
            excluded_document_keys=set(),
        )
        compiled = select(keyword_search.c.chunk_id, keyword_search.c.rank).compile(
            dialect=postgresql.dialect(),
            compile_kwargs={"literal_binds": True},
        )
        plan = "\n".join(
            str(row)
            for row in (
                await session.execute(text(f"EXPLAIN (COSTS OFF) {compiled}"))
            ).scalars()
        )

    assert (
        "Index Scan using "
        f"{EXTERNAL_SOURCE_CHUNK_BM25_INDEX_NAME} "
        "on external_source_search_chunks"
    ) in plan
    assert "Order By: (search_text <@>" in plan
    assert "Seq Scan on external_source_search_chunks" not in plan


async def test_parent_child_replacement_plans_use_leading_unique_indexes(
    postgres_session_factory,
) -> None:
    """Prove the dropped document-only indexes have exact leading replacements."""

    target_document_id = "43000000-0000-4000-8000-000000000001"
    async with postgres_session_factory() as session:
        await session.execute(
            text(
                """
                INSERT INTO external_source_documents (
                    id, source, source_key, title, normalized_title,
                    canonical_url, markdown, content_hash, index_fingerprint
                )
                SELECT
                    md5('plan-document-' || series)::uuid,
                    'nlab', 'pages/plan-' || series || '/content.md',
                    'Plan ' || series, 'plan ' || series,
                    'https://ncatlab.org/nlab/show/Plan+' || series,
                    'planner corpus', md5('plan-' || series), 'plan-v1'
                FROM generate_series(1, 500) AS series
                """
            )
        )
        await session.execute(
            text(
                """
                INSERT INTO external_source_documents (
                    id, source, source_key, title, normalized_title,
                    canonical_url, markdown, content_hash, index_fingerprint
                ) VALUES (
                    :document_id, 'nlab', 'pages/target-plan/content.md',
                    'Target plan', 'target plan',
                    'https://ncatlab.org/nlab/show/Target+plan',
                    'planner corpus', :content_hash, 'plan-v1'
                )
                """
            ),
            {"document_id": target_document_id, "content_hash": "9" * 64},
        )
        await session.execute(
            text(
                """
                INSERT INTO external_source_search_chunks (
                    id, document_id, chunk_key, represented_section_keys,
                    kind, heading_path, model_text, display_markdown, search_text,
                    start_offset, end_offset, embedding
                )
                SELECT md5(document.id::text || ':' || child)::uuid,
                       document.id, 'chunk-' || child, ARRAY[]::text[],
                       'passage', ARRAY[]::text[], 'm', 'm', 's', 0, 1, NULL
                FROM external_source_documents AS document
                CROSS JOIN generate_series(1, 20) AS child
                """
            )
        )
        await session.execute(
            text(
                """
                INSERT INTO external_source_nlab_aliases (id, document_id, alias)
                SELECT md5('alias:' || document.id::text || ':' || child)::uuid,
                       document.id, 'alias-' || child
                FROM external_source_documents AS document
                CROSS JOIN generate_series(1, 20) AS child
                """
            )
        )
        await session.commit()
        await session.execute(text("ANALYZE external_source_search_chunks"))
        await session.execute(text("ANALYZE external_source_nlab_aliases"))

        plans: list[str] = []
        for statement in (
            "SELECT chunk_key FROM external_source_search_chunks "
            "WHERE document_id = :document_id",
            "DELETE FROM external_source_search_chunks "
            "WHERE document_id = :document_id",
            "SELECT alias FROM external_source_nlab_aliases "
            "WHERE document_id = :document_id",
            "DELETE FROM external_source_nlab_aliases WHERE document_id = :document_id",
        ):
            plans.append(
                "\n".join(
                    str(row)
                    for row in (
                        await session.execute(
                            text(f"EXPLAIN (COSTS OFF) {statement}"),
                            {"document_id": target_document_id},
                        )
                    ).scalars()
                )
            )

    assert all("uq_external_source_chunk_key" in plan for plan in plans[:2]), plans[:2]
    assert all("uq_external_source_nlab_alias" in plan for plan in plans[2:]), plans[2:]
    assert all("Seq Scan" not in plan for plan in plans), plans


async def test_hybrid_rrf_keeps_both_candidate_channels_source_scoped(
    postgres_session_factory,
) -> None:
    dimensions = 1024
    query_vector = [1.0] + [0.0] * (dimensions - 1)
    nlab = parse_nlab_document(
        "pages/hybrid/content.md",
        "# Hybrid\n\nThis passage has no lexical overlap with the query.",
        title="Hybrid nLab",
    )
    stacks = parse_stacks_document(
        "other.tex",
        r"\section{Other} A second semantically indexed passage.",
    )
    async with postgres_session_factory() as session, session.begin():
        repository = ExternalSourceRepository(session)
        for document in (nlab, stacks):
            chunks = build_external_source_chunks(document)
            await repository.replace_document(
                document,
                chunks,
                embeddings=tuple(tuple(query_vector) for _ in chunks),
                index_fingerprint="postgres-hybrid-test",
            )

    settings = Settings(_env_file=None, pgvector_dimensions=dimensions)
    async with postgres_session_factory() as session:
        results = await ExternalSourceRetrievalService(
            session,
            settings=settings,
            embedding_runtime=_FixedEmbeddingRuntime(query_vector),
        ).search(
            "quasar-vector-only-token",
            sources=(ExternalSource.NLAB,),
            limit_per_source=5,
        )

    assert results
    assert all(result.source is ExternalSource.NLAB for result in results)
    assert results[0].match_kind is ExternalSourceMatchKind.HYBRID


async def test_wikipedia_uses_real_postgres_hybrid_retrieval_and_source_filtering(
    postgres_session_factory,
) -> None:
    dimensions = 1024
    query_vector = [1.0] + [0.0] * (dimensions - 1)
    wikipedia = wikipedia_article_to_document(
        "Zeta_widget_(fixture)",
        "Zeta widget (fixture)",
        "<p>A zeta widget has a composable fixture operation and a key.</p>",
    )
    nlab = parse_nlab_document(
        "pages/unrelated/content.md",
        "# Unrelated\n\nA semantically close but unauthorized passage.",
        title="Unrelated nLab",
    )
    async with postgres_session_factory() as session, session.begin():
        repository = ExternalSourceRepository(session)
        for document in (wikipedia, nlab):
            chunks = build_external_source_chunks(document)
            await repository.replace_document(
                document,
                chunks,
                embeddings=tuple(tuple(query_vector) for _ in chunks),
                index_fingerprint="postgres-wikipedia-hybrid-test",
            )

    settings = Settings(_env_file=None, pgvector_dimensions=dimensions)
    async with postgres_session_factory() as session:
        results = await ExternalSourceRetrievalService(
            session,
            settings=settings,
            embedding_runtime=_FixedEmbeddingRuntime(query_vector),
        ).search(
            "quasar-vector-only-token",
            sources=(ExternalSource.WIKIPEDIA,),
            limit_per_source=5,
        )

    assert results
    assert all(result.source is ExternalSource.WIKIPEDIA for result in results)
    assert results[0].source_key == "Zeta_widget_(fixture)"
    assert results[0].match_kind is ExternalSourceMatchKind.HYBRID


async def test_external_source_retrieval_orders_exact_title_before_real_bm25_match(
    postgres_session_factory,
) -> None:
    exact_document = parse_nlab_document(
        "pages/exact/content.md",
        "An article whose body does not contain the distinctive query phrase.",
        title="Spectral banana",
    )
    lexical_document = parse_nlab_document(
        "pages/lexical/content.md",
        "# Construction\n\nThe spectral banana construction is indexable here.\n",
        title="Unrelated topic",
    )
    async with postgres_session_factory() as session, session.begin():
        repository = ExternalSourceRepository(session)
        for document in (exact_document, lexical_document):
            await repository.replace_document(
                document,
                build_external_source_chunks(document),
            )

    async with postgres_session_factory() as session:
        results = await ExternalSourceRetrievalService(session).search(
            "spectral banana",
            sources=(ExternalSource.NLAB,),
            limit_per_source=5,
        )

    assert [(result.title, result.match_kind) for result in results[:2]] == [
        ("Spectral banana", ExternalSourceMatchKind.EXACT_TITLE),
        ("Unrelated topic", ExternalSourceMatchKind.BM25),
    ]
    assert [result.source_rank for result in results[:2]] == [1, 2]


async def test_exact_title_omits_persisted_document_without_chunks(
    postgres_session_factory,
) -> None:
    document = parse_nlab_document(
        "pages/missing-title-chunk/content.md",
        "Raw document text must not become a retrieval result.",
        title="Missing title chunk",
    )
    async with postgres_session_factory() as session, session.begin():
        await ExternalSourceRepository(session).replace_document(document, ())

    async with postgres_session_factory() as session:
        results = await ExternalSourceRetrievalService(session).search(
            "Missing title chunk",
            sources=(ExternalSource.NLAB,),
        )

    assert results == []


async def test_exact_tag_rejects_persisted_section_without_representing_chunk(
    postgres_session_factory,
) -> None:
    document = parse_stacks_document(
        "missing-tag-chunk.tex",
        r"\begin{lemma}\label{lemma-missing}Raw section text.\end{lemma}",
        tags={"lemma-missing": "ZBAD"},
    )
    async with postgres_session_factory() as session, session.begin():
        await ExternalSourceRepository(session).replace_document(document, ())

    async with postgres_session_factory() as session:
        with pytest.raises(ExternalSourceRetrievalInvariantError, match="persisted"):
            await ExternalSourceRetrievalService(session).search(
                "ZBAD",
                sources=(ExternalSource.STACKS,),
            )


async def test_exact_tag_selects_persisted_source_opening(
    postgres_session_factory,
) -> None:
    parsed = parse_stacks_document(
        "test.tex",
        "\\section{First}\n\\label{first}\n\\begin{lemma}\\label{high}"
        + ("Opening lemma. " * 150)
        + "\\end{lemma}\n\n\\begin{lemma}\\label{low}"
        + ("Later lemma. " * 170)
        + "\\end{lemma}\n",
        tags={"first": "Z001", "high": "ZZZZ", "low": "ZAAA"},
    )
    opening, later = build_external_source_chunks(parsed)
    assert opening.chunk_key > later.chunk_key
    async with postgres_session_factory() as session, session.begin():
        await ExternalSourceRepository(session).replace_document(
            parsed, (later, opening)
        )

    async with postgres_session_factory() as session:
        service = ExternalSourceRetrievalService(session)
        for tag, expected in (("Z001", opening), ("ZZZZ", opening), ("ZAAA", later)):
            [result] = await service.search(
                tag, sources=(ExternalSource.STACKS,), limit_per_source=1
            )
            section = next(section for section in parsed.sections if section.tag == tag)
            assert result.match_kind is ExternalSourceMatchKind.EXACT_TAG
            assert result.section_tag == tag
            assert section.key in result.section_keys
            assert result.chunk_key == expected.chunk_key
            assert result.canonical_text == expected.canonical_text
            assert result.model_text == expected.model_text
            assert result.display_markdown == expected.display_markdown
            assert (result.start_offset, result.end_offset) == (
                expected.start_offset,
                expected.end_offset,
            )
            assert (
                result.start_line
                == parsed.markdown.count("\n", 0, section.start_offset) + 1
            )


async def test_exact_title_observes_only_committed_atomic_replacements(
    postgres_database,
) -> None:
    source_key = "pages/atomic-title/content.md"
    title = "Atomic title"
    old_document = parse_nlab_document(
        source_key,
        "Old completely indexed projection.",
        title=title,
    )
    new_document = parse_nlab_document(
        source_key,
        "New completely indexed projection.",
        title=title,
    )
    factory = async_sessionmaker(postgres_database.engine, expire_on_commit=False)
    async with factory() as session, session.begin():
        await ExternalSourceRepository(session).replace_document(
            old_document,
            build_external_source_chunks(old_document),
        )

    async with factory() as writer:
        await writer.begin()
        await ExternalSourceRepository(writer).replace_document(
            new_document,
            build_external_source_chunks(new_document),
        )

        async with factory() as reader:
            [visible] = await ExternalSourceRetrievalService(reader)._exact_titles(
                title,
                ExternalSource.NLAB,
                1,
            )
        assert "Old completely indexed projection." in visible.canonical_text

        await writer.commit()

    async with factory() as reader:
        [visible] = await ExternalSourceRetrievalService(reader)._exact_titles(
            title,
            ExternalSource.NLAB,
            1,
        )
    assert "New completely indexed projection." in visible.canonical_text


async def test_tagged_proof_bm25_hit_searches_and_fetches_owning_statement(
    postgres_session_factory,
) -> None:
    parsed = parse_stacks_document(
        "fixture-descent.tex",
        r"""\section{Descent}\label{section-descent}
\begin{lemma}\label{lemma-descent}
Every admitted object has the stated descent property.
\end{lemma}
\begin{proof}
The quasaric frobnicator argument proves the assertion uniquely.
\end{proof}
""",
        tags={
            "section-descent": "ZE01",
            "lemma-descent": "ZE02",
        },
    )
    chunks = build_external_source_chunks(parsed)
    statement = next(
        section for section in parsed.sections if section.key == "tag:ZE02"
    )
    proof = next(
        section for section in parsed.sections if section.key == "tag:ZE02:proof"
    )
    statement_proof_chunk = next(
        chunk
        for chunk in chunks
        if statement.key in chunk.represented_section_keys
        and proof.key in chunk.represented_section_keys
    )
    assert statement.linked_section_keys == (proof.key,)
    assert proof.linked_section_keys == (statement.key,)

    async with postgres_session_factory() as session, session.begin():
        await ExternalSourceRepository(session).replace_document(
            parsed,
            chunks,
        )

    searched, search_artifact = await search_external_sources_impl(
        session_factory=postgres_session_factory,
        query="quasaric frobnicator",
        sources=("stacks",),
    )

    group = searched["sources"][0]
    assert group["status"] == "success"
    result = group["results"][0]
    assert result["source"] == "stacks"
    assert result["reference"] == "fixture-descent.tex"
    assert result["start_line"] >= 1
    assert result["text"] == statement_proof_chunk.model_text
    assert statement.content in result["text"]
    assert proof.content in result["text"]
    search_evidence = search_artifact["entries"][0]
    assert search_evidence["section_label_or_tag"] == "ZE01"
    assert search_evidence["exact_model_visible_text"] == result["text"]
    assert search_evidence["canonical_text"] == statement_proof_chunk.canonical_text
    assert search_evidence["canonical_url"] == (
        "https://stacks.math.columbia.edu/tag/ZE01"
    )

    fetched, fetch_artifact = await external_source_read_impl(
        session_factory=postgres_session_factory,
        source=result["source"],
        reference=result["reference"],
        start_line=result["start_line"],
        limit=50,
    )

    fetched_text = fetched["text"]
    assert "Every admitted object has the stated descent property." in fetched_text
    assert "The quasaric frobnicator argument proves the assertion uniquely." in (
        fetched_text
    )
    fetch_evidence = fetch_artifact["entries"][0]
    assert fetch_evidence["section_label_or_tag"] == "ZE01"
    assert fetch_evidence["canonical_url"] == (
        "https://stacks.math.columbia.edu/tag/ZE01"
    )
