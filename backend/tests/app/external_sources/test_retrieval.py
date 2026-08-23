from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.external_sources.models import (
    ExternalSourceDocument,
    ExternalSourceReferenceEdge,
    ExternalSourceSearchChunk,
    ExternalSourceSection,
    ExternalSource,
    normalize_external_sources,
)
from app.external_sources.retrieval import (
    MAX_EXTERNAL_SOURCE_RESULTS_PER_SOURCE,
    ExternalSourceRetrievalDatabaseBoundaryError,
    ExternalSourceRetrievalInvariantError,
    ExternalSourceRetrievalService,
    _project_bm25_result,
)


def test_source_selection_is_ordered_validated_and_deduplicated() -> None:
    assert normalize_external_sources(("stacks", "nlab", "stacks")) == (
        ExternalSource.STACKS,
        ExternalSource.NLAB,
    )
    assert normalize_external_sources(("wikipedia",)) == (ExternalSource.WIKIPEDIA,)


async def test_retrieval_rejects_non_postgresql_database_boundary(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    async with session_factory() as session:
        with pytest.raises(
            ExternalSourceRetrievalDatabaseBoundaryError, match="requires PostgreSQL"
        ):
            ExternalSourceRetrievalService(session)


@pytest.mark.parametrize(
    "limit", [True, 0, -1, MAX_EXTERNAL_SOURCE_RESULTS_PER_SOURCE + 1]
)
async def test_retrieval_validates_per_source_limit(limit: int) -> None:
    service = object.__new__(ExternalSourceRetrievalService)
    service.session = AsyncMock(spec=AsyncSession)
    with pytest.raises(ValueError, match="limit_per_source"):
        await service.search("query", limit_per_source=limit)


async def test_retrieval_keeps_source_ranks_independent_and_in_requested_order() -> (
    None
):
    service = object.__new__(ExternalSourceRetrievalService)
    service.session = AsyncMock(spec=AsyncSession)
    service._search_source = AsyncMock(side_effect=[[], []])

    assert (
        await service.search(
            "query", sources=(ExternalSource.STACKS, ExternalSource.NLAB)
        )
        == []
    )
    assert [
        call.kwargs["source"] for call in service._search_source.await_args_list
    ] == [ExternalSource.STACKS, ExternalSource.NLAB]


async def test_hybrid_retrieval_embeds_query_once_and_passes_vector_to_each_source() -> (
    None
):
    embedded_queries: list[str] = []

    class FakeEmbeddingRuntime:
        def embed_query(self, query: str) -> list[float]:
            embedded_queries.append(query)
            return [0.25, 0.75]

    service = object.__new__(ExternalSourceRetrievalService)
    service.session = AsyncMock(spec=AsyncSession)
    service.settings = SimpleNamespace(pgvector_dimensions=2)
    service.embedding_runtime = FakeEmbeddingRuntime()
    service._search_source = AsyncMock(side_effect=[[], []])

    await service.search(
        "spectral descent",
        sources=(ExternalSource.STACKS, ExternalSource.NLAB),
    )

    assert embedded_queries == ["spectral descent"]
    assert [
        call.kwargs["query_vec"] for call in service._search_source.await_args_list
    ] == [[0.25, 0.75], [0.25, 0.75]]


async def test_hybrid_retrieval_rejects_wrong_query_embedding_dimension() -> None:
    class FakeEmbeddingRuntime:
        def embed_query(self, _query: str) -> list[float]:
            return [1.0]

    service = object.__new__(ExternalSourceRetrievalService)
    service.session = AsyncMock(spec=AsyncSession)
    service.settings = SimpleNamespace(pgvector_dimensions=2)
    service.embedding_runtime = FakeEmbeddingRuntime()

    with pytest.raises(ValueError, match="embedding dimension"):
        await service.search("query", sources=(ExternalSource.NLAB,))


async def test_exact_tag_requires_representing_persisted_chunk() -> None:
    document = ExternalSourceDocument(
        source="stacks",
        source_key="synthetic.tex",
        title="Synthetic",
        canonical_url="https://stacks.math.columbia.edu/",
        markdown="raw section text",
        chunks=[],
    )
    section = ExternalSourceSection(
        section_key="tag:Z0AA",
        kind="tagged_statement",
        title="Lemma",
        heading_path=[],
        parent_key=None,
        ordinal=0,
        start_offset=0,
        end_offset=16,
        tag="Z0AA",
        linked_section_keys=[],
    )
    result = MagicMock()
    result.unique.return_value = result
    result.one_or_none.return_value = (section, document)
    service = object.__new__(ExternalSourceRetrievalService)
    service.session = AsyncMock(spec=AsyncSession)
    service.session.execute.return_value = result

    with pytest.raises(ExternalSourceRetrievalInvariantError, match="persisted"):
        await service._exact_tag("Z0AA")


async def test_exact_title_skips_non_searchable_document_without_chunks() -> None:
    document = ExternalSourceDocument(
        source="nlab",
        source_key="pages/synthetic/content.md",
        title="Synthetic",
        canonical_url="https://example.test/synthetic",
        markdown="raw document fallback",
        chunks=[],
    )
    result = MagicMock()
    result.unique.return_value = result
    result.scalars.return_value = [document]
    service = object.__new__(ExternalSourceRetrievalService)
    service.session = AsyncMock(spec=AsyncSession)
    service.session.execute.return_value = result

    assert await service._exact_titles("Synthetic", ExternalSource.NLAB, 1) == []


async def test_exact_title_projects_only_complete_persisted_chunk() -> None:
    chunk = ExternalSourceSearchChunk(
        chunk_key="lead",
        represented_section_keys=["lead"],
        kind="passage",
        heading_path=["Synthetic"],
        model_text="Readable chunk text.",
        search_text="readable chunk text",
        start_offset=7,
        end_offset=28,
        embedding=None,
    )
    document = ExternalSourceDocument(
        source="nlab",
        source_key="pages/synthetic/content.md",
        title="Synthetic",
        canonical_url="https://example.test/synthetic",
        markdown="prefix\nCanonical chunk text.",
        chunks=[chunk],
        reference_edges=[
            ExternalSourceReferenceEdge(
                target_source="nlab",
                target_source_key="pages/target/content.md",
                target_section_key="heading:target",
            )
        ],
    )
    result = MagicMock()
    result.unique.return_value = result
    result.scalars.return_value = [document]
    service = object.__new__(ExternalSourceRetrievalService)
    service.session = AsyncMock(spec=AsyncSession)
    service.session.execute.return_value = result

    [projected] = await service._exact_titles("Synthetic", ExternalSource.NLAB, 1)

    assert projected.chunk_key == "lead"
    assert projected.section_keys == ("lead",)
    assert projected.kind == "passage"
    assert projected.heading_path == ("Synthetic",)
    assert projected.offset == 2
    assert projected.canonical_text == "Canonical chunk text."
    assert projected.model_text == "Readable chunk text."
    assert projected.references[0].section_key == "heading:target"


async def test_exact_title_uses_full_search_identity_normalization() -> None:
    chunk = ExternalSourceSearchChunk(
        chunk_key="lead",
        represented_section_keys=["lead"],
        kind="passage",
        heading_path=[],
        model_text="Readable text.",
        search_text="readable text",
        start_offset=0,
        end_offset=14,
        embedding=None,
    )
    document = ExternalSourceDocument(
        source="nlab",
        source_key="pages/zephyr-nimbus-fixture.md",
        title="Zephyr–Nimbus fixtures",
        canonical_url="https://example.test/zephyr-nimbus-fixture",
        markdown="Canonical text",
        chunks=[chunk],
    )
    result = MagicMock()
    result.unique.return_value = result
    result.scalars.return_value = [document]
    service = object.__new__(ExternalSourceRetrievalService)
    service.session = AsyncMock(spec=AsyncSession)
    service.session.execute.return_value = result

    [projected] = await service._exact_titles(
        "Zephyr_Nimbus-fixtures", ExternalSource.NLAB, 1
    )

    assert projected.source_key == document.source_key
    statement = service.session.execute.await_args.args[0]
    compiled = statement.compile()
    assert "external_source_documents.normalized_title" in str(statement)
    assert "zephyr nimbus fixtures" in compiled.params.values()
    assert statement._limit_clause.value == 1


def test_bm25_projection_prefers_represented_stacks_tag_and_canonical_url() -> None:
    document = ExternalSourceDocument(
        source="stacks",
        source_key="fixture-algebra.tex",
        title="Algebra",
        canonical_url="https://stacks.math.columbia.edu/",
        markdown="Exact tagged source.",
        sections=[
            ExternalSourceSection(
                section_key="tag:Z0HT",
                kind="tagged_statement",
                title="Lemma",
                heading_path=["Descent"],
                parent_key=None,
                ordinal=0,
                start_offset=0,
                end_offset=20,
                tag="Z0HT",
                linked_section_keys=[],
            )
        ],
    )
    chunk = ExternalSourceSearchChunk(
        chunk_key="tag:Z0HT",
        represented_section_keys=["tag:Z0HT"],
        kind="tagged_statement",
        heading_path=["Descent"],
        model_text="Readable tagged source.",
        search_text="exact tagged source",
        start_offset=0,
        end_offset=20,
        embedding=None,
    )

    result = _project_bm25_result(
        source=ExternalSource.STACKS,
        chunk=chunk,
        document=document,
    )

    assert result.source_key == "fixture-algebra.tex"
    assert result.section_tag == "Z0HT"
    assert result.canonical_url == "https://stacks.math.columbia.edu/tag/Z0HT"
    assert result.canonical_text == "Exact tagged source."
    assert result.model_text == chunk.model_text


def test_bm25_projection_uses_compact_document_reference_edges() -> None:
    document = ExternalSourceDocument(
        source="nlab",
        source_key="page.md",
        title="Page",
        canonical_url="https://example.test/page",
        markdown="[[Target]]",
        sections=[],
        reference_edges=[
            ExternalSourceReferenceEdge(
                target_source="nlab",
                target_source_key="target.md",
                target_section_key=None,
            )
        ],
    )
    chunk = ExternalSourceSearchChunk(
        chunk_key="lead",
        represented_section_keys=["lead"],
        kind="document",
        heading_path=[],
        model_text="Target (reference: Target)",
        search_text="target",
        start_offset=0,
        end_offset=10,
        embedding=None,
    )

    result = _project_bm25_result(
        source=ExternalSource.NLAB,
        chunk=chunk,
        document=document,
    )

    assert result.canonical_text == "[[Target]]"
    assert [(item.source, item.article) for item in result.references] == [
        ("nlab", "target.md")
    ]
