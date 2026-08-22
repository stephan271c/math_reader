from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.external_sources.models import (
    ExternalSourceDocument,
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
from app.external_sources.repository import external_source_document_public_id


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
        public_id="stacks:synthetic",
        title="Synthetic",
        normalized_title="synthetic",
        canonical_url="https://stacks.math.columbia.edu/",
        raw_source="raw section text",
        markdown="raw section text",
        chunks=[],
    )
    section = ExternalSourceSection(
        source="stacks",
        section_key="tag:Z0AA",
        kind="tagged_statement",
        title="Lemma",
        heading_path=[],
        parent_key=None,
        ordinal=0,
        start_offset=0,
        end_offset=16,
        content="raw section text",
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


async def test_exact_title_requires_first_persisted_chunk() -> None:
    document = ExternalSourceDocument(
        source="nlab",
        source_key="pages/synthetic/content.md",
        public_id="nlab:synthetic",
        title="Synthetic",
        normalized_title="synthetic",
        canonical_url="https://example.test/synthetic",
        raw_source="raw document fallback",
        markdown="raw document fallback",
        chunks=[],
    )
    result = MagicMock()
    result.unique.return_value = result
    result.scalars.return_value = [document]
    service = object.__new__(ExternalSourceRetrievalService)
    service.session = AsyncMock(spec=AsyncSession)
    service.session.execute.return_value = result

    with pytest.raises(ExternalSourceRetrievalInvariantError, match="persisted"):
        await service._exact_titles("Synthetic", ExternalSource.NLAB, 1)


async def test_exact_title_projects_only_complete_persisted_chunk() -> None:
    chunk = ExternalSourceSearchChunk(
        source="nlab",
        chunk_key="lead",
        represented_section_keys=["lead"],
        kind="passage",
        heading_path=["Synthetic"],
        canonical_text="Canonical chunk text.",
        model_text="Readable chunk text.",
        search_text="readable chunk text",
        start_offset=7,
        end_offset=28,
        references_json=[
            {
                "source": "nlab",
                "article": "pages/target/content.md",
                "title": "Target",
                "section_key": "heading:target",
            }
        ],
        is_oversized=False,
        diagnostics=[],
        embedding=None,
    )
    document = ExternalSourceDocument(
        source="nlab",
        source_key="pages/synthetic/content.md",
        public_id="nlab:synthetic",
        title="Synthetic",
        normalized_title="synthetic",
        canonical_url="https://example.test/synthetic",
        raw_source="prefix\nCanonical chunk text.",
        markdown="prefix\nCanonical chunk text.",
        chunks=[chunk],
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


def test_bm25_projection_prefers_represented_stacks_tag_and_canonical_url() -> None:
    public_id = external_source_document_public_id("stacks", "fixture-algebra.tex")
    document = ExternalSourceDocument(
        source="stacks",
        source_key="fixture-algebra.tex",
        public_id=public_id,
        title="Algebra",
        normalized_title="algebra",
        canonical_url="https://stacks.math.columbia.edu/",
        raw_source="raw",
        markdown="Exact tagged source.",
        sections=[
            ExternalSourceSection(
                source="stacks",
                section_key="tag:Z0HT",
                kind="tagged_statement",
                title="Lemma",
                heading_path=["Descent"],
                parent_key=None,
                ordinal=0,
                start_offset=0,
                end_offset=20,
                content="Exact tagged source.",
                tag="Z0HT",
                linked_section_keys=[],
            )
        ],
    )
    chunk = ExternalSourceSearchChunk(
        source="stacks",
        chunk_key="tag:Z0HT",
        represented_section_keys=["tag:Z0HT"],
        kind="tagged_statement",
        heading_path=["Descent"],
        canonical_text="Exact tagged source.",
        model_text="Readable tagged source.",
        search_text="exact tagged source",
        start_offset=0,
        end_offset=20,
        references_json=[],
        is_oversized=False,
        diagnostics=[],
        embedding=None,
    )

    result = _project_bm25_result(
        source=ExternalSource.STACKS,
        chunk=chunk,
        document=document,
    )

    assert result.public_key == "Z0HT"
    assert result.section_tag == "Z0HT"
    assert result.canonical_url == "https://stacks.math.columbia.edu/tag/Z0HT"
    assert result.canonical_text == chunk.canonical_text
    assert result.model_text == chunk.model_text


def test_bm25_projection_rejects_malformed_trusted_reference_json() -> None:
    document = ExternalSourceDocument(
        source="nlab",
        source_key="page.md",
        public_id=external_source_document_public_id("nlab", "page.md"),
        title="Page",
        normalized_title="page",
        canonical_url="https://example.test/page",
        raw_source="raw",
        markdown="Passage.",
        sections=[],
    )
    chunk = ExternalSourceSearchChunk(
        source="nlab",
        chunk_key="lead",
        represented_section_keys=["lead"],
        kind="document",
        heading_path=[],
        canonical_text="[[Target]]",
        model_text="Target (reference: Target)",
        search_text="target",
        start_offset=0,
        end_offset=10,
        references_json=[{"source": "nlab", "title": "Target"}],
        is_oversized=False,
        diagnostics=[],
        embedding=None,
    )

    with pytest.raises(ValueError, match="reference 0 has invalid fields"):
        _project_bm25_result(
            source=ExternalSource.NLAB,
            chunk=chunk,
            document=document,
        )
