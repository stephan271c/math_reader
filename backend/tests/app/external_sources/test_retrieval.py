from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from app.db import models as _db_models  # noqa: F401 - registers ORM relationships
from app.external_sources.chunking import build_external_source_chunks
from app.external_sources.models import (
    ExternalSourceDocument,
    ExternalSourceReferenceEdge,
    ExternalSourceSearchChunk,
    ExternalSourceSection,
    ExternalSource,
    normalize_external_sources,
)
from app.external_sources.errors import ExternalSourceUnavailableError
from app.external_sources.parsing import parse_stacks_document
from app.external_sources.retrieval import (
    MAX_EXTERNAL_SOURCE_RESULTS_PER_SOURCE,
    ExternalSourceRetrievalInvariantError,
    ExternalSourceRetrievalService,
    _project_bm25_result,
    select_stacks_tagged_section,
)
from app.rag.embeddings import EmbeddingTemporarilyUnavailableError


def test_source_selection_is_ordered_validated_and_deduplicated() -> None:
    assert normalize_external_sources(("stacks", "nlab", "stacks")) == (
        ExternalSource.STACKS,
        ExternalSource.NLAB,
    )
    assert normalize_external_sources(("wikipedia",)) == (ExternalSource.WIKIPEDIA,)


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


async def test_hybrid_retrieval_preserves_declared_embedding_unavailability() -> None:
    class UnavailableEmbeddingRuntime:
        def embed_query(self, _query: str) -> list[float]:
            raise ExternalSourceUnavailableError("safe application boundary")

    service = object.__new__(ExternalSourceRetrievalService)
    service.session = AsyncMock(spec=AsyncSession)
    service.settings = SimpleNamespace(pgvector_dimensions=2)
    service.embedding_runtime = UnavailableEmbeddingRuntime()

    with pytest.raises(ExternalSourceUnavailableError, match="application boundary"):
        await service.search("query", sources=(ExternalSource.NLAB,))


async def test_hybrid_retrieval_translates_declared_temporary_embedding_failure() -> (
    None
):
    failure = EmbeddingTemporarilyUnavailableError("safe embedding boundary")

    class UnavailableEmbeddingRuntime:
        def embed_query(self, _query: str) -> list[float]:
            raise failure

    service = object.__new__(ExternalSourceRetrievalService)
    service.session = AsyncMock(spec=AsyncSession)
    service.settings = SimpleNamespace(pgvector_dimensions=2)
    service.embedding_runtime = UnavailableEmbeddingRuntime()

    with pytest.raises(ExternalSourceUnavailableError) as exc_info:
        await service.search("query", sources=(ExternalSource.NLAB,))

    assert exc_info.value.__cause__ is failure


@pytest.mark.parametrize("failure_type", (FileNotFoundError, PermissionError))
async def test_hybrid_retrieval_does_not_guess_operational_embedding_errors(
    failure_type: type[OSError],
) -> None:
    failure = failure_type("undeclared embedding failure")

    class DefectiveEmbeddingRuntime:
        def embed_query(self, _query: str) -> list[float]:
            raise failure

    service = object.__new__(ExternalSourceRetrievalService)
    service.session = AsyncMock(spec=AsyncSession)
    service.settings = SimpleNamespace(pgvector_dimensions=2)
    service.embedding_runtime = DefectiveEmbeddingRuntime()

    with pytest.raises(failure_type) as exc_info:
        await service.search("query", sources=(ExternalSource.NLAB,))

    assert exc_info.value is failure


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


@pytest.mark.parametrize("reverse_chunks", [False, True])
async def test_exact_tag_selects_source_opening_with_reverse_alphabetical_tags(
    reverse_chunks: bool,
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
    assert all(
        "tag:Z001" in chunk.represented_section_keys for chunk in (opening, later)
    )
    document = ExternalSourceDocument(
        source="stacks",
        source_key=parsed.source_key,
        title=parsed.title,
        canonical_url=parsed.canonical_url,
        markdown=parsed.markdown,
        reference_edges=[],
        chunks=[
            ExternalSourceSearchChunk(
                chunk_key=chunk.chunk_key,
                represented_section_keys=list(chunk.represented_section_keys),
                kind=chunk.kind,
                heading_path=list(chunk.heading_path),
                model_text=chunk.model_text,
                display_markdown=chunk.display_markdown,
                search_text=chunk.search_text,
                start_offset=chunk.start_offset,
                end_offset=chunk.end_offset,
            )
            for chunk in ((later, opening) if reverse_chunks else (opening, later))
        ],
    )
    row = MagicMock()
    row.unique.return_value = row
    service = object.__new__(ExternalSourceRetrievalService)
    service.session = AsyncMock(spec=AsyncSession)
    service.session.execute.return_value = row

    for tag, expected in (("Z001", opening), ("ZZZZ", opening), ("ZAAA", later)):
        section = next(section for section in parsed.sections if section.tag == tag)
        row.one_or_none.return_value = (
            ExternalSourceSection(
                section_key=section.key, start_offset=section.start_offset
            ),
            document,
        )
        result = await service._exact_tag(tag)

        assert result is not None
        assert result.section_tag == tag
        assert section.key in result.section_keys
        assert result.canonical_url == f"https://stacks.math.columbia.edu/tag/{tag}"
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

    nested = next(section for section in parsed.sections if section.tag == "ZZZZ")
    assert opening.start_offset < nested.start_offset < opening.end_offset
    assert "Opening lemma." in opening.canonical_text
    assert "Later lemma." not in opening.canonical_text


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
        display_markdown="Readable **chunk** text.",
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
    assert projected.start_line == 2
    assert projected.canonical_text == "Canonical chunk text."
    assert projected.model_text == "Readable chunk text."
    assert projected.display_markdown == "Readable **chunk** text."
    assert projected.references[0].section_key == "heading:target"


async def test_exact_title_uses_full_search_identity_normalization() -> None:
    chunk = ExternalSourceSearchChunk(
        chunk_key="lead",
        represented_section_keys=["lead"],
        kind="passage",
        heading_path=[],
        model_text="Readable text.",
        display_markdown="Readable text.",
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
        display_markdown="**Lemma.** Readable tagged source.",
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
    assert result.display_markdown == chunk.display_markdown


def test_stacks_tag_selection_uses_persisted_proof_owner() -> None:
    document = ExternalSourceDocument(
        source="stacks",
        source_key="fixture-algebra.tex",
        title="Algebra",
        canonical_url="https://stacks.math.columbia.edu/",
        markdown="statement proof",
        sections=[
            ExternalSourceSection(
                section_key="tag:Z0AA",
                kind="section",
                title="Algebra",
                heading_path=[],
                parent_key=None,
                ordinal=0,
                start_offset=0,
                end_offset=15,
                tag="Z0AA",
                linked_section_keys=[],
            ),
            ExternalSourceSection(
                section_key="tag:Z0HT",
                kind="tagged_statement",
                title="Lemma",
                heading_path=[],
                parent_key=None,
                ordinal=1,
                start_offset=0,
                end_offset=9,
                tag="Z0HT",
                linked_section_keys=["tag:Z0HT:proof"],
            ),
            ExternalSourceSection(
                section_key="tag:Z0HT:proof",
                kind="proof",
                title="Proof",
                heading_path=[],
                parent_key=None,
                ordinal=2,
                start_offset=10,
                end_offset=15,
                tag=None,
                linked_section_keys=["tag:Z0HT"],
            ),
        ],
    )

    statement = select_stacks_tagged_section(document, source_span=(0, 9))
    selected = select_stacks_tagged_section(document, source_span=(10, 15))

    assert statement is not None
    assert statement.tag == "Z0HT"
    assert selected is not None
    assert selected.tag == "Z0HT"

    proof_chunk = ExternalSourceSearchChunk(
        chunk_key="proof-passage",
        represented_section_keys=["tag:Z0AA", "tag:Z0HT:proof"],
        kind="proof",
        heading_path=[],
        model_text="proof",
        display_markdown="**Proof.** proof",
        search_text="proof",
        start_offset=10,
        end_offset=15,
        embedding=None,
    )
    projected = _project_bm25_result(
        source=ExternalSource.STACKS,
        chunk=proof_chunk,
        document=document,
    )
    assert projected.section_tag == "Z0HT"
    assert projected.canonical_text == "proof"


def test_stacks_tag_selection_rejects_span_across_unrelated_tags() -> None:
    document = ExternalSourceDocument(
        source="stacks",
        source_key="fixture-algebra.tex",
        title="Algebra",
        canonical_url="https://stacks.math.columbia.edu/",
        markdown="first second",
        sections=[
            ExternalSourceSection(
                section_key="tag:Z0CC",
                kind="section",
                title="Algebra",
                heading_path=[],
                parent_key=None,
                ordinal=0,
                start_offset=0,
                end_offset=12,
                tag="Z0CC",
                linked_section_keys=[],
            ),
            ExternalSourceSection(
                section_key="tag:Z0AA",
                kind="tagged_statement",
                title="First",
                heading_path=[],
                parent_key=None,
                ordinal=1,
                start_offset=0,
                end_offset=5,
                tag="Z0AA",
                linked_section_keys=[],
            ),
            ExternalSourceSection(
                section_key="tag:Z0BB",
                kind="tagged_statement",
                title="Second",
                heading_path=[],
                parent_key=None,
                ordinal=2,
                start_offset=6,
                end_offset=12,
                tag="Z0BB",
                linked_section_keys=[],
            ),
        ],
    )

    assert select_stacks_tagged_section(document, source_span=(0, 12)) is None
    assert (
        select_stacks_tagged_section(
            document, section_keys=("tag:Z0BB", "tag:Z0CC", "tag:Z0AA")
        )
        is None
    )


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
        display_markdown="[Target](https://ncatlab.org/nlab/show/Target)",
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
