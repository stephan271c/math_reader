from __future__ import annotations

from unittest.mock import AsyncMock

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
    ExternalSourceRetrievalService,
    _project_bm25_result,
)
from app.external_sources.repository import external_source_document_public_id


def test_source_selection_is_ordered_validated_and_deduplicated() -> None:
    assert normalize_external_sources(("stacks", "nlab", "stacks")) == (
        ExternalSource.STACKS,
        ExternalSource.NLAB,
    )
    with pytest.raises(ValueError):
        normalize_external_sources(("wikipedia",))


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
        search_text="exact tagged source",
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
    assert result.text == chunk.canonical_text
