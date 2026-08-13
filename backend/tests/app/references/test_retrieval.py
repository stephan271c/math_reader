from __future__ import annotations

from unittest.mock import AsyncMock

import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.references.models import ReferenceSource, normalize_reference_sources
from app.references.retrieval import (
    MAX_REFERENCE_RESULTS_PER_SOURCE,
    ReferenceRetrievalDatabaseBoundaryError,
    ReferenceRetrievalService,
)


def test_source_selection_is_ordered_validated_and_deduplicated() -> None:
    assert normalize_reference_sources(("stacks", "nlab", "stacks")) == (
        ReferenceSource.STACKS,
        ReferenceSource.NLAB,
    )
    with pytest.raises(ValueError):
        normalize_reference_sources(("wikipedia",))


async def test_retrieval_rejects_non_postgresql_database_boundary(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    async with session_factory() as session:
        with pytest.raises(
            ReferenceRetrievalDatabaseBoundaryError, match="requires PostgreSQL"
        ):
            ReferenceRetrievalService(session)


@pytest.mark.parametrize("limit", [True, 0, -1, MAX_REFERENCE_RESULTS_PER_SOURCE + 1])
async def test_retrieval_validates_per_source_limit(limit: int) -> None:
    service = object.__new__(ReferenceRetrievalService)
    service.session = AsyncMock(spec=AsyncSession)
    with pytest.raises(ValueError, match="limit_per_source"):
        await service.search("query", limit_per_source=limit)


async def test_retrieval_keeps_source_ranks_independent_and_in_requested_order() -> (
    None
):
    service = object.__new__(ReferenceRetrievalService)
    service.session = AsyncMock(spec=AsyncSession)
    service._search_source = AsyncMock(side_effect=[[], []])

    assert (
        await service.search(
            "query", sources=(ReferenceSource.STACKS, ReferenceSource.NLAB)
        )
        == []
    )
    assert [
        call.kwargs["source"] for call in service._search_source.await_args_list
    ] == [ReferenceSource.STACKS, ReferenceSource.NLAB]
