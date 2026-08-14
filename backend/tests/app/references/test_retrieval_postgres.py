from __future__ import annotations

import pytest

from app.references.chunking import build_reference_chunks
from app.references.models import ReferenceSource
from app.references.parsing import parse_nlab_document
from app.references.repository import ReferenceRepository
from app.references.retrieval import ReferenceMatchKind, ReferenceRetrievalService


pytestmark = pytest.mark.postgres


async def test_reference_retrieval_orders_exact_title_before_real_bm25_match(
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
        repository = ReferenceRepository(session)
        for document in (exact_document, lexical_document):
            await repository.replace_document(
                document,
                build_reference_chunks(document),
            )

    async with postgres_session_factory() as session:
        results = await ReferenceRetrievalService(session).search(
            "spectral banana",
            sources=(ReferenceSource.NLAB,),
            limit_per_source=5,
        )

    assert [(result.title, result.match_kind) for result in results[:2]] == [
        ("Spectral banana", ReferenceMatchKind.EXACT_TITLE),
        ("Unrelated topic", ReferenceMatchKind.BM25),
    ]
    assert [result.source_rank for result in results[:2]] == [1, 2]
