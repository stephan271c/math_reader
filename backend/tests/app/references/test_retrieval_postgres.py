from __future__ import annotations

import pytest

from app.chat.agent.tool.reference import reference_fetch_impl, reference_search_impl
from app.references.chunking import build_reference_chunks
from app.references.models import ReferenceSource
from app.references.parsing import parse_nlab_document, parse_stacks_document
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
    chunks = build_reference_chunks(parsed)
    statement = next(
        section for section in parsed.sections if section.key == "tag:ZE02"
    )
    proof = next(
        section for section in parsed.sections if section.key == "tag:ZE02:proof"
    )
    proof_chunk = next(
        chunk for chunk in chunks if chunk.represented_section_keys == (proof.key,)
    )
    assert statement.linked_section_keys == (proof.key,)
    assert proof.linked_section_keys == (statement.key,)

    async with postgres_session_factory() as session, session.begin():
        await ReferenceRepository(session).replace_document(
            parsed,
            chunks,
        )

    searched, search_artifact = await reference_search_impl(
        session_factory=postgres_session_factory,
        query="quasaric frobnicator",
        sources=("stacks",),
        limit_per_source=1,
    )

    group = searched["sources"][0]
    assert group["status"] == "success"
    result = group["results"][0]
    assert result["article_id"] == "stacks:ZE02"
    assert result["chunk"] == proof_chunk.canonical_text
    search_evidence = search_artifact["entries"][0]
    assert search_evidence["section_label_or_tag"] == "ZE02"
    assert search_evidence["exact_model_visible_text"] == result["chunk"]
    assert search_evidence["canonical_url"] == (
        "https://stacks.math.columbia.edu/tag/ZE02"
    )

    fetched, fetch_artifact = await reference_fetch_impl(
        session_factory=postgres_session_factory,
        article_id=result["article_id"],
        section_id=None,
        cursor=None,
        navigation_cursor=None,
        max_chars=1_000,
    )

    assert fetched["content"] == f"{statement.content}\n\n{proof.content}"
    assert fetch_artifact["entries"][0]["section_label_or_tag"] == "ZE02"
    assert fetch_artifact["entries"][0]["canonical_url"] == (
        "https://stacks.math.columbia.edu/tag/ZE02"
    )
