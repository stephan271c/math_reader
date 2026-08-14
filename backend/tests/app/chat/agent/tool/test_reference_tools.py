from __future__ import annotations

import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.chat.agent.tool.reference import reference_fetch_impl, reference_search_impl
from app.references.models import ReferenceDocument, ReferenceSection, ReferenceSource
from app.references.retrieval import ReferenceMatchKind, ReferenceSearchResult
from app.references.repository import reference_document_public_id
from app.references.service import (
    ReferenceHandleError,
    decode_article_id,
    encode_article_id,
)
from app.references.wikipedia import (
    WikipediaFetchResult,
    WikipediaSearchResult,
    WikipediaSectionLink,
)


def _result(*, source: ReferenceSource, public_key: str) -> ReferenceSearchResult:
    return ReferenceSearchResult(
        source=source,
        source_rank=1,
        match_kind=ReferenceMatchKind.BM25,
        source_key="internal/path.tex",
        public_key=public_key,
        section_tag="Z0HT" if source is ReferenceSource.STACKS else None,
        title="Exact title",
        canonical_url="https://example.test/reference",
        chunk_key="private-chunk-id",
        section_keys=("private-section-key",),
        kind="lemma",
        heading_path=("Private heading",),
        text="Exact source-derived passage.",
    )


def test_article_handles_are_source_qualified_canonical_and_not_urls() -> None:
    public_id = reference_document_public_id(ReferenceSource.NLAB, "pages/fixture-sheaf.md")
    article_id = encode_article_id(ReferenceSource.NLAB, public_id)

    assert len(public_id) == 43
    assert article_id == f"nlab:{public_id}"
    assert "sheaf" not in article_id
    assert decode_article_id(article_id) == (ReferenceSource.NLAB, public_id)

    for value in (
        "https://ncatlab.org/nlab/show/Fixture+sheaf",
        "nlab:https%3A%2F%2Fncatlab.org",
        "/var/lib/references/sheaf.md",
        "unknown:sheaf",
        "nlab:sheaf theory",
        "nlab:pages%2Ffixture-sheaf.md",
    ):
        with pytest.raises(ReferenceHandleError):
            decode_article_id(value)


async def test_reference_search_serializes_no_internal_retrieval_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stacks = _result(source=ReferenceSource.STACKS, public_key="Z0HT")

    class FakeSearchResponse:
        groups = (
            type(
                "Group",
                (),
                {
                    "source": "stacks",
                    "status": "success",
                    "results": (
                        type(
                            "Item",
                            (),
                            {
                                "article_id": "stacks:Z0HT",
                                "title": stacks.title,
                                "chunk": stacks.text,
                            },
                        )(),
                    ),
                },
            )(),
            type(
                "Group",
                (),
                {"source": "nlab", "status": "no_results", "results": ()},
            )(),
        )
        evidence = (
            type(
                "Evidence",
                (),
                {
                    "source": "stacks",
                    "article_id": "stacks:Z0HT",
                    "upstream_source_key": stacks.source_key,
                    "title": stacks.title,
                    "canonical_url": stacks.canonical_url,
                    "section_label_or_tag": "Z0HT",
                    "exact_model_visible_text": stacks.text,
                    "result_kind": "search",
                },
            )(),
        )

    async def fake_search_references(**_kwargs):
        return FakeSearchResponse()

    monkeypatch.setattr(
        "app.chat.agent.tool.reference.search_references", fake_search_references
    )
    content, artifact = await reference_search_impl(
        session_factory=object(),  # type: ignore[arg-type]
        query="descent",
        sources=("stacks", "nlab"),
        limit_per_source=5,
    )

    assert content == {
        "sources": [
            {
                "source": "stacks",
                "status": "success",
                "results": [
                    {
                        "article_id": "stacks:Z0HT",
                        "title": "Exact title",
                        "chunk": "Exact source-derived passage.",
                    }
                ],
            },
            {"source": "nlab", "status": "no_results", "results": []},
        ]
    }
    assert "canonical_url" not in content["sources"][0]["results"][0]
    assert "chunk_key" not in content["sources"][0]["results"][0]
    assert artifact["entries"][0]["canonical_url"] == stacks.canonical_url
    assert artifact["entries"][0]["exact_model_visible_text"] == stacks.text


async def test_reference_fetch_pages_stored_article_and_isolates_section_handles(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    first_key = "pages/fixture-sheaf.md"
    second_key = "pages/topos.md"
    first_public_id = reference_document_public_id("nlab", first_key)
    second_public_id = reference_document_public_id("nlab", second_key)
    first = ReferenceDocument(
        source="nlab",
        source_key=first_key,
        public_id=first_public_id,
        title="Sheaf",
        normalized_title="sheaf",
        canonical_url="https://ncatlab.org/nlab/show/Fixture+sheaf",
        raw_source="raw must not be fetched",
        markdown="ABCDEFGHIJKL",
        sections=[
            ReferenceSection(
                source="nlab",
                section_key="definition",
                kind="definition",
                title="Definition",
                heading_path=["Definition"],
                parent_key=None,
                ordinal=0,
                start_offset=0,
                end_offset=6,
                content="ABCDEF",
                tag=None,
                linked_section_keys=[],
            )
        ],
    )
    second = ReferenceDocument(
        source="nlab",
        source_key=second_key,
        public_id=second_public_id,
        title="Topos",
        normalized_title="topos",
        canonical_url="https://ncatlab.org/nlab/show/topos",
        raw_source="other raw",
        markdown="OTHER ARTICLE",
        sections=[],
    )
    async with session_factory() as session:
        session.add_all([first, second])
        await session.commit()

    article_id = encode_article_id("nlab", first_public_id)
    first_page, first_artifact = await reference_fetch_impl(
        session_factory=session_factory,
        article_id=article_id,
        section_id=None,
        cursor=None,
        max_chars=5,
    )
    second_page, second_artifact = await reference_fetch_impl(
        session_factory=session_factory,
        article_id=article_id,
        section_id=None,
        cursor=first_page["next_cursor"],
        max_chars=5,
    )

    assert first_page["content"] == "ABCDE"
    assert second_page["content"] == "FGHIJ"
    assert first_page["next_cursor"] is not None
    assert first_artifact["entries"][0]["exact_model_visible_text"] == "ABCDE"
    assert second_artifact["entries"][0]["exact_model_visible_text"] == "FGHIJ"
    assert "raw must not be fetched" not in str(first_page)

    section_id = first_page["sections"][0]["section_id"]
    section_result, _ = await reference_fetch_impl(
        session_factory=session_factory,
        article_id=article_id,
        section_id=section_id,
        cursor=None,
        max_chars=20,
    )
    assert section_result["content"] == "ABCDEF"

    with pytest.raises(ReferenceHandleError, match="another article"):
        await reference_fetch_impl(
            session_factory=session_factory,
            article_id=encode_article_id("nlab", second_public_id),
            section_id=section_id,
            cursor=None,
            max_chars=20,
        )


async def test_stacks_tag_fetch_reads_linked_statement_and_proof_by_default(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    document = ReferenceDocument(
        source="stacks",
        source_key="more-algebra/descent.tex",
        public_id=reference_document_public_id("stacks", "more-algebra/descent.tex"),
        title="Descent",
        normalized_title="descent",
        canonical_url="https://stacks.math.columbia.edu/tag/Z0HT",
        raw_source="raw",
        markdown="Lemma statement.\n\nProof text.",
        sections=[
            ReferenceSection(
                source="stacks",
                section_key="statement-Z0HT",
                kind="lemma",
                title="Lemma",
                heading_path=["Descent"],
                parent_key=None,
                ordinal=0,
                start_offset=0,
                end_offset=16,
                content="Lemma statement.",
                tag="Z0HT",
                linked_section_keys=["proof-Z0HT"],
            ),
            ReferenceSection(
                source="stacks",
                section_key="proof-Z0HT",
                kind="proof",
                title="Proof",
                heading_path=["Descent"],
                parent_key="statement-Z0HT",
                ordinal=1,
                start_offset=18,
                end_offset=29,
                content="Proof text.",
                tag=None,
                linked_section_keys=[],
            ),
        ],
    )
    async with session_factory() as session:
        session.add(document)
        await session.commit()

    content, artifact = await reference_fetch_impl(
        session_factory=session_factory,
        article_id="stacks:Z0HT",
        section_id=None,
        cursor=None,
        max_chars=100,
    )

    assert content["content"] == "Lemma statement.\n\nProof text."
    assert artifact["entries"][0]["section_label_or_tag"] == "Z0HT"


class FakeWikipediaAdapter:
    article_id = "wikipedia:signed-article-handle"
    section_id = "wikipedia-section:signed-section-handle"

    def search(self, query: str, *, limit: int = 5):
        assert query == "fixture operation key"
        assert limit == 2
        return (
            WikipediaSearchResult(
                article_id=self.article_id,
                title="Zeta widget (fixture)",
                chunk="A group has an associative operation and identity.",
                article_path="A/Zeta_widget_(fixture)",
                canonical_url="https://en.wikipedia.org/wiki/Zeta_widget_(fixture)",
            ),
        )

    def fetch(
        self,
        article_id: str,
        *,
        section_id: str | None = None,
        cursor: str | None = None,
        max_chars: int = 8_000,
    ):
        assert article_id == self.article_id
        assert section_id == self.section_id
        assert cursor is None
        assert max_chars == 100
        return WikipediaFetchResult(
            article_id=article_id,
            title="Zeta widget (fixture)",
            content="## Definition\n\nA zeta widget has a fixture key $e$.",
            next_cursor="wikipedia-cursor:signed-cursor",
            sections=(
                WikipediaSectionLink(
                    section_id=self.section_id,
                    title="Definition",
                ),
            ),
            article_path="A/Zeta_widget_(fixture)",
            canonical_url="https://en.wikipedia.org/wiki/Zeta_widget_(fixture)",
        )


async def test_wikipedia_search_and_fetch_preserve_exact_offline_evidence() -> None:
    adapter = FakeWikipediaAdapter()
    content, artifact = await reference_search_impl(
        session_factory=object(),  # type: ignore[arg-type]
        query="fixture operation key",
        sources=("wikipedia",),
        limit_per_source=2,
        wikipedia_adapter=adapter,
    )

    assert content == {
        "sources": [
            {
                "source": "wikipedia",
                "status": "success",
                "results": [
                    {
                        "article_id": adapter.article_id,
                        "title": "Zeta widget (fixture)",
                        "chunk": "A group has an associative operation and identity.",
                    }
                ],
            }
        ]
    }
    assert artifact["entries"] == [
        {
            "source": "wikipedia",
            "article_id": adapter.article_id,
            "upstream_source_key": "A/Zeta_widget_(fixture)",
            "title": "Zeta widget (fixture)",
            "canonical_url": "https://en.wikipedia.org/wiki/Zeta_widget_(fixture)",
            "section_label_or_tag": None,
            "exact_model_visible_text": (
                "A group has an associative operation and identity."
            ),
            "result_kind": "search",
        }
    ]

    fetched, fetch_artifact = await reference_fetch_impl(
        session_factory=object(),  # type: ignore[arg-type]
        article_id=adapter.article_id,
        section_id=adapter.section_id,
        cursor=None,
        max_chars=100,
        wikipedia_adapter=adapter,
    )
    assert fetched["content"] == "## Definition\n\nA zeta widget has a fixture key $e$."
    assert fetched["sections"] == [
        {"section_id": adapter.section_id, "title": "Definition"}
    ]
    assert fetch_artifact["entries"][0] == {
        "source": "wikipedia",
        "article_id": adapter.article_id,
        "upstream_source_key": "A/Zeta_widget_(fixture)",
        "title": "Zeta widget (fixture)",
        "canonical_url": "https://en.wikipedia.org/wiki/Zeta_widget_(fixture)",
        "section_label_or_tag": "Definition",
        "exact_model_visible_text": "## Definition\n\nA zeta widget has a fixture key $e$.",
        "result_kind": "fetch",
    }


async def test_unconfigured_wikipedia_failure_is_source_local() -> None:
    content, artifact = await reference_search_impl(
        session_factory=object(),  # type: ignore[arg-type]
        query="groups",
        sources=("wikipedia",),
        limit_per_source=2,
        wikipedia_adapter=None,
    )

    assert content == {
        "sources": [{"source": "wikipedia", "status": "error", "results": []}]
    }
    assert artifact == {"entries": []}
