from __future__ import annotations

import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.chat.agent.tool.external_sources import (
    external_source_fetch_impl,
    external_source_search_impl,
)
from app.chat.agent.tool.types import external_source_artifact_entry
from app.external_sources.chunking import build_external_source_chunks
from app.external_sources.contracts import ExternalSourceEvidence
from app.external_sources.models import (
    ExternalSourceDocument,
    ExternalSourceSection,
    ExternalSource,
)
from app.external_sources.parsing import parse_stacks_document
from app.external_sources.retrieval import (
    ExternalSourceMatchKind,
    ExternalSourceRetrievalService,
    ExternalSourceSearchResult,
    _project_bm25_result,
)
from app.external_sources.repository import (
    ExternalSourceRepository,
    external_source_document_public_id,
)
from app.external_sources.service import (
    ExternalSourceHandleError,
    decode_article_id,
    encode_article_id,
)
from app.external_sources.wikipedia import (
    WikipediaFetchResult,
    WikipediaSearchResult,
    WikipediaSectionLink,
)


def _result(*, source: ExternalSource, public_key: str) -> ExternalSourceSearchResult:
    return ExternalSourceSearchResult(
        source=source,
        source_rank=1,
        match_kind=ExternalSourceMatchKind.BM25,
        source_key="internal/path.tex",
        public_key=public_key,
        section_tag="Z0HT" if source is ExternalSource.STACKS else None,
        title="Exact title",
        canonical_url="https://example.test/external-source",
        chunk_key="private-chunk-id",
        section_keys=("private-section-key",),
        kind="lemma",
        heading_path=("Private heading",),
        text="Exact source-derived passage.",
    )


@pytest.mark.parametrize(
    ("source", "renderer", "renderer_expected"),
    [
        ("nlab", None, False),
        ("stacks", None, False),
        ("wikipedia", None, False),
        ("arxiv", None, True),
        ("arxiv", "official", True),
        ("arxiv", "ar5iv", True),
    ],
)
def test_source_evidence_has_one_exact_artifact_projection(
    source: str,
    renderer: str | None,
    renderer_expected: bool,
) -> None:
    evidence = ExternalSourceEvidence(
        source=source,  # type: ignore[arg-type]
        article_id=f"{source}:article",
        upstream_source_key="upstream-key",
        title="Exact title",
        canonical_url="https://example.test/exact",
        section_label_or_tag="section",
        exact_model_visible_text="Exact source text $x$.",
        result_kind="fetch",
        renderer=renderer,  # type: ignore[arg-type]
    )

    projected = external_source_artifact_entry(evidence)

    assert projected == {
        "source": source,
        "article_id": f"{source}:article",
        "upstream_source_key": "upstream-key",
        "title": "Exact title",
        "canonical_url": "https://example.test/exact",
        "section_label_or_tag": "section",
        "exact_model_visible_text": "Exact source text $x$.",
        "result_kind": "fetch",
        **({"renderer": renderer} if renderer_expected else {}),
    }


def test_article_handles_are_source_qualified_canonical_and_not_urls() -> None:
    public_id = external_source_document_public_id(
        ExternalSource.NLAB, "pages/fixture-sheaf.md"
    )
    article_id = encode_article_id(ExternalSource.NLAB, public_id)

    assert len(public_id) == 43
    assert article_id == f"nlab:{public_id}"
    assert "sheaf" not in article_id
    assert decode_article_id(article_id) == (ExternalSource.NLAB, public_id)

    for value in (
        "https://ncatlab.org/nlab/show/Fixture+sheaf",
        "nlab:https%3A%2F%2Fncatlab.org",
        "/var/lib/external_sources/sheaf.md",
        "unknown:sheaf",
        "nlab:sheaf theory",
        "nlab:pages%2Ffixture-sheaf.md",
    ):
        with pytest.raises(ExternalSourceHandleError):
            decode_article_id(value)


async def test_external_source_search_serializes_no_internal_retrieval_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stacks = _result(source=ExternalSource.STACKS, public_key="Z0HT")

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

    async def fake_search_external_sources(**_kwargs):
        return FakeSearchResponse()

    monkeypatch.setattr(
        "app.chat.agent.tool.external_sources.search_external_sources",
        fake_search_external_sources,
    )
    content, artifact = await external_source_search_impl(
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


async def test_external_source_fetch_pages_stored_article_and_isolates_section_handles(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    first_key = "pages/fixture-sheaf.md"
    second_key = "pages/topos.md"
    first_public_id = external_source_document_public_id("nlab", first_key)
    second_public_id = external_source_document_public_id("nlab", second_key)
    first = ExternalSourceDocument(
        source="nlab",
        source_key=first_key,
        public_id=first_public_id,
        title="Sheaf",
        normalized_title="sheaf",
        canonical_url="https://ncatlab.org/nlab/show/Fixture+sheaf",
        raw_source="raw must not be fetched",
        markdown="ABCDEFGHIJKL",
        sections=[
            ExternalSourceSection(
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
    second = ExternalSourceDocument(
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
    first_page, first_artifact = await external_source_fetch_impl(
        session_factory=session_factory,
        article_id=article_id,
        section_id=None,
        cursor=None,
        max_chars=5,
    )
    second_page, second_artifact = await external_source_fetch_impl(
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
    section_result, _ = await external_source_fetch_impl(
        session_factory=session_factory,
        article_id=article_id,
        section_id=section_id,
        cursor=None,
        max_chars=20,
    )
    assert section_result["content"] == "ABCDEF"

    with pytest.raises(ExternalSourceHandleError, match="another article"):
        await external_source_fetch_impl(
            session_factory=session_factory,
            article_id=encode_article_id("nlab", second_public_id),
            section_id=section_id,
            cursor=None,
            max_chars=20,
        )


async def test_stacks_tag_fetch_reads_linked_statement_and_proof_by_default(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    document = ExternalSourceDocument(
        source="stacks",
        source_key="more-algebra/descent.tex",
        public_id=external_source_document_public_id(
            "stacks", "more-algebra/descent.tex"
        ),
        title="Descent",
        normalized_title="descent",
        canonical_url="https://stacks.math.columbia.edu/tag/Z0HT",
        raw_source="raw",
        markdown="Lemma statement.\n\nProof text.",
        sections=[
            ExternalSourceSection(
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
            ExternalSourceSection(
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

    content, artifact = await external_source_fetch_impl(
        session_factory=session_factory,
        article_id="stacks:Z0HT",
        section_id=None,
        cursor=None,
        max_chars=100,
    )

    assert content["content"] == "Lemma statement.\n\nProof text."
    assert artifact["entries"][0]["section_label_or_tag"] == "Z0HT"
    assert artifact["entries"][0]["canonical_url"].endswith("/tag/Z0HT")


async def test_production_tagged_bm25_projection_searches_and_fetches_complete_unit(
    session_factory: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = r"""\section{Descent}\label{section-descent}
\begin{lemma}\label{lemma-descent}
Complete statement before the tagged item.
\begin{enumerate}
\item\label{item-detail}Nested tagged detail.
\item Untagged detail.
\end{enumerate}
Complete statement conclusion.
\end{lemma}
\begin{proof}Complete proof.\end{proof}
"""
    parsed = parse_stacks_document(
        "descent.tex",
        source,
        tags={
            "section-descent": "ZE01",
            "lemma-descent": "ZE02",
            "item-detail": "ZE03",
        },
    )
    chunks = build_external_source_chunks(parsed)
    async with session_factory() as session, session.begin():
        stored = await ExternalSourceRepository(session).replace_document(
            parsed, chunks
        )
        lemma_chunk = next(
            chunk
            for chunk in stored.chunks
            if "Complete statement before" in chunk.canonical_text
        )
        projected = _project_bm25_result(
            source=ExternalSource.STACKS,
            chunk=lemma_chunk,
            document=stored,
        )

    async def fake_search(_self, *_args, **_kwargs):
        return [projected]

    monkeypatch.setattr(ExternalSourceRetrievalService, "search", fake_search)
    monkeypatch.setattr(
        "app.external_sources.retrieval._is_postgresql_session",
        lambda _session: True,
    )
    searched, search_artifact = await external_source_search_impl(
        session_factory=session_factory,
        query="Complete statement",
        sources=("stacks",),
        limit_per_source=1,
    )

    result = searched["sources"][0]["results"][0]
    assert result["article_id"] == "stacks:ZE02"
    assert lemma_chunk.represented_section_keys == ["tag:ZE02"]
    assert result["chunk"] == lemma_chunk.canonical_text
    assert search_artifact["entries"][0]["section_label_or_tag"] == "ZE02"
    assert search_artifact["entries"][0]["canonical_url"].endswith("/tag/ZE02")

    fetched, fetch_artifact = await external_source_fetch_impl(
        session_factory=session_factory,
        article_id=result["article_id"],
        section_id=None,
        cursor=None,
        max_chars=1_000,
    )
    assert "Complete statement before the tagged item." in fetched["content"]
    assert "Nested tagged detail." in fetched["content"]
    assert "Complete proof." in fetched["content"]
    assert fetch_artifact["entries"][0]["canonical_url"].endswith("/tag/ZE02")


async def test_tagged_fetch_selected_tag_controls_canonical_url(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    document = ExternalSourceDocument(
        source="stacks",
        source_key="two-tags.tex",
        public_id=external_source_document_public_id("stacks", "two-tags.tex"),
        title="Two tags",
        normalized_title="two tags",
        canonical_url="https://stacks.math.columbia.edu/",
        raw_source="First.\nSecond.",
        markdown="First.\nSecond.",
        sections=[
            ExternalSourceSection(
                source="stacks",
                section_key="tag:ZF01",
                kind="tagged_statement",
                title="First",
                heading_path=[],
                parent_key=None,
                ordinal=0,
                start_offset=0,
                end_offset=6,
                content="First.",
                tag="ZF01",
                linked_section_keys=[],
            ),
            ExternalSourceSection(
                source="stacks",
                section_key="tag:ZF02",
                kind="tagged_statement",
                title="Second",
                heading_path=[],
                parent_key=None,
                ordinal=1,
                start_offset=7,
                end_offset=14,
                content="Second.",
                tag="ZF02",
                linked_section_keys=[],
            ),
        ],
    )
    async with session_factory() as session:
        session.add(document)
        await session.commit()

    first, _ = await external_source_fetch_impl(
        session_factory=session_factory,
        article_id="stacks:ZF01",
        section_id=None,
        cursor=None,
        max_chars=100,
    )
    second_section_id = next(
        section["section_id"]
        for section in first["sections"]
        if section["title"].endswith("(ZF02)")
    )
    selected, artifact = await external_source_fetch_impl(
        session_factory=session_factory,
        article_id="stacks:ZF01",
        section_id=second_section_id,
        cursor=None,
        max_chars=100,
    )

    assert selected["content"] == "Second."
    assert artifact["entries"][0]["section_label_or_tag"] == "ZF02"
    assert artifact["entries"][0]["canonical_url"].endswith("/tag/ZF02")


async def test_external_source_navigation_pages_all_sections_separately_from_content(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    source_key = "pages/large.md"
    public_id = external_source_document_public_id("nlab", source_key)
    sections = [
        ExternalSourceSection(
            source="nlab",
            section_key=f"section-{index}",
            kind="section",
            title=f"Section {index}",
            heading_path=[f"Section {index}"],
            parent_key=None,
            ordinal=index,
            start_offset=0,
            end_offset=1,
            content="X",
            tag=None,
            linked_section_keys=[],
        )
        for index in range(130)
    ]
    document = ExternalSourceDocument(
        source="nlab",
        source_key=source_key,
        public_id=public_id,
        title="Large",
        normalized_title="large",
        canonical_url="https://ncatlab.org/nlab/show/Large",
        raw_source="X",
        markdown="X",
        sections=sections,
    )
    async with session_factory() as session:
        session.add(document)
        await session.commit()

    article_id = encode_article_id("nlab", public_id)
    first, _ = await external_source_fetch_impl(
        session_factory=session_factory,
        article_id=article_id,
        section_id=None,
        cursor=None,
        max_chars=1,
    )
    second, _ = await external_source_fetch_impl(
        session_factory=session_factory,
        article_id=article_id,
        section_id=None,
        cursor=None,
        navigation_cursor=first["next_navigation_cursor"],
        max_chars=1,
    )
    third, _ = await external_source_fetch_impl(
        session_factory=session_factory,
        article_id=article_id,
        section_id=None,
        cursor=None,
        navigation_cursor=second["next_navigation_cursor"],
        max_chars=1,
    )

    assert len(first["sections"]) == 64
    assert len(second["sections"]) == 64
    assert [section["title"] for section in third["sections"]] == [
        "Section 128",
        "Section 129",
    ]
    assert third["next_navigation_cursor"] is None
    assert first["content"] == second["content"] == third["content"] == "X"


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
    content, artifact = await external_source_search_impl(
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

    fetched, fetch_artifact = await external_source_fetch_impl(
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
    content, artifact = await external_source_search_impl(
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
