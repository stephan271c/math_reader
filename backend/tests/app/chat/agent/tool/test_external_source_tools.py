from __future__ import annotations

import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.chat.agent.tool.external_sources import (
    external_source_fetch_impl,
    external_source_search_impl,
)
from app.chat.agent.tool.types import external_source_artifact_entry
from app.external_sources.chunking import build_external_source_chunks
from app.external_sources.contracts import (
    ExternalSourceEvidence,
    ExternalSourceReference,
)
from app.external_sources.models import (
    ExternalSourceDocument,
    ExternalSource,
    ExternalSourceSection,
)
from app.external_sources.read_limits import EXTERNAL_SOURCE_READ_MAX_TOTAL_CHARS
from app.external_sources.parsing import parse_stacks_document
from app.external_sources.repository import (
    ExternalSourceRepository,
    external_source_document_public_id,
)
from app.external_sources.retrieval import (
    ExternalSourceMatchKind,
    ExternalSourceRetrievalInvariantError,
    ExternalSourceRetrievalService,
    ExternalSourceSearchResult,
    _project_bm25_result,
)
from app.external_sources.service import (
    ExternalSourceHandleError,
    ExternalSourceNotFoundError,
    encode_article_id,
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
        offset=7,
        canonical_text="Exact [[source|source-derived]] passage.",
        model_text="Exact source-derived passage.",
    )


async def test_search_isolates_missing_chunk_invariant_to_affected_source(
    session_factory: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_search(self, _query, *, sources, limit_per_source):
        del self, limit_per_source
        if sources == (ExternalSource.NLAB,):
            raise ExternalSourceRetrievalInvariantError("missing indexed chunk")
        return []

    monkeypatch.setattr(ExternalSourceRetrievalService, "search", fake_search)
    monkeypatch.setattr(
        "app.external_sources.retrieval._is_postgresql_session",
        lambda _session: True,
    )

    content, artifact = await external_source_search_impl(
        session_factory=session_factory,
        query="synthetic query",
        sources=("nlab", "stacks"),
        limit_per_source=1,
    )

    assert content["sources"] == [
        {"source": "nlab", "status": "error", "results": []},
        {"source": "stacks", "status": "no_results", "results": []},
    ]
    assert artifact["entries"] == []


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
        canonical_text="Exact source text $x$.",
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
        "canonical_text": "Exact source text $x$.",
        "result_kind": "fetch",
        **({"renderer": renderer} if renderer_expected else {}),
    }


def test_artifact_handles_remain_internal_canonical_identifiers() -> None:
    public_id = external_source_document_public_id(
        ExternalSource.NLAB, "pages/fixture-sheaf.md"
    )
    article_id = encode_article_id(ExternalSource.NLAB, public_id)

    assert article_id == f"nlab:{public_id}"
    wikipedia_path = "Zeta_widget_(fixture)"
    wikipedia_article_id = encode_article_id("wikipedia", wikipedia_path)
    assert wikipedia_article_id == "wikipedia:Zeta_widget_%28fixture%29"


async def test_external_source_search_serializes_direct_read_reference(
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
                                "reference": type(
                                    "Reference",
                                    (),
                                    {
                                        "source": "stacks",
                                        "article": "internal/path.tex",
                                        "offset": 7,
                                    },
                                )(),
                                "title": stacks.title,
                                "chunk": stacks.model_text,
                                "references": (),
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
            ExternalSourceEvidence(
                source="stacks",
                article_id="stacks:Z0HT",
                upstream_source_key=stacks.source_key,
                title=stacks.title,
                canonical_url=stacks.canonical_url,
                section_label_or_tag="Z0HT",
                exact_model_visible_text=stacks.model_text,
                canonical_text=stacks.canonical_text,
                result_kind="search",
            ),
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
                        "reference": {
                            "source": "stacks",
                            "article": "internal/path.tex",
                            "offset": 7,
                        },
                        "title": "Exact title",
                        "chunk": "Exact source-derived passage.",
                        "references": [],
                    }
                ],
            },
            {"source": "nlab", "status": "no_results", "results": []},
        ]
    }
    assert "canonical_url" not in content["sources"][0]["results"][0]
    assert "chunk_key" not in content["sources"][0]["results"][0]
    assert artifact["entries"][0]["canonical_url"] == stacks.canonical_url
    assert artifact["entries"][0]["exact_model_visible_text"] == stacks.model_text
    assert artifact["entries"][0]["canonical_text"] == stacks.canonical_text


async def test_external_source_fetch_reads_numbered_line_windows(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    document = ExternalSourceDocument(
        source="nlab",
        source_key="pages/fixture-sheaf.md",
        public_id=external_source_document_public_id("nlab", "pages/fixture-sheaf.md"),
        title="Sheaf",
        normalized_title="sheaf",
        canonical_url="https://ncatlab.org/nlab/show/Fixture+sheaf",
        raw_source="raw must not be fetched",
        markdown=(
            "First [line](https://example.test/raw).\n"
            "Second line.\nThird line.\nFourth line."
        ),
        sections=[],
    )
    async with session_factory() as session:
        session.add(document)
        await session.commit()

    first, first_artifact = await external_source_fetch_impl(
        session_factory=session_factory,
        source="nlab",
        article="Sheaf",
        offset=1,
        limit=2,
    )
    second, second_artifact = await external_source_fetch_impl(
        session_factory=session_factory,
        source="nlab",
        article="Sheaf",
        offset=first["next_offset"] or 1,
        limit=2,
    )

    assert first["text"] == (
        "00001 | First [line](https://example.test/raw).\n00002 | Second line."
    )
    assert first["next_offset"] == 3
    assert first["has_more"] is True
    assert second["text"] == "00003 | Third line.\n00004 | Fourth line."
    assert second["next_offset"] is None
    assert first_artifact["entries"][0]["exact_model_visible_text"] == first["text"]
    assert second_artifact["entries"][0]["exact_model_visible_text"] == second["text"]
    assert first_artifact["entries"][0]["canonical_text"] == (
        "First [line](https://example.test/raw).\nSecond line."
    )
    assert second_artifact["entries"][0]["canonical_text"] == (
        "Third line.\nFourth line."
    )
    assert "raw must not be fetched" not in str(first)

    with pytest.raises(ExternalSourceNotFoundError):
        await external_source_fetch_impl(
            session_factory=session_factory,
            source="nlab",
            article="https://ncatlab.org/nlab/show/Fixture+sheaf",
        )
    with pytest.raises(ExternalSourceHandleError, match="4 lines total"):
        await external_source_fetch_impl(
            session_factory=session_factory,
            source="nlab",
            article="Sheaf",
            offset=5,
        )


async def test_external_source_fetch_marks_and_consumes_an_overlong_line(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    document = ExternalSourceDocument(
        source="nlab",
        source_key="pages/long.md",
        public_id=external_source_document_public_id("nlab", "pages/long.md"),
        title="Long",
        normalized_title="long",
        canonical_url="https://ncatlab.org/nlab/show/long",
        raw_source="raw",
        markdown=f"{'x' * (EXTERNAL_SOURCE_READ_MAX_TOTAL_CHARS + 1000)}\nBeta",
        sections=[],
    )
    async with session_factory() as session:
        session.add(document)
        await session.commit()

    first, first_artifact = await external_source_fetch_impl(
        session_factory=session_factory,
        source="nlab",
        article="Long",
        offset=1,
        limit=2,
    )
    assert len(first["text"]) <= EXTERNAL_SOURCE_READ_MAX_TOTAL_CHARS
    assert first["text"].endswith("[line truncated to fit total character limit]")
    assert first["end_line"] == 1
    assert first["next_offset"] == 2
    assert first["truncated_by"] == "total_chars"
    canonical = first_artifact["entries"][0]["canonical_text"]
    assert canonical
    assert set(canonical) == {"x"}
    assert not canonical.startswith("00001 | ")
    assert "truncated" not in canonical

    second, _ = await external_source_fetch_impl(
        session_factory=session_factory,
        source="nlab",
        article="Long",
        offset=first["next_offset"] or 1,
        limit=1,
    )
    assert second["text"] == "00002 | Beta"
    assert second["next_offset"] is None


async def test_resolved_section_link_becomes_article_line_reference(
    session_factory: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = ExternalSourceDocument(
        source="nlab",
        source_key="pages/zephyr-nimbus-fixtures/content.md",
        public_id=external_source_document_public_id(
            "nlab", "pages/zephyr-nimbus-fixtures/content.md"
        ),
        title="Zephyr–Nimbus fixtures",
        normalized_title="zephyr nimbus fixtures",
        canonical_url="https://ncatlab.org/nlab/show/Zephyr-Nimbus+fixture",
        raw_source="Lead.\n## Section A\nA.\n## Section B\nB.",
        markdown="Lead.\n## Section A\nA.\n## Section B\nB.",
        sections=[
            ExternalSourceSection(
                source="nlab",
                section_key="heading:section-b",
                kind="heading",
                title="Section B",
                heading_path=["Section B"],
                parent_key=None,
                ordinal=0,
                start_offset=len("Lead.\n## Section A\nA.\n"),
                end_offset=len("Lead.\n## Section A\nA.\n## Section B\nB."),
                content="## Section B\nB.",
                tag=None,
                linked_section_keys=[],
            )
        ],
    )
    source = ExternalSourceDocument(
        source="nlab",
        source_key="pages/use/content.md",
        public_id=external_source_document_public_id("nlab", "pages/use/content.md"),
        title="Use",
        normalized_title="use",
        canonical_url="https://ncatlab.org/nlab/show/Use",
        raw_source="See the reference.",
        markdown="See the reference.",
        sections=[],
    )
    async with session_factory() as session:
        session.add_all([target, source])
        await session.commit()

    result = ExternalSourceSearchResult(
        source=ExternalSource.NLAB,
        source_rank=1,
        match_kind=ExternalSourceMatchKind.BM25,
        source_key=source.source_key,
        public_key=source.public_id,
        section_tag=None,
        title=source.title,
        canonical_url=source.canonical_url,
        chunk_key="lead",
        section_keys=(),
        kind="document",
        heading_path=(),
        offset=1,
        canonical_text="See [[Zephyr–Nimbus fixtures#Section B]].",
        model_text="See Zephyr–Nimbus fixtures, section B.",
        references=(
            ExternalSourceReference(
                source="nlab",
                article=target.source_key,
                title=target.title,
                section_key="heading:section-b",
            ),
        ),
    )

    async def fake_search(_self, *_args, **_kwargs):
        return [result]

    monkeypatch.setattr(ExternalSourceRetrievalService, "search", fake_search)
    monkeypatch.setattr(
        "app.external_sources.retrieval._is_postgresql_session",
        lambda _session: True,
    )
    searched, _ = await external_source_search_impl(
        session_factory=session_factory,
        query="reference",
        sources=("nlab",),
        limit_per_source=1,
    )

    reference = searched["sources"][0]["results"][0]["references"][0]
    assert reference == {
        "source": "nlab",
        "article": target.title,
        "offset": 4,
    }
    fetched, _ = await external_source_fetch_impl(
        session_factory=session_factory,
        **reference,
        limit=2,
    )
    assert fetched["text"] == "00004 | ## Section B\n00005 | B."


async def test_production_tagged_search_reference_fetches_complete_line_window(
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
    assert result["reference"]["source"] == "stacks"
    assert result["reference"]["article"] == "descent.tex"
    assert result["reference"]["offset"] >= 1
    assert search_artifact["entries"][0]["canonical_url"].endswith("/tag/ZE02")

    fetched, _ = await external_source_fetch_impl(
        session_factory=session_factory,
        **result["reference"],
        limit=20,
    )
    assert "Complete statement before the tagged item." in fetched["text"]
    assert "Nested tagged detail." in fetched["text"]
    assert "Complete proof." in fetched["text"]


async def test_wikipedia_search_and_fetch_use_source_native_article_key(
    session_factory: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_key = "Zeta_widget_(fixture)"
    public_id = external_source_document_public_id("wikipedia", source_key)
    article_id = encode_article_id("wikipedia", source_key)
    canonical_url = "https://en.wikipedia.org/wiki/Zeta_widget_(fixture)"
    markdown = "## Definition\n\nA zeta widget has a fixture key $e$."
    document = ExternalSourceDocument(
        source="wikipedia",
        source_key=source_key,
        public_id=public_id,
        title="Zeta widget (fixture)",
        normalized_title="group mathematics",
        canonical_url=canonical_url,
        raw_source="<p>A group has an identity <math>e</math>.</p>",
        markdown=markdown,
        sections=[],
    )
    async with session_factory() as session:
        session.add(document)
        await session.commit()

    search_result = ExternalSourceSearchResult(
        source=ExternalSource.WIKIPEDIA,
        source_rank=1,
        match_kind=ExternalSourceMatchKind.HYBRID,
        source_key=source_key,
        public_key=public_id,
        section_tag=None,
        title=document.title,
        canonical_url=canonical_url,
        chunk_key="zeta-widget-definition",
        section_keys=(),
        kind="section",
        heading_path=("Definition",),
        offset=1,
        canonical_text="A group has an associative operation and identity.",
        model_text="A group has an associative operation and identity.",
    )

    async def fake_search(_self, *_args, **_kwargs):
        return [search_result]

    monkeypatch.setattr(ExternalSourceRetrievalService, "search", fake_search)
    monkeypatch.setattr(
        "app.external_sources.retrieval._is_postgresql_session",
        lambda _session: True,
    )
    content, artifact = await external_source_search_impl(
        session_factory=session_factory,
        query="fixture operation key",
        sources=("wikipedia",),
        limit_per_source=2,
    )

    result = content["sources"][0]["results"][0]
    assert result["reference"] == {
        "source": "wikipedia",
        "article": source_key,
        "offset": 1,
    }
    assert artifact["entries"][0]["article_id"] == article_id

    fetched, fetch_artifact = await external_source_fetch_impl(
        session_factory=session_factory,
        **result["reference"],
        limit=10,
    )
    assert fetched["text"] == (
        "00001 | ## Definition\n00002 | \n00003 | A group has an identity $e$."
    )
    assert fetch_artifact["entries"][0]["article_id"] == article_id
