from __future__ import annotations

from datetime import UTC, date, datetime

from app.chat.agent.tool.arxiv import arxiv_read_impl, arxiv_search_impl
from doc_processing.arxiv.research import (
    ArxivMetadataResult,
    ArxivReadWindow,
    ArxivRenderer,
    ArxivSearchQuery,
)


class _Service:
    def __init__(self) -> None:
        self.search_query: ArxivSearchQuery | None = None
        self.read_args: tuple[object, ...] | None = None

    async def search(self, query: ArxivSearchQuery) -> tuple[ArxivMetadataResult, ...]:
        self.search_query = query
        return (
            ArxivMetadataResult(
                versioned_arxiv_id="2012.40076v2",
                title="Exact Paper",
                authors=("Ada Example", "Emmy Fixture"),
                abstract="Exact abstract with $x$.",
                categories=("math.CT",),
                published=datetime(2024, 1, 2, tzinfo=UTC),
                updated=datetime(2024, 2, 3, tzinfo=UTC),
                canonical_abstract_url="https://arxiv.org/abs/2012.40076v2",
            ),
        )

    async def read(
        self,
        versioned_arxiv_id: str,
        *,
        section_id: str | None,
        cursor: str | None,
        max_chars: int,
    ) -> ArxivReadWindow:
        self.read_args = (versioned_arxiv_id, section_id, cursor, max_chars)
        return ArxivReadWindow(
            versioned_arxiv_id="2012.40076v2",
            title="Exact Paper",
            canonical_abstract_url="https://arxiv.org/abs/2012.40076v2",
            renderer=ArxivRenderer.ar5iv,
            section_id="section-2",
            section_title="Main theorem",
            content="## Main theorem\n\nExact $x+y$ window.",
            next_cursor="opaque-next",
            sections=(("section-1", "Introduction"), ("section-2", "Main theorem")),
        )


async def test_arxiv_search_content_and_artifact_have_deliberate_shapes() -> None:
    service = _Service()
    content, artifact = await arxiv_search_impl(
        service=service,  # type: ignore[arg-type]
        query="adjunction",
        authors=("Fixture Author",),
        categories=("math.CT",),
        submitted_from=date(2024, 1, 1),
        submitted_until=date(2024, 12, 31),
        limit=4,
    )

    assert service.search_query == ArxivSearchQuery(
        "adjunction",
        authors=("Fixture Author",),
        categories=("math.CT",),
        submitted_from=date(2024, 1, 1),
        submitted_until=date(2024, 12, 31),
        limit=4,
    )
    assert content == {
        "results": [
            {
                "versioned_arxiv_id": "2012.40076v2",
                "title": "Exact Paper",
                "authors": ["Zara Fixture", "Niko Example"],
                "abstract": "Exact abstract with $x$.",
                "categories": ["math.CT"],
                "published": "2024-01-02T00:00:00+00:00",
                "updated": "2024-02-03T00:00:00+00:00",
                "canonical_abstract_url": "https://arxiv.org/abs/2012.40076v2",
                "html_availability": "unknown",
            }
        ]
    }
    assert artifact == {
        "entries": [
            {
                "source": "arxiv",
                "article_id": "2012.40076v2",
                "upstream_source_key": "2012.40076v2",
                "title": "Exact Paper",
                "canonical_url": "https://arxiv.org/abs/2012.40076v2",
                "section_label_or_tag": None,
                "exact_model_visible_text": "Exact abstract with $x$.",
                "result_kind": "search",
                "renderer": None,
            }
        ]
    }
    forbidden_model_keys = {
        "source",
        "upstream_source_key",
        "section_label_or_tag",
        "result_kind",
        "renderer_url",
        "score",
    }
    assert forbidden_model_keys.isdisjoint(content["results"][0])


async def test_arxiv_read_persists_exact_model_visible_window_and_renderer() -> None:
    service = _Service()
    content, artifact = await arxiv_read_impl(
        service=service,  # type: ignore[arg-type]
        versioned_arxiv_id="2012.40076v2",
        section_id="section-2",
        cursor=None,
        max_chars=900,
    )

    assert service.read_args == ("2012.40076v2", "section-2", None, 900)
    assert content == {
        "versioned_arxiv_id": "2012.40076v2",
        "title": "Exact Paper",
        "content": "## Main theorem\n\nExact $x+y$ window.",
        "section_id": "section-2",
        "section_title": "Main theorem",
        "renderer": "ar5iv",
        "canonical_abstract_url": "https://arxiv.org/abs/2012.40076v2",
        "next_cursor": "opaque-next",
        "sections": [
            {"section_id": "section-1", "title": "Introduction"},
            {"section_id": "section-2", "title": "Main theorem"},
        ],
    }
    assert artifact["entries"][0]["exact_model_visible_text"] == content["content"]
    assert artifact["entries"][0]["source"] == "arxiv"
    assert artifact["entries"][0]["canonical_url"] == content["canonical_abstract_url"]
