"""Model-content and durable-evidence projection for arXiv research tools."""

from __future__ import annotations

from datetime import date
from typing import Literal, NotRequired, TypedDict

from app.arxiv.research import ArxivResearchService
from doc_processing.arxiv.research import ArxivMetadataResult, ArxivReadWindow


class ArxivSearchModelResult(TypedDict):
    versioned_arxiv_id: str
    title: str
    authors: list[str]
    abstract: str
    categories: list[str]
    published: str
    updated: str
    canonical_abstract_url: str
    html_availability: Literal["unknown", "available", "unavailable"]


class ArxivSearchModelContent(TypedDict):
    results: list[ArxivSearchModelResult]


class ArxivReadModelSection(TypedDict):
    section_id: str
    title: str


class ArxivReadModelContent(TypedDict):
    versioned_arxiv_id: str
    title: str
    content: str
    section_id: str
    section_title: str
    renderer: Literal["official", "ar5iv"]
    canonical_abstract_url: str
    next_cursor: str | None
    sections: NotRequired[list[ArxivReadModelSection]]


class ArxivArtifactEntry(TypedDict):
    source: Literal["arxiv"]
    article_id: str
    upstream_source_key: str
    title: str
    canonical_url: str
    section_label_or_tag: str | None
    exact_model_visible_text: str
    result_kind: Literal["search", "fetch"]
    renderer: Literal["official", "ar5iv"] | None


class ArxivToolArtifact(TypedDict):
    entries: list[ArxivArtifactEntry]


async def arxiv_search_impl(
    *,
    service: ArxivResearchService,
    query: str,
    authors: tuple[str, ...],
    categories: tuple[str, ...],
    submitted_from: date | None,
    submitted_until: date | None,
    limit: int,
) -> tuple[ArxivSearchModelContent, ArxivToolArtifact]:
    """Search official metadata and separate model JSON from durable evidence."""

    from doc_processing.arxiv.research import ArxivSearchQuery

    results = await service.search(
        ArxivSearchQuery(
            query=query,
            authors=authors,
            categories=categories,
            submitted_from=submitted_from,
            submitted_until=submitted_until,
            limit=limit,
        )
    )
    return (
        {"results": [_search_model_result(result) for result in results]},
        {
            "entries": [
                ArxivArtifactEntry(
                    source="arxiv",
                    article_id=result.versioned_arxiv_id,
                    upstream_source_key=result.versioned_arxiv_id,
                    title=result.title,
                    canonical_url=result.canonical_abstract_url,
                    section_label_or_tag=None,
                    exact_model_visible_text=result.abstract,
                    result_kind="search",
                    renderer=None,
                )
                for result in results
            ]
        },
    )


async def arxiv_read_impl(
    *,
    service: ArxivResearchService,
    versioned_arxiv_id: str,
    section_id: str | None,
    cursor: str | None,
    max_chars: int,
) -> tuple[ArxivReadModelContent, ArxivToolArtifact]:
    """Read one admitted renderer window and persist exactly what the model saw."""

    result = await service.read(
        versioned_arxiv_id,
        section_id=section_id,
        cursor=cursor,
        max_chars=max_chars,
    )
    return _read_model_content(result), {
        "entries": [
            ArxivArtifactEntry(
                source="arxiv",
                article_id=result.versioned_arxiv_id,
                upstream_source_key=result.versioned_arxiv_id,
                title=result.title,
                canonical_url=result.canonical_abstract_url,
                section_label_or_tag=result.section_title,
                exact_model_visible_text=result.content,
                result_kind="fetch",
                renderer=result.renderer.value,
            )
        ]
    }


def _search_model_result(result: ArxivMetadataResult) -> ArxivSearchModelResult:
    return {
        "versioned_arxiv_id": result.versioned_arxiv_id,
        "title": result.title,
        "authors": list(result.authors),
        "abstract": result.abstract,
        "categories": list(result.categories),
        "published": result.published.isoformat(),
        "updated": result.updated.isoformat(),
        "canonical_abstract_url": result.canonical_abstract_url,
        "html_availability": result.html_availability.value,
    }


def _read_model_content(result: ArxivReadWindow) -> ArxivReadModelContent:
    return {
        "versioned_arxiv_id": result.versioned_arxiv_id,
        "title": result.title,
        "content": result.content,
        "section_id": result.section_id,
        "section_title": result.section_title,
        "renderer": result.renderer.value,
        "canonical_abstract_url": result.canonical_abstract_url,
        "next_cursor": result.next_cursor,
        "sections": [
            ArxivReadModelSection(section_id=section_id, title=title)
            for section_id, title in result.sections
        ],
    }


__all__ = [
    "ArxivArtifactEntry",
    "ArxivReadModelContent",
    "ArxivReadModelSection",
    "ArxivSearchModelContent",
    "ArxivSearchModelResult",
    "ArxivToolArtifact",
    "arxiv_read_impl",
    "arxiv_search_impl",
]
