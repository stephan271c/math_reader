"""Model-content and durable-evidence projection for arXiv research tools."""

from __future__ import annotations

from datetime import date
from typing import Literal, NotRequired, TypedDict

from app.arxiv.research import (
    ArxivHtmlResponseError,
    ArxivHtmlUnavailableError,
    ArxivMetadataResponseError,
    ArxivMetadataUnavailableError,
    ArxivRendererIdentityError,
    ArxivResearchRateLimitedError,
    ArxivResearchService,
    ArxivResearchServiceError,
    ArxivResponseTooLargeError,
)
from app.chat.agent.tool.types import (
    ExternalSourceToolArtifact,
    external_source_artifact_entry,
)
from app.external_sources.contracts import ExternalSourceEvidence
from doc_processing.arxiv.research import (
    ArxivAtomParseError,
    ArxivHtmlConversionError,
    ArxivMetadataResult,
    ArxivReadWindow,
    ArxivResearchContractError,
)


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


ARXIV_RECOVERABLE_TOOL_ERRORS = (
    ArxivResearchContractError,
    ArxivResearchServiceError,
)
ARXIV_SEARCH_VALIDATION_ERROR_MESSAGE = (
    "The arXiv search arguments are invalid. Use a non-empty query and valid "
    "bounded filters, dates, and limit."
)
ARXIV_READ_VALIDATION_ERROR_MESSAGE = (
    "The arXiv read arguments are invalid. Reuse an exact versioned ID, section, "
    "or cursor returned by the arXiv tools."
)


def arxiv_tool_error_message(
    error: ArxivResearchContractError | ArxivResearchServiceError,
) -> str:
    """Return bounded model guidance without exposing upstream error details."""

    if isinstance(error, ArxivResearchRateLimitedError):
        return (
            "arXiv is rate limited. Try again later, or use a local or external source."
        )
    if isinstance(
        error,
        (
            ArxivMetadataUnavailableError,
            ArxivMetadataResponseError,
            ArxivAtomParseError,
        ),
    ):
        return (
            "arXiv metadata is temporarily unavailable. Try again later, or use "
            "a local or external source."
        )
    if isinstance(error, ArxivResponseTooLargeError):
        return (
            "The arXiv response exceeded the safe size limit. Narrow the search "
            "or use another source."
        )
    if isinstance(error, ArxivRendererIdentityError):
        return (
            "The arXiv renderer response could not be verified. Use the search "
            "abstract or another source."
        )
    if isinstance(
        error,
        (ArxivHtmlUnavailableError, ArxivHtmlResponseError, ArxivHtmlConversionError),
    ):
        return (
            "Readable arXiv HTML is unavailable for this paper. Use its search "
            "abstract or another source."
        )
    if isinstance(error, ArxivResearchContractError):
        return (
            "The arXiv request is invalid. Correct the search filters or reuse an "
            "exact ID, section, or cursor returned by the arXiv tools."
        )
    return (
        "arXiv is temporarily unavailable. Try again later, or use a local or "
        "external source."
    )


async def arxiv_search_impl(
    *,
    service: ArxivResearchService,
    query: str,
    authors: tuple[str, ...],
    categories: tuple[str, ...],
    submitted_from: date | None,
    submitted_until: date | None,
    limit: int,
) -> tuple[ArxivSearchModelContent, ExternalSourceToolArtifact]:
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
                external_source_artifact_entry(
                    ExternalSourceEvidence(
                        source="arxiv",
                        article_id=result.versioned_arxiv_id,
                        upstream_source_key=result.versioned_arxiv_id,
                        title=result.title,
                        canonical_url=result.canonical_abstract_url,
                        section_label_or_tag=None,
                        exact_model_visible_text=result.abstract,
                        canonical_text=result.abstract,
                        display_markdown=result.abstract,
                        result_kind="search",
                        renderer=None,
                    )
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
) -> tuple[ArxivReadModelContent, ExternalSourceToolArtifact]:
    """Read one admitted renderer window and persist exactly what the model saw."""

    result = await service.read(
        versioned_arxiv_id,
        section_id=section_id,
        cursor=cursor,
        max_chars=max_chars,
    )
    return _read_model_content(result), {
        "entries": [
            external_source_artifact_entry(
                ExternalSourceEvidence(
                    source="arxiv",
                    article_id=result.versioned_arxiv_id,
                    upstream_source_key=result.versioned_arxiv_id,
                    title=result.title,
                    canonical_url=result.canonical_abstract_url,
                    section_label_or_tag=result.section_title,
                    exact_model_visible_text=result.content,
                    canonical_text=result.content,
                    display_markdown=result.content,
                    result_kind="fetch",
                    renderer=result.renderer.value,
                )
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
    "ARXIV_READ_VALIDATION_ERROR_MESSAGE",
    "ARXIV_RECOVERABLE_TOOL_ERRORS",
    "ARXIV_SEARCH_VALIDATION_ERROR_MESSAGE",
    "ArxivReadModelContent",
    "ArxivReadModelSection",
    "ArxivSearchModelContent",
    "ArxivSearchModelResult",
    "arxiv_tool_error_message",
    "arxiv_read_impl",
    "arxiv_search_impl",
]
